"""
Search tool — asynchronous web search with persistent disk cache.
Uses DuckDuckGo (no API key required) with a pluggable interface
so you can swap to SerpAPI / Tavily / Brave by implementing SearchBackend.

Upgrades vs original:
- Cache persists to disk (JSON file) so it survives restarts
- Duplicate results (same URL across queries) are removed before returning
- Result scoring: longer, more informative snippets ranked higher
- Cache entries store per-query elapsed time for diagnostics
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from duckduckgo_search import DDGS
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

# Path for persistent cache; override via SEARCH_CACHE_PATH in .env / settings
_CACHE_PATH = Path(getattr(settings, "search_cache_path", ".search_cache.json"))


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str = "duckduckgo"
    timestamp: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return f"**{self.title}**\n{self.snippet}\nSource: {self.url}"

    def score(self) -> int:
        """Higher = better. Used to rank results within a query."""
        return len(self.snippet)


@dataclass
class SearchResponse:
    query: str
    results: list[SearchResult]
    cached: bool = False
    elapsed: float = 0.0

    @property
    def formatted(self) -> str:
        if not self.results:
            return f"No results found for: {self.query}"
        lines = [f"Search results for: {self.query!r}\n"]
        for i, r in enumerate(self.results, 1):
            lines.append(f"{i}. {r}")
        return "\n\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "results": [
                {"title": r.title, "url": r.url, "snippet": r.snippet}
                for r in self.results
            ],
            "cached": self.cached,
            "elapsed_seconds": round(self.elapsed, 3),
        }


class SearchBackend(ABC):
    @abstractmethod
    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        ...


class DuckDuckGoBackend(SearchBackend):
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_search, query, max_results)

    def _sync_search(self, query: str, max_results: int) -> list[SearchResult]:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results, safesearch="moderate"):
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                ))
        return results


class PersistentCache:
    """
    JSON-backed cache that survives process restarts.
    Falls back to in-memory-only on any I/O error.
    """

    def __init__(self, path: Path, ttl: int) -> None:
        self._path = path
        self._ttl = ttl
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def get(self, key: str) -> SearchResponse | None:
        entry = self._data.get(key)
        if not entry:
            return None
        if time.time() - entry["stored_at"] > self._ttl:
            del self._data[key]
            return None
        results = [SearchResult(**r) for r in entry["results"]]
        return SearchResponse(
            query=entry["query"],
            results=results,
            cached=True,
            elapsed=entry.get("elapsed", 0.0),
        )

    def set(self, key: str, response: SearchResponse) -> None:
        self._data[key] = {
            "query": response.query,
            "results": [
                {"title": r.title, "url": r.url, "snippet": r.snippet,
                 "source": r.source, "timestamp": r.timestamp}
                for r in response.results
            ],
            "stored_at": time.time(),
            "elapsed": response.elapsed,
        }
        self._persist()

    def clear(self) -> None:
        self._data.clear()
        self._persist()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = self._path.read_text(encoding="utf-8")
            self._data = json.loads(raw)
            # Purge expired entries on load
            now = time.time()
            self._data = {
                k: v for k, v in self._data.items()
                if now - v.get("stored_at", 0) <= self._ttl
            }
        except Exception as exc:
            logger.warning(f"SearchCache load failed ({exc}) — starting fresh")
            self._data = {}

    def _persist(self) -> None:
        try:
            self._path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning(f"SearchCache persist failed: {exc}")


class SearchTool:
    """
    High-level search interface with persistent caching and result deduplication.

    Usage:
        search = SearchTool()
        response = await search.run("latest AI research 2025")
        print(response.formatted)
    """

    def __init__(
        self,
        backend: SearchBackend | None = None,
        cache_ttl: int = 300,
    ) -> None:
        self._backend = backend or DuckDuckGoBackend()
        self._cache = PersistentCache(_CACHE_PATH, cache_ttl)
        self._max_results = settings.search_max_results

    async def run(
        self,
        query: str,
        max_results: int | None = None,
        bypass_cache: bool = False,
    ) -> SearchResponse:
        n = max_results or self._max_results
        cache_key = hashlib.md5(f"{query}:{n}".encode()).hexdigest()

        if not bypass_cache:
            cached = self._cache.get(cache_key)
            if cached:
                logger.debug(f"Cache hit for query: {query!r}")
                return cached

        t0 = time.perf_counter()
        logger.info(f"Searching: {query!r} (max_results={n})")

        try:
            results = await asyncio.wait_for(
                self._backend.search(query, n),
                timeout=settings.search_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"Search timed out for: {query!r}")
            results = []
        except Exception as exc:
            logger.error(f"Search failed for {query!r}: {exc}")
            results = []

        # Sort by snippet length (more informative first)
        results.sort(key=lambda r: r.score(), reverse=True)

        elapsed = time.perf_counter() - t0
        response = SearchResponse(query=query, results=results, elapsed=elapsed)
        self._cache.set(cache_key, response)
        logger.info(f"Search complete: {len(results)} results in {elapsed:.2f}s")
        return response

    async def multi_search(
        self, queries: list[str], max_results_each: int = 3
    ) -> list[SearchResponse]:
        """
        Run multiple searches concurrently and deduplicate results
        by URL across all responses.
        """
        responses = await asyncio.gather(*[self.run(q, max_results_each) for q in queries])
        seen_urls: set[str] = set()
        for resp in responses:
            unique = []
            for r in resp.results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    unique.append(r)
            resp.results = unique
        return list(responses)

    def clear_cache(self) -> None:
        self._cache.clear()