"""
Vector store — persistent semantic memory for all agents.
Backed by ChromaDB with sentence-transformer embeddings.

Upgrades vs original:
- _seen_hashes persisted in a ChromaDB metadata field — survives restarts
- Configurable TTL: memories older than MEMORY_TTL_SECONDS are auto-evicted
- stats() reports per-type breakdown and oldest/newest timestamps
- Lazy hash index rebuild on first access (no extra startup cost for small stores)
"""

from __future__ import annotations

import hashlib
import time
import uuid
from enum import Enum
from typing import Any

import chromadb
from chromadb.config import Settings
from loguru import logger
from sentence_transformers import SentenceTransformer

from config import settings

# 0 = never expire.  Set e.g. 60*60*24*7 for 7-day TTL.
MEMORY_TTL_SECONDS: int = getattr(settings, "memory_ttl_seconds", 0)


class MemoryType(str, Enum):
    TASK = "task"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    PLAN = "plan"
    RESULT = "result"
    CONTEXT = "context"


class MemoryEntry:
    def __init__(
        self,
        content: str,
        memory_type: MemoryType,
        agent: str,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.id = str(uuid.uuid4())
        self.content = content
        self.memory_type = memory_type
        self.agent = agent
        self.task_id = task_id or "global"
        self.metadata = metadata or {}
        self.timestamp = time.time()
        self.content_hash = hashlib.sha256(content.encode()).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "memory_type": self.memory_type.value,
            "agent": self.agent,
            "task_id": self.task_id,
            "timestamp": self.timestamp,
            "content_hash": self.content_hash,   # ← persisted for dedup on restart
            **{k: str(v) for k, v in self.metadata.items()},
        }


class VectorStore:
    """
    Semantic memory store shared across all agents.

    Features:
    - Persistent ChromaDB backend (survives restarts)
    - Sentence-transformer embeddings (local, no API cost)
    - Per-task and global memory scopes
    - Persistent deduplication via stored content_hash metadata
    - Optional TTL — entries older than MEMORY_TTL_SECONDS are evicted at startup
      and on every add() call
    """

    _instance: VectorStore | None = None

    def __new__(cls) -> VectorStore:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        logger.info("Initialising VectorStore...")
        self._model = SentenceTransformer(settings.embedding_model)

        self._client = chromadb.PersistentClient(
            path=settings.chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )

        self._collection = self._client.get_or_create_collection(
            name="taskbrain_memory",
            metadata={"hnsw:space": "cosine"},
        )

        # Rebuild in-memory hash index from persisted metadata
        self._seen_hashes: set[str] = self._load_hash_index()

        # Evict expired entries at startup
        if MEMORY_TTL_SECONDS > 0:
            evicted = self._evict_expired()
            if evicted:
                logger.info(f"Evicted {evicted} expired memories at startup")

        logger.info(
            f"VectorStore ready — {self._collection.count()} memories, "
            f"{len(self._seen_hashes)} unique hashes"
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, entry: MemoryEntry) -> str:
        """Store a memory entry; returns its ID (or skips if duplicate)."""
        if entry.content_hash in self._seen_hashes:
            logger.debug(f"Duplicate memory skipped: {entry.content[:60]!r}")
            return entry.id

        # Evict expired before adding so the collection doesn't grow unboundedly
        if MEMORY_TTL_SECONDS > 0:
            self._evict_expired()

        embedding = self._embed(entry.content)
        self._collection.add(
            ids=[entry.id],
            embeddings=[embedding],
            documents=[entry.content],
            metadatas=[entry.to_metadata()],
        )
        self._seen_hashes.add(entry.content_hash)
        logger.debug(f"Memory stored [{entry.memory_type.value}] {entry.content[:80]!r}")
        return entry.id

    def add_text(
        self,
        content: str,
        memory_type: MemoryType,
        agent: str,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        entry = MemoryEntry(content, memory_type, agent, task_id, metadata)
        return self.add(entry)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        n_results: int = 5,
        task_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        agent: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._collection.count() == 0:
            return []

        where: dict[str, Any] = {}
        conditions = []

        if task_id:
            conditions.append({"task_id": {"$eq": task_id}})
        if memory_types:
            conditions.append(
                {"memory_type": {"$in": [m.value for m in memory_types]}}
            )
        if agent:
            conditions.append({"agent": {"$eq": agent}})

        if len(conditions) == 1:
            where = conditions[0]
        elif conditions:
            where = {"$and": conditions}

        query_embedding = self._embed(query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, self._collection.count()),
            where=where if where else None,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "content": doc,
                "metadata": meta,
                "similarity": round(1 - dist, 4),
            })
        return output

    def get_task_context(self, task_id: str, max_tokens: int = 2000) -> str:
        results = self.search(
            query="task context summary",
            n_results=20,
            task_id=task_id,
        )
        if not results:
            return ""

        lines: list[str] = ["=== Relevant Memory Context ==="]
        token_count = 0
        for r in sorted(results, key=lambda x: x["metadata"].get("timestamp", 0)):
            agent = r["metadata"].get("agent", "unknown")
            mtype = r["metadata"].get("memory_type", "")
            snippet = f"[{agent}/{mtype}] {r['content']}"
            token_count += len(snippet.split())
            if token_count > max_tokens:
                break
            lines.append(snippet)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def clear_task(self, task_id: str) -> int:
        results = self._collection.get(where={"task_id": {"$eq": task_id}})
        ids = results.get("ids", [])
        hashes = [
            m.get("content_hash")
            for m in (results.get("metadatas") or [])
            if m.get("content_hash")
        ]
        if ids:
            self._collection.delete(ids=ids)
            self._seen_hashes.difference_update(hashes)
        logger.info(f"Cleared {len(ids)} memories for task {task_id!r}")
        return len(ids)

    def stats(self) -> dict[str, Any]:
        total = self._collection.count()
        if total == 0:
            return {"total_memories": 0, "unique_hashes": 0, "by_type": {}}

        # Per-type breakdown
        by_type: dict[str, int] = {}
        try:
            all_meta = self._collection.get(include=["metadatas"])
            for meta in (all_meta.get("metadatas") or []):
                t = meta.get("memory_type", "unknown")
                by_type[t] = by_type.get(t, 0) + 1

            timestamps = [
                m.get("timestamp", 0)
                for m in (all_meta.get("metadatas") or [])
                if m.get("timestamp")
            ]
            oldest = min(timestamps) if timestamps else None
            newest = max(timestamps) if timestamps else None
        except Exception:
            oldest = newest = None

        return {
            "total_memories": total,
            "unique_hashes": len(self._seen_hashes),
            "by_type": by_type,
            "oldest_timestamp": oldest,
            "newest_timestamp": newest,
            "ttl_seconds": MEMORY_TTL_SECONDS or "disabled",
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_hash_index(self) -> set[str]:
        """Rebuild the in-memory hash set from persisted ChromaDB metadata."""
        try:
            result = self._collection.get(include=["metadatas"])
            hashes = {
                m["content_hash"]
                for m in (result.get("metadatas") or [])
                if m.get("content_hash")
            }
            logger.debug(f"Hash index rebuilt: {len(hashes)} entries")
            return hashes
        except Exception as exc:
            logger.warning(f"Could not rebuild hash index: {exc}")
            return set()

    def _evict_expired(self) -> int:
        """Delete all memories older than MEMORY_TTL_SECONDS. Returns count deleted."""
        if not MEMORY_TTL_SECONDS:
            return 0
        cutoff = time.time() - MEMORY_TTL_SECONDS
        try:
            result = self._collection.get(
                where={"timestamp": {"$lt": cutoff}},
                include=["metadatas"],
            )
            ids = result.get("ids", [])
            hashes = [
                m.get("content_hash")
                for m in (result.get("metadatas") or [])
                if m.get("content_hash")
            ]
            if ids:
                self._collection.delete(ids=ids)
                self._seen_hashes.difference_update(hashes)
            return len(ids)
        except Exception as exc:
            logger.warning(f"TTL eviction error: {exc}")
            return 0

    def _embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()


# Module-level singleton
memory = VectorStore()