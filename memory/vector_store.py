"""
Vector store — persistent semantic memory for all agents.
Backed by ChromaDB with sentence-transformer embeddings.

Upgrades added (non-destructive):
- English-only filtering
- Block low-quality sources (zhihu, baidu)
- Lightweight text cleaning
- Max memory soft cap warning
- Improved similarity normalization
- Async wrappers
"""

from __future__ import annotations

import hashlib
import time
import uuid
import asyncio
from enum import Enum
from typing import Any

import chromadb
from chromadb.config import Settings
from loguru import logger
from sentence_transformers import SentenceTransformer

from config import settings

# ---------------- NEW ADDITIONS ----------------

def is_english(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except:
        return False


def clean_text(text: str) -> str:
    return " ".join(dict.fromkeys(text.split()))


BLOCKED_SOURCES = ["zhihu", "baidu"]
MAX_MEMORY = getattr(settings, "max_memory", 10000)
# ------------------------------------------------

# 0 = never expire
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
            "content_hash": self.content_hash,
            **{k: str(v) for k, v in self.metadata.items()},
        }


class VectorStore:

    _instance: VectorStore | None = None

    def __new__(cls) -> VectorStore:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def stats(self) -> dict:
        return {
            "total_memories": len(getattr(self, "memories", [])),
            "unique_hashes": len(getattr(self, "_hash_set", [])),
            "embedding_model": str(getattr(self, "_model", "unknown")),
        }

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

        self._seen_hashes: set[str] = self._load_hash_index()

        if MEMORY_TTL_SECONDS > 0:
            evicted = self._evict_expired()
            if evicted:
                logger.info(f"Evicted {evicted} expired memories at startup")

        logger.info(
            f"VectorStore ready — {self._collection.count()} memories, "
            f"{len(self._seen_hashes)} unique hashes"
        )

    # ---------------- WRITE ----------------

    def add(self, entry: MemoryEntry) -> str:

        # NEW: language filter
        if not is_english(entry.content):
            logger.debug("Skipped non-English content")
            return entry.id

        # NEW: source filter
        source = entry.metadata.get("source", "") if entry.metadata else ""
        if any(bad in source.lower() for bad in BLOCKED_SOURCES):
            logger.debug("Skipped blocked source")
            return entry.id

        if entry.content_hash in self._seen_hashes:
            logger.debug(f"Duplicate memory skipped: {entry.content[:60]!r}")
            return entry.id

        if MEMORY_TTL_SECONDS > 0:
            self._evict_expired()

        # NEW: memory cap warning
        if self._collection.count() > MAX_MEMORY:
            logger.warning("Memory limit reached — consider cleanup")

        # NEW: clean text
        entry.content = clean_text(entry.content)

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

    def add_text(self, content, memory_type, agent, task_id=None, metadata=None) -> str:
        entry = MemoryEntry(content, memory_type, agent, task_id, metadata)
        return self.add(entry)

    # ---------------- READ ----------------

    def search(self, query: str, n_results: int = 5, task_id=None, memory_types=None, agent=None):
        if self._collection.count() == 0:
            return []

        where = {}
        conditions = []

        if task_id:
            conditions.append({"task_id": {"$eq": task_id}})
        if memory_types:
            conditions.append({"memory_type": {"$in": [m.value for m in memory_types]}})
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
            similarity = max(0.0, 1 - dist)
            output.append({
                "content": doc,
                "metadata": meta,
                "similarity": round(similarity, 4),
            })
        return output

    # ---------------- ASYNC ----------------

    async def add_async(self, entry: MemoryEntry) -> str:
        return await asyncio.to_thread(self.add, entry)

    async def search_async(self, *args, **kwargs):
        return await asyncio.to_thread(self.search, *args, **kwargs)

    # ---------------- INTERNAL ----------------

    def _load_hash_index(self) -> set[str]:
        try:
            result = self._collection.get(include=["metadatas"])
            return {
                m["content_hash"]
                for m in (result.get("metadatas") or [])
                if m.get("content_hash")
            }
        except Exception as exc:
            logger.warning(f"Could not rebuild hash index: {exc}")
            return set()

    def _evict_expired(self) -> int:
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

    def _embed(self, text: str):
        return self._model.encode(text, normalize_embeddings=True).tolist()


memory = VectorStore()