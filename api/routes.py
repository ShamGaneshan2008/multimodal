"""
FastAPI route definitions for TaskBrain.

Endpoints:
  POST /tasks              — submit a new task (async, returns task_id)
  GET  /tasks/{task_id}    — poll task status and result
  POST /tasks/run          — run synchronously (waits for result)
  DELETE /tasks/{task_id}  — cancel a queued/running task
  GET  /tasks              — list recent tasks (paginated)
  GET  /memory/search      — semantic memory search
  GET  /memory/stats       — memory statistics
  DELETE /memory/{task_id} — clear task memory
  GET  /health             — health check
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, Field

from config import settings
from memory.vector_store import MemoryType, memory
from orchestrator.workflow import Orchestrator, WorkflowResult

router = APIRouter()
_orchestrator = Orchestrator()
_security = HTTPBearer(auto_error=False)

# ── Task store abstraction ─────────────────────────────────────────────
# Uses Redis when REDIS_URL is set in settings, falls back to in-memory.
# In-memory store is fine for dev; use Redis for any multi-worker deploy.

try:
    import redis.asyncio as aioredis  # pip install redis
    _redis: aioredis.Redis | None = aioredis.from_url(
        settings.redis_url,  # add REDIS_URL to config.py / .env
        decode_responses=True,
    ) if getattr(settings, "redis_url", None) else None
except ImportError:
    _redis = None

_tasks_local: dict[str, dict[str, Any]] = {}  # fallback
_TASK_TTL = 60 * 60 * 24  # 24 h expiry for Redis keys

# Cancellation tokens — task_id → asyncio.Event
_cancel_events: dict[str, asyncio.Event] = {}


# ── Task store helpers ─────────────────────────────────────────────────

async def _task_set(task_id: str, data: dict[str, Any]) -> None:
    if _redis:
        await _redis.setex(f"task:{task_id}", _TASK_TTL, json.dumps(data))
    else:
        _tasks_local[task_id] = data


async def _task_get(task_id: str) -> dict[str, Any] | None:
    if _redis:
        raw = await _redis.get(f"task:{task_id}")
        return json.loads(raw) if raw else None
    return _tasks_local.get(task_id)


async def _task_list(limit: int, offset: int) -> list[dict[str, Any]]:
    """Return recent tasks, newest first."""
    if _redis:
        keys = await _redis.keys("task:*")
        tasks = []
        for key in keys:
            raw = await _redis.get(key)
            if raw:
                d = json.loads(raw)
                d.setdefault("task_id", key.removeprefix("task:"))
                tasks.append(d)
        tasks.sort(key=lambda x: x.get("created_at", 0), reverse=True)
        return tasks[offset: offset + limit]
    items = sorted(
        _tasks_local.values(),
        key=lambda x: x.get("created_at", 0),
        reverse=True,
    )
    return items[offset: offset + limit]


# ── Rate limiting (simple token-bucket per IP, in-process) ────────────

_rate_buckets: dict[str, tuple[float, int]] = {}  # ip → (last_refill, tokens)
_RATE_LIMIT = getattr(settings, "rate_limit_per_minute", 30)


def _check_rate(ip: str) -> bool:
    now = time.monotonic()
    last, tokens = _rate_buckets.get(ip, (now, _RATE_LIMIT))
    elapsed = now - last
    tokens = min(_RATE_LIMIT, tokens + int(elapsed * (_RATE_LIMIT / 60)))
    if tokens < 1:
        _rate_buckets[ip] = (now, tokens)
        return False
    _rate_buckets[ip] = (now, tokens - 1)
    return True


# ── Auth dependency ────────────────────────────────────────────────────

_API_KEY = getattr(settings, "api_key", None)  # add API_KEY to .env to enable


def require_auth(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(_security),
) -> None:
    """
    If API_KEY is set in settings, all requests must carry
    Authorization: Bearer <API_KEY>.
    If API_KEY is not set, auth is disabled (dev mode).
    """
    ip = request.client.host if request.client else "unknown"
    if not _check_rate(ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    if _API_KEY:
        if not creds or creds.credentials != _API_KEY:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ── Request / Response models ──────────────────────────────────────────

class TaskRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=5000)
    context: dict[str, Any] = Field(default_factory=dict)
    task_id: str | None = Field(default=None, description="Idempotency key")
    timeout: int = Field(default=300, ge=10, le=1800, description="Max seconds to wait")


class TaskSubmitResponse(BaseModel):
    task_id: str
    status: str = "queued"
    message: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: dict | None = None
    error: str | None = None
    created_at: float | None = None
    elapsed_seconds: float | None = None


class TaskListResponse(BaseModel):
    tasks: list[TaskStatusResponse]
    total: int
    limit: int
    offset: int


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    n_results: int = Field(default=5, ge=1, le=50)
    task_id: str | None = None
    memory_types: list[str] | None = None


# ── Task endpoints ─────────────────────────────────────────────────────

@router.post(
    "/tasks",
    response_model=TaskSubmitResponse,
    status_code=202,
    dependencies=[Depends(require_auth)],
)
async def submit_task(req: TaskRequest, background: BackgroundTasks) -> TaskSubmitResponse:
    """Submit a task for async execution. Poll /tasks/{task_id} for results."""
    task_id = req.task_id or str(uuid.uuid4())
    existing = await _task_get(task_id)

    if existing:
        return TaskSubmitResponse(
            task_id=task_id,
            status=existing["status"],
            message="Task already submitted (idempotent)",
        )

    now = time.time()
    await _task_set(task_id, {
        "task_id": task_id,
        "status": "queued",
        "result": None,
        "error": None,
        "created_at": now,
        "elapsed_seconds": None,
    })

    cancel_event = asyncio.Event()
    _cancel_events[task_id] = cancel_event

    background.add_task(_execute_task, task_id, req.task, req.context, req.timeout, cancel_event)
    logger.info(f"Task queued: {task_id!r}")

    return TaskSubmitResponse(
        task_id=task_id,
        status="queued",
        message=f"Task submitted. Poll /tasks/{task_id} for results.",
    )


@router.get(
    "/tasks",
    response_model=TaskListResponse,
    dependencies=[Depends(require_auth)],
)
async def list_tasks(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> TaskListResponse:
    """List recent tasks, newest first."""
    items = await _task_list(limit, offset)
    tasks = [
        TaskStatusResponse(
            task_id=t.get("task_id", ""),
            status=t.get("status", "unknown"),
            result=t.get("result"),
            error=t.get("error"),
            created_at=t.get("created_at"),
            elapsed_seconds=t.get("elapsed_seconds"),
        )
        for t in items
    ]
    return TaskListResponse(tasks=tasks, total=len(tasks), limit=limit, offset=offset)


@router.get(
    "/tasks/{task_id}",
    response_model=TaskStatusResponse,
    dependencies=[Depends(require_auth)],
)
async def get_task(task_id: str) -> TaskStatusResponse:
    """Poll task status and retrieve results when done."""
    entry = await _task_get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Task not found")

    return TaskStatusResponse(
        task_id=task_id,
        status=entry["status"],
        result=entry.get("result"),
        error=entry.get("error"),
        created_at=entry.get("created_at"),
        elapsed_seconds=entry.get("elapsed_seconds"),
    )


@router.delete(
    "/tasks/{task_id}",
    dependencies=[Depends(require_auth)],
)
async def cancel_task(task_id: str) -> dict[str, Any]:
    """
    Cancel a queued or running task.
    The task will finish its current LLM call then stop — not an instant kill.
    """
    entry = await _task_get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Task not found")

    if entry["status"] in ("done", "failed", "cancelled"):
        return {"task_id": task_id, "status": entry["status"], "message": "Already finished"}

    event = _cancel_events.get(task_id)
    if event:
        event.set()

    entry["status"] = "cancelled"
    entry["error"] = "Cancelled by user"
    await _task_set(task_id, entry)
    logger.info(f"Task cancelled: {task_id!r}")
    return {"task_id": task_id, "status": "cancelled", "message": "Cancellation requested"}


@router.post("/tasks/run", dependencies=[Depends(require_auth)])
async def run_task_sync(req: TaskRequest) -> dict[str, Any]:
    """
    Run a task synchronously (waits for result).
    Respects the timeout field — raises 504 if exceeded.
    """
    task_id = req.task_id or str(uuid.uuid4())
    try:
        result: WorkflowResult = await asyncio.wait_for(
            _orchestrator.run(task=req.task, context=req.context, task_id=task_id),
            timeout=req.timeout,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Task timed out after {req.timeout}s. Use POST /tasks for long-running jobs.",
        )
    return result.to_dict()


@router.get("/tasks/{task_id}/stream", dependencies=[Depends(require_auth)])
async def stream_task(task_id: str, request: Request) -> StreamingResponse:
    """
    SSE stream for real-time task progress.
    Automatically closes when the client disconnects.
    """
    entry = await _task_get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Task not found")

    async def event_generator():
        last_status = None
        deadline = time.monotonic() + 600  # hard 10-min SSE cap

        try:
            while time.monotonic() < deadline:
                if await request.is_disconnected():
                    logger.debug(f"SSE client disconnected for {task_id!r}")
                    return

                current = await _task_get(task_id) or {}
                status = current.get("status", "unknown")

                if status != last_status:
                    last_status = status
                    payload = json.dumps({"status": status, "task_id": task_id})
                    yield f"data: {payload}\n\n"

                if status in ("done", "failed", "cancelled"):
                    result_data = current.get("result") or {}
                    final = result_data.get("final_output", current.get("error", ""))
                    payload = json.dumps({
                        "final": True,
                        "status": status,
                        "output": final,
                        "elapsed_seconds": current.get("elapsed_seconds"),
                    })
                    yield f"data: {payload}\n\n"
                    return

                await asyncio.sleep(1)

            yield 'data: {"final": true, "status": "timeout", "output": "SSE session expired"}\n\n'
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Memory endpoints ───────────────────────────────────────────────────

@router.post("/memory/search", dependencies=[Depends(require_auth)])
async def search_memory(req: MemorySearchRequest) -> dict[str, Any]:
    types = None
    if req.memory_types:
        try:
            types = [MemoryType(t) for t in req.memory_types]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    results = memory.search(
        query=req.query,
        n_results=req.n_results,
        task_id=req.task_id,
        memory_types=types,
    )
    return {"query": req.query, "results": results, "count": len(results)}


@router.get("/memory/stats", dependencies=[Depends(require_auth)])
async def memory_stats() -> dict[str, Any]:
    return memory.stats()


@router.delete("/memory/{task_id}", dependencies=[Depends(require_auth)])
async def clear_task_memory(task_id: str) -> dict[str, Any]:
    deleted = memory.clear_task(task_id)
    return {"task_id": task_id, "deleted_count": deleted}


# ── Health ─────────────────────────────────────────────────────────────

@router.get("/health")
async def health() -> dict[str, str]:
    stats = memory.stats()
    store = "redis" if _redis else "local"
    return {
        "status": "ok",
        "memory_entries": str(stats["total_memories"]),
        "task_store": store,
        "auth_enabled": str(bool(_API_KEY)),
    }


# ── Internal ───────────────────────────────────────────────────────────

async def _execute_task(
    task_id: str,
    task: str,
    context: dict[str, Any],
    timeout: int,
    cancel_event: asyncio.Event,
) -> None:
    t0 = time.time()
    entry = await _task_get(task_id) or {}
    entry["status"] = "running"
    await _task_set(task_id, entry)

    try:
        # Race: orchestrator vs cancellation vs timeout
        orchestrator_coro = _orchestrator.run(task=task, context=context, task_id=task_id)
        cancel_coro = cancel_event.wait()

        done, pending = await asyncio.wait(
            [asyncio.ensure_future(orchestrator_coro),
             asyncio.ensure_future(cancel_coro)],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        for p in pending:
            p.cancel()

        if cancel_event.is_set():
            entry["status"] = "cancelled"
            entry["error"] = "Cancelled by user"
        elif not done:
            entry["status"] = "failed"
            entry["error"] = f"Timed out after {timeout}s"
        else:
            result_future = next(
                (f for f in done if not isinstance(f.result(), bool)), None
            )
            if result_future:
                result: WorkflowResult = result_future.result()
                entry["status"] = "done" if result.success else "failed"
                entry["result"] = result.to_dict()
                if result.errors:
                    entry["error"] = "; ".join(result.errors)
            else:
                entry["status"] = "cancelled"
                entry["error"] = "Cancelled by user"

    except Exception as exc:
        logger.error(f"Task {task_id!r} crashed: {exc}")
        entry["status"] = "failed"
        entry["error"] = str(exc)
    finally:
        entry["elapsed_seconds"] = round(time.time() - t0, 3)
        await _task_set(task_id, entry)
        _cancel_events.pop(task_id, None)