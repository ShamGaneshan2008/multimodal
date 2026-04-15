"""
TaskBrain — Autonomous Multi-Agent AI System
Entry point: uvicorn main:app --reload
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api.routes import router
from config import settings

# ── Logging setup ─────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan> - {message}",
    level="DEBUG",
    colorize=True,
)
logger.add(
    "logs/taskbrain.log",
    rotation="10 MB",
    retention="7 days",
    level="INFO",
    encoding="utf-8",
)


# ── Lifespan ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    Path("logs").mkdir(exist_ok=True)
    Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("  TaskBrain starting up")
    logger.info(f"  Provider : {settings.llm_provider} / {settings.llm_model}")
    logger.info(f"  Memory   : {settings.chroma_path}")
    logger.info("=" * 60)

    # Warm up vector store (loads embedding model)
    from memory.vector_store import memory

    try:
        stats = memory.stats()
        logger.info(f"Vector store ready — {stats.get('total_memories', 0)} memories loaded")
    except Exception as e:
        logger.error(f"Vector store failed to initialize: {e}")

    yield

    # Shutdown
    logger.info("TaskBrain shutting down — goodbye")


# ── App factory ───────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="TaskBrain",
        description="Autonomous Multi-Agent AI System",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        logger.debug(f"→ {request.method} {request.url.path}")
        response = await call_next(request)
        logger.debug(f"← {response.status_code} {request.url.path}")
        return response

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception on {request.url.path}: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level=settings.api_log_level,
    )