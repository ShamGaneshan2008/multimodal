"""
Base agent — shared LLM client, retry logic, memory integration,
and a standardised run() interface that all concrete agents implement.

Supported providers (set LLM_PROVIDER in .env):
  groq      → FREE, uses Groq API (OpenAI-compatible). Default.
  openai    → paid, uses OpenAI API
  anthropic → paid, uses Anthropic API (requires: pip install anthropic)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import openai
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings
from memory.vector_store import MemoryType, VectorStore, memory

if TYPE_CHECKING:
    pass

# Build retry exception tuple — always OpenAI (covers Groq too), optionally Anthropic
_RETRY_EXCEPTIONS: tuple[type[Exception], ...] = (openai.RateLimitError,)
try:
    import anthropic as _anthropic_module
    _RETRY_EXCEPTIONS = (openai.RateLimitError, _anthropic_module.RateLimitError)
except ImportError:
    _anthropic_module = None  # type: ignore[assignment]


@dataclass
class AgentInput:
    task: str
    task_id: str
    context: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = settings.llm_max_tokens


@dataclass
class AgentOutput:
    agent: str
    task_id: str
    result: str
    metadata: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0
    success: bool = True
    error: str | None = None

    def __str__(self) -> str:
        status = "✓" if self.success else "✗"
        return f"[{status} {self.agent}] {self.result[:200]}..."


class BaseAgent(ABC):
    """
    Abstract base for all TaskBrain agents.

    Subclasses must implement:
      - name: str property
      - system_prompt: str property
      - memory_type: MemoryType property
      - _build_prompt(inp: AgentInput) -> str
    """

    def __init__(self) -> None:
        self._memory: VectorStore = memory
        self._anthropic: Any = None

        provider = settings.llm_provider

        if provider == "groq":
            # Groq is 100% OpenAI-compatible — just point to a different base_url
            if not settings.groq_api_key:
                raise RuntimeError(
                    "LLM_PROVIDER=groq but GROQ_API_KEY is not set in your .env\n"
                    "Get a free key at: https://console.groq.com"
                )
            self._openai = openai.AsyncOpenAI(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
            )
            logger.debug(f"[{self.__class__.__name__}] Using Groq → {settings.llm_model}")

        elif provider == "openai":
            if not settings.openai_api_key:
                raise RuntimeError(
                    "LLM_PROVIDER=openai but OPENAI_API_KEY is not set in your .env"
                )
            self._openai = openai.AsyncOpenAI(api_key=settings.openai_api_key)
            logger.debug(f"[{self.__class__.__name__}] Using OpenAI → {settings.llm_model}")

        elif provider == "anthropic":
            if _anthropic_module is None:
                raise RuntimeError(
                    "LLM_PROVIDER=anthropic but 'anthropic' package is not installed.\n"
                    "Run: pip install anthropic"
                )
            if not settings.anthropic_api_key:
                raise RuntimeError(
                    "LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set in your .env"
                )
            # Still need a dummy openai client to satisfy the type
            self._openai = openai.AsyncOpenAI(api_key="not-used")
            self._anthropic = _anthropic_module.AsyncAnthropic(
                api_key=settings.anthropic_api_key
            )
            logger.debug(f"[{self.__class__.__name__}] Using Anthropic → {settings.llm_model}")

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def system_prompt(self) -> str: ...

    @property
    @abstractmethod
    def memory_type(self) -> MemoryType: ...

    @abstractmethod
    def _build_prompt(self, inp: AgentInput) -> str: ...

    # ------------------------------------------------------------------
    # Public run
    # ------------------------------------------------------------------

    async def run(self, inp: AgentInput) -> AgentOutput:
        t0 = time.perf_counter()
        logger.info(f"[{self.name}] Starting task {inp.task_id!r}: {inp.task[:80]!r}")

        try:
            context_str = self._memory.get_task_context(inp.task_id)
            if context_str:
                inp.context["memory_context"] = context_str

            prompt = self._build_prompt(inp)
            result = await self._complete(prompt, inp.max_tokens)

            self._memory.add_text(
                content=result,
                memory_type=self.memory_type,
                agent=self.name,
                task_id=inp.task_id,
                metadata={"task": inp.task[:200]},
            )

            elapsed = time.perf_counter() - t0
            logger.success(f"[{self.name}] Done in {elapsed:.2f}s — {len(result)} chars")
            return AgentOutput(
                agent=self.name,
                task_id=inp.task_id,
                result=result,
                elapsed=elapsed,
            )

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            logger.error(f"[{self.name}] Failed after {elapsed:.2f}s: {exc}")
            return AgentOutput(
                agent=self.name,
                task_id=inp.task_id,
                result="",
                elapsed=elapsed,
                success=False,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # LLM completion with retry
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(settings.max_agent_retries),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(_RETRY_EXCEPTIONS),
        reraise=True,
    )
    async def _complete(self, prompt: str, max_tokens: int) -> str:
        if settings.llm_provider == "anthropic":
            return await self._complete_anthropic(prompt, max_tokens)
        # Both "groq" and "openai" use the OpenAI client (Groq is compatible)
        return await self._complete_openai(prompt, max_tokens)

    async def _complete_openai(self, prompt: str, max_tokens: int) -> str:
        response = await self._openai.chat.completions.create(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def _complete_anthropic(self, prompt: str, max_tokens: int) -> str:
        if self._anthropic is None:
            raise RuntimeError("Anthropic client not initialised.")
        response = await self._anthropic.messages.create(
            model=settings.llm_model,
            max_tokens=max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------

    def _format_context(self, context: dict[str, Any]) -> str:
        if not context:
            return ""
        lines = ["\n--- CONTEXT ---"]
        for key, val in context.items():
            lines.append(f"{key.upper()}:\n{val}")
        lines.append("--- END CONTEXT ---\n")
        return "\n".join(lines)