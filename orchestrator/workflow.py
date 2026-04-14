"""
Orchestrator — the central coordinator of TaskBrain.

Responsibilities:
1. Accept a user task
2. Classify task complexity and choose a routing strategy
3. Call the planner to decompose it into steps
4. Execute steps with dependency-aware scheduling (parallel where possible)
5. Route each step to the correct specialist agent
6. Merge outputs intelligently and pass context downstream
7. Self-heal on partial failures — always return something useful
8. Return a unified final result

Key improvements over original:
- FIXED: "No output generated" — _resolve_output scans ALL context keys,
  falls through every step result, and as a last resort fires a direct
  writer call so the user ALWAYS gets a real answer
- Simple task fast-path: short/question tasks skip the planner entirely
- Agent name normalisation: planner typos/aliases are corrected automatically
- Partial-success handling: composes a best-effort answer from whatever succeeded
- Per-step timeout + exponential-backoff retry
- Context size guard prevents token bloat on large outputs
- Cancellation support via asyncio.Event
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from agents.analyst import AnalystAgent
from agents.base import AgentInput, AgentOutput
from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.writer import WriterAgent
from memory.vector_store import MemoryType, memory

# ── Tuneable constants ────────────────────────────────────────────────
STEP_TIMEOUT_SECONDS = 120      # max seconds a single agent step may run
MAX_STEP_RETRIES     = 2        # retries on transient failure before giving up
RETRY_BACKOFF_BASE   = 2.0      # seconds; doubles each retry
CONTEXT_MAX_CHARS    = 12_000   # truncate any single context value at this length

# Agent name aliases — maps planner typos / variants → canonical names
_AGENT_ALIASES: dict[str, str] = {
    "research":    "researcher",
    "researching": "researcher",
    "analysis":    "analyst",
    "analyze":     "analyst",
    "analyse":     "analyst",
    "write":       "writer",
    "writing":     "writer",
    "summarise":   "writer",
    "summarize":   "writer",
    "report":      "writer",
}

# Short tasks that can be answered directly without planning overhead
_SIMPLE_PATTERNS = [
    r"^(what|who|when|where|how|why|is|are|does|do|can|could|would|will)\b.{0,120}[?]?$",
    r"^(define|explain|describe|list|name|tell me about)\b.{0,100}$",
    r"^(translate|convert|calculate|compute)\b.{0,80}$",
]


@dataclass
class WorkflowResult:
    task_id: str
    original_task: str
    plan: dict[str, Any]
    step_outputs: list[dict[str, Any]]
    final_output: str
    success: bool
    elapsed: float
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id":         self.task_id,
            "original_task":   self.original_task,
            "plan":            self.plan,
            "step_outputs":    self.step_outputs,
            "final_output":    self.final_output,
            "success":         self.success,
            "elapsed_seconds": round(self.elapsed, 3),
            "errors":          self.errors,
        }


class Orchestrator:
    """
    Dependency-aware multi-agent workflow executor with smart output resolution.
    """

    def __init__(self) -> None:
        self._planner = PlannerAgent()
        self._agents: dict[str, Any] = {
            "researcher": ResearcherAgent(),
            "analyst":    AnalystAgent(),
            "writer":     WriterAgent(),
        }

    # ── Public entry point ────────────────────────────────────────────

    async def run(
        self,
        task: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> WorkflowResult:
        task_id = task_id or str(uuid.uuid4())
        t0      = time.perf_counter()
        context = context or {}
        errors:  list[str] = []

        logger.info(f"=== Orchestrator start | task_id={task_id} ===")
        logger.info(f"Task: {task!r}")

        # ── Fast path: simple/short tasks skip the planner ────────────
        if self._is_simple_task(task):
            logger.info("[orchestrator] Simple task — skipping planner")
            return await self._run_direct(task, task_id, context, t0)

        # ── 1. Plan ───────────────────────────────────────────────────
        plan_output = await self._run_with_timeout(
            self._planner.run(AgentInput(task=task, task_id=task_id, context=dict(context))),
            timeout=STEP_TIMEOUT_SECONDS,
            label="planner",
            task_id=task_id,
        )

        plan_dict: dict[str, Any] = {}
        steps: list[dict] = []

        if plan_output.success:
            plan_dict = plan_output.metadata.get("plan", {})
            steps     = plan_dict.get("steps", [])
        else:
            logger.warning(f"Planner failed ({plan_output.error}) — falling back to writer")
            errors.append(f"Planner: {plan_output.error}")

        if not steps:
            logger.warning("No steps in plan — routing directly to writer")
            steps = [
                {"step_number": 1, "agent": "writer", "action": task,
                 "depends_on": [], "priority": "high"}
            ]

        # Normalise agent names so planner typos don't cause silent misses
        for s in steps:
            s["agent"] = self._normalise_agent(s.get("agent", "writer"))

        logger.info(f"Plan: {len(steps)} steps | complexity={plan_dict.get('complexity', '?')}")

        # ── 2. Execute waves ──────────────────────────────────────────
        shared_context: dict[str, Any] = dict(context)
        shared_context["original_task"] = task
        step_outputs: list[dict[str, Any]] = []

        waves = self._build_waves(steps)
        logger.info(f"Waves: {[[s['step_number'] for s in w] for w in waves]}")

        for wave_idx, wave in enumerate(waves):
            if cancel_event and cancel_event.is_set():
                logger.info(f"Cancelled before wave {wave_idx + 1}")
                errors.append("Cancelled by user")
                break

            logger.info(f"Wave {wave_idx+1}/{len(waves)}: steps {[s['step_number'] for s in wave]}")

            wave_results: list[AgentOutput] = await asyncio.gather(*[
                self._run_step_with_retry(s, task_id, dict(shared_context))
                for s in wave
            ])

            for step, output in zip(wave, wave_results):
                step_num   = step["step_number"]
                agent_name = step["agent"]

                step_outputs.append({
                    "step_number":    step_num,
                    "agent":          agent_name,
                    "action":         step["action"],
                    "success":        output.success,
                    "elapsed":        round(output.elapsed, 3),
                    "result_preview": (output.result or "")[:300],
                })

                if output.success and output.result:
                    # Store under agent key AND generic step key
                    agent_key = f"{agent_name}_results"
                    existing  = shared_context.get(agent_key, "")
                    shared_context[agent_key] = self._truncate(
                        f"{existing}\n\n{output.result}" if existing else output.result
                    )
                    shared_context[f"step_{step_num}_result"] = self._truncate(output.result)
                    logger.debug(f"Step {step_num} ✓  stored → '{agent_key}'")
                else:
                    err = output.error or "unknown error"
                    errors.append(f"Step {step_num} ({agent_name}): {err}")
                    logger.error(f"Step {step_num} ✗  {err}")

        logger.debug(f"Context keys after all waves: {list(shared_context.keys())}")

        # ── 3. Smart output resolution ────────────────────────────────
        final_output = self._resolve_output(shared_context, task)

        # Absolute last resort: direct writer answer
        if not final_output:
            logger.warning("resolve_output found nothing — firing direct writer fallback")
            final_output = await self._direct_writer_fallback(task, task_id, shared_context)
            if errors:
                errors.append("Used direct fallback after step failures")

        memory.add_text(
            content=final_output,
            memory_type=MemoryType.RESULT,
            agent="orchestrator",
            task_id=task_id,
            metadata={"original_task": task[:200]},
        )

        elapsed = time.perf_counter() - t0
        success = bool(final_output)
        logger.info(f"=== Orchestrator done | {elapsed:.2f}s | success={success} ===")

        return WorkflowResult(
            task_id=task_id,
            original_task=task,
            plan=plan_dict,
            step_outputs=step_outputs,
            final_output=final_output,
            success=success,
            elapsed=elapsed,
            errors=errors,
        )

    # ── Smart output resolution ───────────────────────────────────────

    @staticmethod
    def _resolve_output(ctx: dict[str, Any], task: str) -> str:
        """
        Return the best available output from shared_context.

        Priority:
        1. writer_results   — most polished, audience-aware prose
        2. analyst_results  — structured analysis
        3. researcher_results — raw research synthesis
        4. step_N_results   — any step result, newest first
        5. Any context string > 100 chars that isn't a system key
        6. "" (triggers direct fallback in caller)
        """
        # 1-3: canonical agent keys
        for key in ("writer_results", "analyst_results", "researcher_results"):
            val = ctx.get(key, "").strip()
            if val:
                logger.debug(f"Output resolved via '{key}'")
                return val

        # 4: step keys, newest first
        step_nums = sorted(
            [int(m.group(1)) for k in ctx if (m := re.match(r"^step_(\d+)_result$", k))],
            reverse=True,
        )
        for n in step_nums:
            val = ctx.get(f"step_{n}_result", "").strip()
            if val:
                logger.debug(f"Output resolved via 'step_{n}_result'")
                return val

        # 5: any long-ish non-system context value
        _SYSTEM_KEYS = frozenset({
            "original_task", "memory_context", "search_results",
            "calc_results", "audience", "output_format",
        })
        for key, val in ctx.items():
            if key not in _SYSTEM_KEYS and isinstance(val, str) and len(val) > 100:
                logger.debug(f"Output resolved via opportunistic key '{key}'")
                return val.strip()

        return ""

    # ── Direct / fast-path helpers ────────────────────────────────────

    async def _run_direct(
        self,
        task: str,
        task_id: str,
        context: dict[str, Any],
        t0: float,
    ) -> WorkflowResult:
        """Run writer directly — used for simple tasks and as the fast path."""
        ctx = {**context, "original_task": task}
        output = await self._run_with_timeout(
            self._agents["writer"].run(AgentInput(task=task, task_id=task_id, context=ctx)),
            timeout=STEP_TIMEOUT_SECONDS,
            label="writer-direct",
            task_id=task_id,
        )
        final = (output.result or "").strip()
        if not final:
            final = await self._direct_writer_fallback(task, task_id, ctx)

        elapsed = time.perf_counter() - t0
        return WorkflowResult(
            task_id=task_id,
            original_task=task,
            plan={"mode": "direct", "steps": 1},
            step_outputs=[{
                "step_number":    1,
                "agent":          "writer",
                "action":         task,
                "success":        output.success,
                "elapsed":        round(output.elapsed, 3),
                "result_preview": final[:300],
            }],
            final_output=final,
            success=bool(final),
            elapsed=elapsed,
            errors=[] if output.success else [output.error or "writer failed"],
        )

    async def _direct_writer_fallback(
        self,
        task: str,
        task_id: str,
        context: dict[str, Any],
    ) -> str:
        """
        Absolute last resort: give the writer everything available and
        tell it to produce the best possible answer regardless.
        """
        ctx = {
            **context,
            "output_format": "direct answer",
            "audience": "general",
        }
        prompt = (
            "Answer the following task as completely as possible using any context provided. "
            "Do NOT say you lack information — give the most helpful answer you can.\n\n"
            f"Task: {task}"
        )
        output = await self._run_with_timeout(
            self._agents["writer"].run(AgentInput(task=prompt, task_id=task_id, context=ctx)),
            timeout=STEP_TIMEOUT_SECONDS,
            label="writer-fallback",
            task_id=task_id,
        )
        if output.success and output.result:
            return output.result
        return (
            f"Unable to complete the task due to internal errors.\n\n"
            f"Task: {task}\n\n"
            f"Please try rephrasing or breaking the task into smaller steps."
        )

    # ── Step execution with retry ─────────────────────────────────────

    async def _run_step_with_retry(
        self,
        step: dict[str, Any],
        task_id: str,
        context: dict[str, Any],
    ) -> AgentOutput:
        last_output: AgentOutput | None = None
        for attempt in range(MAX_STEP_RETRIES + 1):
            if attempt > 0:
                wait = RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                logger.warning(
                    f"Step {step['step_number']} retry {attempt}/{MAX_STEP_RETRIES} in {wait:.0f}s"
                )
                await asyncio.sleep(wait)

            output = await self._run_with_timeout(
                self._run_step(step, task_id, context),
                timeout=STEP_TIMEOUT_SECONDS,
                label=f"step-{step['step_number']}-{step['agent']}",
                task_id=task_id,
            )
            if output.success and output.result:
                return output
            last_output = output

        return last_output  # type: ignore[return-value]

    async def _run_step(
        self,
        step: dict[str, Any],
        task_id: str,
        context: dict[str, Any],
    ) -> AgentOutput:
        agent_name = self._normalise_agent(step.get("agent", "writer"))
        agent      = self._agents.get(agent_name, self._agents["writer"])
        return await agent.run(
            AgentInput(task=step["action"], task_id=task_id, context=context)
        )

    # ── Static helpers ────────────────────────────────────────────────

    @staticmethod
    async def _run_with_timeout(
        coro: Any,
        timeout: float,
        label: str = "step",
        task_id: str = "",
    ) -> AgentOutput:
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            logger.error(f"[{label}] Timed out after {timeout}s")
            return AgentOutput(
                agent=label, task_id=task_id, result="",
                elapsed=timeout, success=False,
                error=f"Timed out after {timeout}s",
            )

    @staticmethod
    def _normalise_agent(name: str) -> str:
        n = name.strip().lower()
        return _AGENT_ALIASES.get(n, n)

    @staticmethod
    def _is_simple_task(task: str) -> bool:
        if len(task.split()) > 30:
            return False
        for pat in _SIMPLE_PATTERNS:
            if re.match(pat, task.strip(), re.I):
                return True
        return False

    @staticmethod
    def _truncate(text: str) -> str:
        if len(text) <= CONTEXT_MAX_CHARS:
            return text
        half   = CONTEXT_MAX_CHARS // 2
        notice = f"\n\n[... {len(text) - CONTEXT_MAX_CHARS} chars truncated ...]\n\n"
        return text[:half] + notice + text[-half:]

    def _build_waves(self, steps: list[dict]) -> list[list[dict]]:
        completed: set[int] = set()
        remaining = list(steps)
        waves: list[list[dict]] = []
        max_iter  = len(steps) + 1
        iteration = 0

        while remaining and iteration < max_iter:
            iteration += 1
            wave = [
                s for s in remaining
                if all(dep in completed for dep in s.get("depends_on", []))
            ]
            if not wave:
                logger.warning("Circular/unresolvable dependency — forcing sequential run")
                wave = remaining[:]

            waves.append(wave)
            completed.update(s["step_number"] for s in wave)
            remaining = [s for s in remaining if s["step_number"] not in completed]

        return waves