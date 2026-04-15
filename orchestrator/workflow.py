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
STEP_TIMEOUT_SECONDS = 120      # Base timeout (can scale dynamically)
MAX_STEP_RETRIES     = 3        # Increased retries for "smart" recovery
RETRY_BACKOFF_BASE   = 1.5      # Faster backoff
CONTEXT_MAX_CHARS    = 12_000
EARLY_EXIT_CONFIDENCE = 0.9     # Threshold (simulated) for stopping early

# Patterns indicating a failed/guard-railed response
_REFUSAL_PATTERNS = [
    r"i cannot (answer|fulfill|provide|help)",
    r"as an ai (language model|assistant)",
    r"i'm sorry, but i cannot",
    r"i don't have (information|access)",
    r"that is not appropriate",
]

_AGENT_ALIASES: dict[str, str] = {
    "research": "researcher", "researching": "researcher",
    "analysis": "analyst", "analyze": "analyst", "analyse": "analyst",
    "write": "writer", "writing": "writer", "summarise": "writer",
    "summarize": "writer", "report": "writer",
    "review": "critic", # New alias support
}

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
    steps_skipped: list[int] = field(default_factory=list) # Track early exits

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
            "steps_skipped":   self.steps_skipped,
        }

class Orchestrator:
    """
    Cognitive multi-agent workflow executor with memory injection,
    early exit strategies, and refusal detection.
    """

    def __init__(self) -> None:
        self._planner = PlannerAgent()
        self._agents: dict[str, Any] = {
            "researcher": ResearcherAgent(),
            "analyst":    AnalystAgent(),
            "writer":     WriterAgent(),
        }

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
        skipped_steps: list[int] = []

        logger.info(f"=== Orchestrator Start | task_id={task_id} ===")
        logger.info(f"Task: {task!r}")

        # ── 0. Smart Context Injection (RAG) ──────────────────────────
        # Retrieve relevant past memories BEFORE planning to ground the agents
        memory_context = ""
        try:
            # Assuming memory object has a search method
            relevant_memories = memory.search(task, top_k=2)
            if relevant_memories:
                memory_context = "\n--- RELEVANT PAST CONTEXT ---\n" + \
                                 "\n".join([m.content for m in relevant_memories])
                context["memory_context"] = memory_context
                logger.info(f"Injected {len(relevant_memories)} relevant memory snippets.")
        except Exception as e:
            logger.debug(f"Memory retrieval skipped: {e}")

        # ── 1. Fast path for simple tasks ───────────────────────────────
        if self._is_simple_task(task):
            logger.info("[orchestrator] Simple task detected — fast path")
            return await self._run_direct(task, task_id, context, t0)

        # ── 2. Cognitive Planning ───────────────────────────────────────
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
            logger.warning(f"Planner failed: {plan_output.error} — attempting auto-route")
            errors.append(f"Planner: {plan_output.error}")
            steps = [
                {"step_number": 1, "agent": "writer", "action": task,
                 "depends_on": [], "priority": "high"}
            ]

        # Normalise agents
        for s in steps:
            s["agent"] = self._normalise_agent(s.get("agent", "writer"))

        logger.info(f"Plan Generated: {len(steps)} steps | complexity={plan_dict.get('complexity', '?')}")

        # ── 3. Execution Waves with Early Exit & Self-Healing ──────────
        shared_context: dict[str, Any] = dict(context)
        shared_context["original_task"] = task
        step_outputs: list[dict[str, Any]] = []

        waves = self._build_waves(steps)

        for wave_idx, wave in enumerate(waves):
            if cancel_event and cancel_event.is_set():
                errors.append("Cancelled by user")
                break

            wave_nums = [s['step_number'] for s in wave]
            logger.info(f"Wave {wave_idx+1}/{len(waves)}: executing steps {wave_nums}")

            # Dynamic Timeout: Allow more time if the prompt is long (complex reasoning)
            wave_timeout = STEP_TIMEOUT_SECONDS
            if len(task) > 200: wave_timeout += 30

            wave_results: list[AgentOutput] = await asyncio.gather(*[
                self._run_step_with_retry(s, task_id, dict(shared_context))
                for s in wave
            ])

            # Process results
            wave_success = True
            for step, output in zip(wave, wave_results):
                step_num   = step["step_number"]
                agent_name = step["agent"]

                # Validation: Check for AI refusal/guardrails
                if not self._validate_output_content(output.result or ""):
                    logger.warning(f"Step {step_num} result looks like a refusal/guardrail. Marking as soft fail.")
                    output.success = False
                    output.error = "Content validation failed (likely refusal)"

                if output.success and output.result:
                    self._update_context(shared_context, step_num, agent_name, output.result)
                    step_outputs.append({
                        "step_number": step_num,
                        "agent": agent_name,
                        "action": step["action"],
                        "success": True,
                        "elapsed": round(output.elapsed, 3),
                    })
                else:
                    wave_success = False
                    err = output.error or "unknown error"
                    errors.append(f"Step {step_num} ({agent_name}): {err}")

                    # Self-Healing: Add failure note to context for downstream agents
                    shared_context[f"step_{step_num}_error"] = err
                    step_outputs.append({
                        "step_number": step_num,
                        "agent": agent_name,
                        "action": step["action"],
                        "success": False,
                        "error": err,
                    })

            # ── 4. Early Exit Check ────────────────────────────────────
            # "Are we done?" Check after every wave
            if wave_success:
                potential_answer = self._resolve_output(shared_context, task)

                # Heuristic: If we have a long, detailed answer from Writer/Analyst, stop.
                # We don't run a full LLM check here to save latency, just length/quality heuristics.
                if len(potential_answer) > 400 and "writer" in shared_context:
                    logger.info(f"Early Exit Triggered: Sufficient content generated after wave {wave_idx+1}")
                    # Skip remaining steps
                    remaining_steps = [s for w in waves[wave_idx+1:] for s in w]
                    skipped_steps.extend([s['step_number'] for s in remaining_steps])
                    break

        # ── 5. Intelligent Final Resolution ─────────────────────────────
        final_output = self._resolve_output(shared_context, task)

        # Last Resort: Fallback writer if everything else failed
        if not final_output or len(final_output) < 50:
            logger.warning("Resolution failed or too short — using direct writer fallback")
            final_output = await self._direct_writer_fallback(task, task_id, shared_context)
            if errors: errors.append("Used direct fallback due to poor step results")

        # Store result to memory for future RAG
        memory.add_text(
            content=final_output,
            memory_type=MemoryType.RESULT,
            agent="orchestrator",
            task_id=task_id,
            metadata={"original_task": task[:200], "success": bool(final_output)},
        )

        elapsed = time.perf_counter() - t0
        success = bool(final_output)
        logger.info(f"=== Orchestrator Complete | {elapsed:.2f}s | success={success} ===")

        return WorkflowResult(
            task_id=task_id,
            original_task=task,
            plan=plan_dict,
            step_outputs=step_outputs,
            final_output=final_output,
            success=success,
            elapsed=elapsed,
            errors=errors,
            steps_skipped=skipped_steps,
        )

    # ── Helpers ────────────────────────────────────────────────────────

    def _validate_output_content(self, text: str) -> bool:
        """Checks for refusal patterns or empty content."""
        if not text or len(text) < 20:
            return False
        lower = text.lower()
        for pattern in _REFUSAL_PATTERNS:
            if re.search(pattern, lower):
                return False
        return True

    def _update_context(self, ctx: dict, step_num: int, agent: str, result: str):
        """Updates context with smart truncation and key management."""
        result = self._truncate(result)
        agent_key = f"{agent}_results"
        existing = ctx.get(agent_key, "")
        ctx[agent_key] = f"{existing}\n\n{result}" if existing else result
        ctx[f"step_{step_num}_result"] = result
        logger.debug(f"Step {step_num} output merged -> {agent_key}")

    @staticmethod
    def _resolve_output(ctx: dict[str, Any], task: str) -> str:
        # Priority 1: Writer (Polished)
        val = ctx.get("writer_results", "").strip()
        if len(val) > 200: return val

        # Priority 2: Analyst (Structured)
        val = ctx.get("analyst_results", "").strip()
        if len(val) > 200: return val

        # Priority 3: Researcher (Raw data)
        val = ctx.get("researcher_results", "").strip()
        if len(val) > 200: return val

        # Priority 4: Newest Step
        step_keys = sorted([k for k in ctx if k.startswith("step_") and k.endswith("_result")], reverse=True)
        for k in step_keys:
            val = ctx.get(k, "").strip()
            if len(val) > 100: return val

        return ""

    async def _run_step_with_retry(
        self,
        step: dict[str, Any],
        task_id: str,
        context: dict[str, Any],
    ) -> AgentOutput:
        last_error = None
        for attempt in range(MAX_STEP_RETRIES):
            if attempt > 0:
                # On retry, tell the agent it failed previously (Self-correction hint)
                context["retry_context"] = f"Previous attempt {attempt} failed. Please try a different approach."
                wait = RETRY_BACKOFF_BASE * (2 ** (attempt - 1))
                await asyncio.sleep(wait)

            output = await self._run_step(step, task_id, context)

            # If success AND content validation passed
            if output.success and self._validate_output_content(output.result or ""):
                return output

            last_error = output.error
            logger.warning(f"Step {step['step_number']} attempt {attempt+1} failed validation.")

        return AgentOutput(
            agent=step["agent"],
            task_id=task_id,
            result="",
            elapsed=0,
            success=False,
            error=f"Max retries reached. Last error: {last_error}"
        )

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

    async def _run_direct(self, task: str, task_id: str, context: dict, t0: float) -> WorkflowResult:
        # Simplified for brevity, mirrors main logic but single step
        ctx = {**context, "original_task": task}
        output = await self._run_with_timeout(
            self._agents["writer"].run(AgentInput(task=task, task_id=task_id, context=ctx)),
            timeout=STEP_TIMEOUT_SECONDS,
            label="writer-direct",
            task_id=task_id,
        )
        final = (output.result or "").strip()

        elapsed = time.perf_counter() - t0
        return WorkflowResult(
            task_id=task_id, original_task=task, plan={"mode": "direct"},
            step_outputs=[], final_output=final, success=bool(final),
            elapsed=elapsed, errors=[] if output.success else [output.error]
        )

    async def _direct_writer_fallback(self, task: str, task_id: str, context: dict) -> str:
        logger.info("Executing Writer Fallback...")
        ctx = {**context, "output_format": "direct answer", "audience": "general"}
        # Remove error keys to avoid confusing the writer
        ctx = {k:v for k,v in ctx.items() if "error" not in k.lower()}

        prompt = f"Task: {task}\nProvide the best possible answer based on the context."
        output = await self._run_with_timeout(
            self._agents["writer"].run(AgentInput(task=prompt, task_id=task_id, context=ctx)),
            timeout=60, # Shorter timeout for fallback
            label="writer-fallback",
            task_id=task_id,
        )
        return output.result if output.success else "I apologize, but I couldn't generate a response."

    @staticmethod
    async def _run_with_timeout(coro: Any, timeout: float, label: str, task_id: str) -> AgentOutput:
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            logger.error(f"[{label}] Timed out")
            return AgentOutput(agent=label, task_id=task_id, result="", elapsed=timeout, success=False, error="Timeout")

    @staticmethod
    def _normalise_agent(name: str) -> str:
        return _AGENT_ALIASES.get(name.strip().lower(), name.strip().lower())

    @staticmethod
    def _is_simple_task(task: str) -> bool:
        if len(task.split()) > 25: return False
        return any(re.match(p, task.strip(), re.I) for p in _SIMPLE_PATTERNS)

    @staticmethod
    def _truncate(text: str) -> str:
        if len(text) <= CONTEXT_MAX_CHARS: return text
        half = CONTEXT_MAX_CHARS // 2
        return text[:half] + f"\n\n[... truncated {len(text)-CONTEXT_MAX_CHARS} chars ...]\n\n" + text[-half:]

    def _build_waves(self, steps: list[dict]) -> list[list[dict]]:
        completed = set()
        remaining = list(steps)
        waves = []
        iteration = 0
        max_iter = len(steps) + 2

        while remaining and iteration < max_iter:
            iteration += 1
            # Find steps whose dependencies are met
            wave = [
                s for s in remaining
                if all(d in completed for d in s.get("depends_on", []))
            ]

            if not wave:
                # Fallback for circular dependency or bad planner output
                logger.warning("Dependency resolution stalled, forcing sequential execution")
                wave = [remaining[0]]

            waves.append(wave)
            completed.update(s["step_number"] for s in wave)
            remaining = [s for s in remaining if s['step_number'] not in completed]

        return waves