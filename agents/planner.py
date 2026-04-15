"""
Planner agent — decomposes a high-level goal into an ordered, structured plan
that the orchestrator can dispatch to specialist agents.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from loguru import logger

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType


@dataclass
class TaskStep:
    step_number: int
    agent: str          # "researcher" | "analyst" | "writer"
    action: str
    depends_on: list[int]
    priority: str       # "high" | "medium" | "low"

    def __str__(self) -> str:
        deps = f" (after steps {self.depends_on})" if self.depends_on else ""
        return f"Step {self.step_number} [{self.agent}]: {self.action}{deps}"


@dataclass
class Plan:
    goal: str
    steps: list[TaskStep]
    estimated_complexity: str   # "low" | "medium" | "high"
    notes: str

    def __str__(self) -> str:
        lines = [
            f"Goal: {self.goal}",
            f"Complexity: {self.estimated_complexity}",
            f"Steps ({len(self.steps)}):",
        ]
        for step in self.steps:
            lines.append(f"  {step}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)


SYSTEM_PROMPT = """You are a strategic task planner for an autonomous AI system.

Your role is to analyse a goal and produce a precise, executable plan.

Available agents:
- researcher: Gathers information from the web and knowledge base
- analyst:    Analyses data, identifies patterns, draws conclusions
- writer:     Produces polished written output (reports, summaries, code)

Output ONLY valid JSON in this exact schema (no markdown, no preamble):
{
  "goal": "<restatement of the goal>",
  "estimated_complexity": "low|medium|high",
  "notes": "<any important constraints or caveats>",
  "steps": [
    {
      "step_number": 1,
      "agent": "researcher|analyst|writer",
      "action": "<clear, specific instruction for this agent>",
      "depends_on": [],
      "priority": "high|medium|low"
    }
  ]
}

Rules:
1. steps must be ordered: dependencies always have lower step numbers
2. parallel steps (no shared dependencies) should be grouped at the same dependency level
3. every goal needs at least one step
4. actions must be self-contained — the agent receives only that action + shared context
5. maximum 8 steps — decompose further only if truly necessary
"""


class PlannerAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "planner"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.PLAN

    def _build_prompt(self, inp: AgentInput) -> str:
        parts = [f"Goal: {inp.task}"]
        ctx = self._format_context(inp.context)
        if ctx:
            parts.append(ctx)
        parts.append("Produce the JSON plan now.")
        return "\n\n".join(parts)

    async def run(self, inp: AgentInput) -> AgentOutput:
        output = await super().run(inp)
        if output.success:
            plan = self._parse_plan(output.result, inp.task)
            if plan:
                output.result = str(plan)
                output.metadata["plan"] = self._plan_to_dict(plan)
            else:
                logger.warning("[planner] Could not parse plan JSON — using raw output")
        return output

    # ------------------------------------------------------------------
    # Plan parsing
    # ------------------------------------------------------------------

    def _parse_plan(self, raw: str, goal: str) -> Plan | None:
        try:
            # Strip markdown fences if present
            cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
            data = json.loads(cleaned)
            steps = [
                TaskStep(
                    step_number=s["step_number"],
                    agent=s["agent"],
                    action=s["action"],
                    depends_on=s.get("depends_on", []),
                    priority=s.get("priority", "medium"),
                )
                for s in data.get("steps", [])
            ]
            return Plan(
                goal=data.get("goal", goal),
                steps=steps,
                estimated_complexity=data.get("estimated_complexity", "medium"),
                notes=data.get("notes", ""),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.error(f"[planner] Plan parse error: {exc}")
            return None

    def _plan_to_dict(self, plan: Plan) -> dict:
        return {
            "goal": plan.goal,
            "complexity": plan.estimated_complexity,
            "notes": plan.notes,
            "steps": [
                {
                    "step_number": s.step_number,
                    "agent": s.agent,
                    "action": s.action,
                    "depends_on": s.depends_on,
                    "priority": s.priority,
                }
                for s in plan.steps
            ],
        }

    def _validate_plan(self, plan: Plan) -> Plan:
        valid_agents = {"researcher", "analyst", "writer"}

        cleaned_steps = []
        seen_steps = set()

        for step in plan.steps:
            # Fix invalid agent names
            if step.agent not in valid_agents:
                logger.warning(f"[planner] Invalid agent '{step.agent}' → defaulting to researcher")
                step.agent = "researcher"

            # Fix invalid dependencies
            step.depends_on = [
                d for d in step.depends_on
                if isinstance(d, int) and d < step.step_number
            ]

            # Ensure step_number is valid
            if not isinstance(step.step_number, int) or step.step_number <= 0:
                logger.warning("[planner] Invalid step number → skipping step")
                continue

            # Ensure unique step numbers
            if step.step_number in seen_steps:
                logger.warning(f"[planner] Duplicate step number {step.step_number} → skipped")
                continue
            seen_steps.add(step.step_number)

            cleaned_steps.append(step)

        # Keep order safe
        cleaned_steps.sort(key=lambda x: x.step_number)

        # Limit to 8 steps
        plan.steps = cleaned_steps[:8]

        return plan