
from __future__ import annotations

import json
import re
from typing import Dict

from loguru import logger

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType

# ── Configuration ───────────────────────────────────────────────────────

_AUDIENCE_STYLES: Dict[str, str] = {
    "executive": "Extremely concise, focus on ROI and strategic implications. Use BLUF.",
    "technical": "Assume expert knowledge. Focus on architecture and implementation.",
    "general": "Simple language, avoid jargon, use analogies.",
    "academic": "Formal, structured, evidence-based.",
    "child": "Playful, simple, engaging.",
    "skeptical": "Support claims with strong evidence. Avoid hype.",
}

_FORMAT_INSTRUCTIONS: Dict[str, str] = {
    "blog": "Engaging tone, short paragraphs, CTA at end.",
    "email": "Clear structure, formal tone.",
    "memo": "Bullet points, structured header.",
    "report": "Formal sections with executive summary.",
    "markdown": "Use headings, tables, and code blocks.",
}

# ── Prompts ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_ARCHITECT = """You are a Senior Content Architect.

Create a structured outline in JSON:
{
  "title": "...",
  "tone_strategy": "...",
  "sections": [
    { "heading": "...", "points": ["..."], "context_refs": ["researcher","analyst"] }
  ]
}
"""

_SYSTEM_PROMPT_WRITER = """You are a World-Class Copywriter.

Rules:
1. Follow the outline strictly
2. Match tone and format
3. Use provided data only
4. No hallucination
5. Avoid repetition
6. If missing info → say so clearly
"""

_SYSTEM_PROMPT_CRITIC = """You are a Chief Editor.

Return JSON:
{
  "verdict": "pass" or "needs_work",
  "score": {
    "clarity": 1-10,
    "accuracy": 1-10,
    "structure": 1-10,
    "tone": 1-10
  },
  "critique": "...",
  "rewritten_draft": "..."
}
"""

# ── Agent ───────────────────────────────────────────────────────────────

class WriterAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "writer"

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT_WRITER

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.RESULT

    def _build_prompt(self, inp: AgentInput, outline: str | None = None) -> str:
        research = inp.context.get("research_results", "")
        analysis = inp.context.get("analyst_results", "")

        audience = inp.context.get("audience", "general").lower()
        output_format = inp.context.get("output_format", "report").lower()
        max_length = inp.context.get("max_length", 1500)

        tone_instruction = _AUDIENCE_STYLES.get(audience, _AUDIENCE_STYLES["general"])
        format_instruction = _FORMAT_INSTRUCTIONS.get(output_format, "")

        parts = [
            f"TASK: {inp.task}",
            f"Tone: {tone_instruction}",
            f"Format: {format_instruction}",
            f"Length Limit: {max_length} words"
        ]

        if outline:
            parts.append(f"OUTLINE:\n{outline}")

        parts.extend([
            f"RESEARCH:\n{research}",
            f"ANALYSIS:\n{analysis}",
            "Write the final content now."
        ])

        return "\n\n".join(parts)

    async def run(self, inp: AgentInput) -> AgentOutput:

        has_context = bool(
            inp.context.get("research_results") or
            inp.context.get("analyst_results")
        )

        if not has_context:
            logger.warning("No research/analysis context provided")

        # ── Step 1: Outline ──
        outline = await self._generate_outline(inp)

        # ── Step 2: Draft ──
        prompt = self._build_prompt(inp, outline)
        try:
            draft = await self._complete(prompt, inp.max_tokens)
        except Exception as e:
            logger.error(f"[writer] LLM failed: {e}")
            raise

        # ── Step 3: Critic ──
        if len(draft) > 300:
            final = await self._critique_and_refine(draft, inp)
        else:
            final = draft

        return AgentOutput(
            agent=self.name,
            task_id=inp.task_id,
            result=final,
            elapsed=0.0,
            success=True
        )

    async def _generate_outline(self, inp: AgentInput) -> str:

        # ✅ FIXED BUG HERE
        ctx_summary = f"""
        Research: {bool(inp.context.get("research_results"))}
        Analysis: {bool(inp.context.get("analyst_results"))}
        """

        prompt = f"""
{_SYSTEM_PROMPT_ARCHITECT}

Task: {inp.task}
Context: {ctx_summary}
Output JSON:
"""

        try:
            res = await self._complete(prompt, inp.max_tokens)
            return json.dumps(json.loads(res), indent=2)
        except Exception:
            return json.dumps({
                "title": "Report",
                "sections": [
                    {"heading": "Intro", "points": ["Context"], "context_refs": []},
                    {"heading": "Analysis", "points": ["Details"], "context_refs": []},
                    {"heading": "Conclusion", "points": ["Summary"], "context_refs": []}
                ]
            })

    async def _critique_and_refine(self, draft: str, inp: AgentInput) -> str:

        prompt = f"""
{_SYSTEM_PROMPT_CRITIC}

Task: {inp.task}

Draft:
{draft[:3000]}
"""

        try:
            res = await self._complete(prompt, inp.max_tokens)
            res = re.sub(r"```.*?```", "", res, flags=re.S).strip()

            review = json.loads(res)

            # 🔥 NEW: enforce quality threshold
            if review["score"]["accuracy"] < 7:
                logger.info("Low accuracy → forcing rewrite")
                return review["rewritten_draft"]

            if review["verdict"] == "needs_work":
                return review["rewritten_draft"]

            return draft

        except Exception:
            return draft

