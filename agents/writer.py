"""
Writer agent — synthesises all upstream outputs into polished,
audience-appropriate final content.
"""

from __future__ import annotations

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType

SYSTEM_PROMPT = """You are an expert writer and communicator.

Your role: transform structured research and analysis into clear, compelling,
and well-organised written output tailored to the specified audience and format.

Principles:
- Clarity above all — every sentence must earn its place
- Use active voice and concrete language
- Structure content with logical flow: context → findings → implications
- Match tone and depth to the audience (executive, technical, general public)
- Cite sources appropriately but don't interrupt the reading flow
- End with clear next steps or takeaways

Default output format (adapt to audience):
# [Title]

## Executive Summary
<3-5 sentences covering the most important points>

## Background
<context needed to understand the findings>

## Main Content
<the core material, logically organised>

## Key Takeaways
<3-5 actionable or memorable points>

## References
<sources, if applicable>
"""


class WriterAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "writer"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.RESULT

    def _build_prompt(self, inp: AgentInput) -> str:
        research = inp.context.get("research_results", "")
        analysis = inp.context.get("analysis_results", "")
        audience = inp.context.get("audience", "general")
        output_format = inp.context.get("output_format", "report")
        ctx = self._format_context(
            {k: v for k, v in inp.context.items()
             if k not in ("research_results", "analysis_results",
                          "audience", "output_format")}
        )
        parts = [
            f"Writing task: {inp.task}",
            f"Audience: {audience}",
            f"Output format: {output_format}",
            ctx,
            f"Research:\n{research}" if research else "",
            f"Analysis:\n{analysis}" if analysis else "",
            "Write the final output now. Be thorough and polished.",
        ]
        return "\n\n".join(p for p in parts if p)