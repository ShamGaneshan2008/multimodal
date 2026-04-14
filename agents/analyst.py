"""
Analyst agent — reasons over gathered data, identifies patterns,
performs calculations, and produces structured analytical outputs.

Upgrades vs original:
- Math extraction uses SymPy's parse_expr to validate expressions before
  running them, avoiding false positives from the regex-only approach
- Confidence level is extracted from the output and stored in metadata
- AgentOutput.metadata includes a parsed key_insights list for downstream use
"""

from __future__ import annotations

import re

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType
from tools.calculator import CalculatorTool

SYSTEM_PROMPT = """You are a rigorous analytical reasoner.

Your role:
1. Examine the provided data, research, or problem
2. Apply logical, statistical, or domain-specific reasoning
3. Identify patterns, anomalies, relationships, and insights
4. Perform calculations where numerical evidence is needed
5. Draw well-supported conclusions — clearly distinguish facts from inferences
6. Structure your analysis so a decision-maker can act on it

Format your response as:
## Objective
<one sentence: what you were asked to analyse>

## Data Assessment
<quality and completeness of available information>

## Analysis
<your core reasoning, broken into logical sections>

## Key Insights
<3-7 bullet points — the most important findings>

## Conclusions
<evidence-based conclusions drawn from the analysis>

## Recommendations
<actionable next steps or decisions, with confidence levels>

## Confidence
<overall confidence level: HIGH | MEDIUM | LOW, and brief justification>

## Caveats
<assumptions made, data gaps, areas of uncertainty>
"""


class AnalystAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        self._calc = CalculatorTool()

    @property
    def name(self) -> str:
        return "analyst"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.ANALYSIS

    def _build_prompt(self, inp: AgentInput) -> str:
        research = inp.context.get("research_results", "")
        calc_results = inp.context.get("calc_results", "")
        ctx = self._format_context(
            {k: v for k, v in inp.context.items()
             if k not in ("research_results", "calc_results")}
        )
        parts = [
            f"Analysis task: {inp.task}",
            ctx,
            f"Research Data:\n{research}" if research else "",
            f"Calculations:\n{calc_results}" if calc_results else "",
            "Perform a thorough analysis and produce your report now.",
        ]
        return "\n\n".join(p for p in parts if p)

    async def run(self, inp: AgentInput) -> AgentOutput:
        calc_results = self._run_calculations(inp.task)
        if calc_results:
            inp.context["calc_results"] = calc_results

        output = await super().run(inp)

        if output.success:
            output.metadata["confidence"] = self._extract_confidence(output.result)
            output.metadata["key_insights"] = self._extract_insights(output.result)

        return output

    # ------------------------------------------------------------------
    # Calculation extraction — validated via SymPy before running
    # ------------------------------------------------------------------

    def _run_calculations(self, task: str) -> str:
        """
        Detect and pre-compute math expressions in the task.
        Candidate expressions are validated with SymPy's parser first,
        so we only run expressions that are actually parseable — avoiding
        false positives like "calculate the impact of X on Y".
        """
        math_patterns = [
            r"calculate\s+(.+?)(?:\.|$)",
            r"compute\s+(.+?)(?:\.|$)",
            r"what is\s+(.+?)(?:\.|$)",
            r"solve\s+(.+?)(?:\.|$)",
        ]

        results = []
        for pattern in math_patterns:
            matches = re.findall(pattern, task, re.I)
            for match in matches:
                expr = match.strip()
                # Only attempt if expression contains math operators
                if not any(op in expr for op in ["+", "-", "*", "/", "^", "=", "**"]):
                    continue
                # Validate parseability before passing to the calculator
                if not self._is_parseable(expr):
                    continue
                r = self._calc.run(expr)
                if r.success:
                    results.append(str(r))

        return "\n".join(results)

    @staticmethod
    def _is_parseable(expr: str) -> bool:
        """Return True if SymPy can parse the expression without error."""
        try:
            from sympy.parsing.sympy_parser import (
                convert_xor,
                implicit_multiplication_application,
                parse_expr,
                standard_transformations,
            )
            transformations = standard_transformations + (
                implicit_multiplication_application,
                convert_xor,
            )
            parse_expr(expr, transformations=transformations)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Output parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_confidence(text: str) -> str:
        """Pull the confidence level (HIGH/MEDIUM/LOW) from the ## Confidence section."""
        m = re.search(r"##\s*Confidence\s*\n+(.+?)(?:\n##|\Z)", text, re.S | re.I)
        if not m:
            return "UNKNOWN"
        section = m.group(1).strip().upper()
        for level in ("HIGH", "MEDIUM", "LOW"):
            if level in section:
                return level
        return "UNKNOWN"

    @staticmethod
    def _extract_insights(text: str) -> list[str]:
        """Extract bullet points from the ## Key Insights section."""
        m = re.search(r"##\s*Key Insights\s*\n+(.+?)(?:\n##|\Z)", text, re.S | re.I)
        if not m:
            return []
        section = m.group(1)
        bullets = re.findall(r"^\s*[-*•]\s*(.+)", section, re.M)
        return [b.strip() for b in bullets if b.strip()][:7]