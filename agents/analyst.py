
from __future__ import annotations

import json
import re
from typing import Dict, List, Any

from loguru import logger

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType
from tools.calculator import CalculatorTool 

# ── Prompts ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_DATA_SCIENTIST = """You are a Senior Data Scientist and Quantitative Analyst.

Your objective: Transform unstructured research into actionable insights using rigorous logic.

Core Competencies:
1. Extract structured data (numbers, %, dates)
2. Perform real calculations where possible
3. Distinguish correlation vs causation
4. Generate realistic scenarios

STRICT RULES:
- Do NOT invent numbers
- If data is missing → say "Insufficient data"
- Prefer calculations over assumptions

Output Structure:
1. Data Snapshot (JSON)
2. Analysis
3. Key Insights (bullets)
4. Scenarios:
   - Best Case
   - Worst Case
   - Most Likely
"""

_EXTRACT_DATA_PROMPT = """Extract all quantitative and high-value qualitative data points.

Format JSON: key = metric, value = data.

Text:
{text}

Output JSON:
"""

# ── Agent Implementation ────────────────────────────────────────────────

class AnalystAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        self._calc = CalculatorTool()
        self._supports_code_execution = True 

    @property
    def name(self) -> str:
        return "analyst"

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT_DATA_SCIENTIST

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.ANALYSIS

    def _build_prompt(self, inp: AgentInput, extracted_data: Dict = None) -> str:
        research = inp.context.get("research_results", "")
        calc_results = inp.context.get("calc_results", "")
        
        ctx = self._format_context(
            {k: v for k, v in inp.context.items()
             if k not in ("research_results", "calc_results")}
        )
        
        parts = [
            f"ANALYSIS OBJECTIVE: {inp.task}",
            f"Source Quality: {inp.context.get('source_quality', 'unknown')}",
            f"--- STRUCTURED DATA ---\n{json.dumps(extracted_data, indent=2)}" if extracted_data else "No structured data.",
            "--- RAW CONTEXT ---",
            f"Research:\n{research}" if research else "",
            f"Calculations:\n{calc_results}" if calc_results else "",
            f"Additional Context:\n{ctx}" if ctx else "",
            "\n--- INSTRUCTIONS ---\nAnalyze data and produce structured output."
        ]
        return "\n\n".join(p for p in parts if p)

    async def run(self, inp: AgentInput) -> AgentOutput:
        extracted_data = await self._extract_structured_data(inp)
        extracted_data = self._clean_data(extracted_data)

        data_quality_score = self._assess_data_quality(extracted_data)
        logger.info(f"[analyst] Data quality: {data_quality_score}/10")

        calc_results = ""
        if data_quality_score > 3 and extracted_data:
            calc_results = await self._run_computational_analysis(extracted_data, inp.task)
            if calc_results:
                inp.context["calc_results"] = calc_results

        inp.context["source_quality"] = inp.context.get("source_quality", "medium")

        output = await super().run(
            AgentInput(
                task=inp.task,
                task_id=inp.task_id,
                context={**inp.context, "extracted_data": json.dumps(extracted_data)}
            )
        )

        if output.success:
            output.metadata["confidence"] = self._extract_confidence(output.result)
            output.metadata["key_insights"] = self._extract_insights(output.result)
            output.metadata["data_quality_score"] = data_quality_score
            output.metadata["extracted_entities"] = list(extracted_data.keys())

            if data_quality_score < 4:
                output.result += "\n\n*** WARNING: Low Data Quality ***"

        return output

    # ── Helpers ─────────────────────────────────────────────────────────

    def _safe_json_load(self, text: str) -> Dict:
        try:
            text = re.sub(r"```(?:json)?|```", "", text).strip()
            return json.loads(text)
        except Exception:
            logger.warning("JSON parse failed")
            return {}

    def _clean_data(self, data: Dict) -> Dict:
        cleaned = {}
        for k, v in data.items():
            if isinstance(v, (int, float)):
                cleaned[k] = v
            elif isinstance(v, str) and re.search(r"\d", v):
                cleaned[k] = v
        return cleaned

    async def _extract_structured_data(self, inp: AgentInput) -> Dict[str, Any]:
        text = inp.context.get("research_results", "")
        if not text:
            return {}

        try:
            prompt = _EXTRACT_DATA_PROMPT.format(text=text[:2000])
            response = await self._complete(prompt, max_tokens=800)
            return self._safe_json_load(response)
        except Exception as e:
            logger.warning(f"Extraction failed: {e}")
            return {}

    def _assess_data_quality(self, data: Dict) -> int:
        if not data:
            return 0

        score = 1
        num_count = 0

        for v in data.values():
            if isinstance(v, (int, float)):
                score += 2
                num_count += 1
            elif isinstance(v, str) and re.search(r"\d", v):
                score += 1
                num_count += 1

        if len(data) > 5:
            score += 2
        if num_count > 3:
            score += 2

        return min(score, 10)

    async def _run_computational_analysis(self, data: Dict, task: str) -> str:

        # Try real calculation first
        numeric_values = [v for v in data.values() if isinstance(v, (int, float))]

        if len(numeric_values) >= 2:
            try:
                expr = " + ".join(map(str, numeric_values))
                result = self._calc.run(expr)
                return f"Computed Sum: {result}"
            except Exception:
                pass

        try:
            prompt = (
                "Perform necessary calculations.\n"
                f"Data: {json.dumps(data)}\n"
                f"Task: {task}"
            )
            result = await self._complete(prompt, max_tokens=400)
            return f"Computed:\n{result}"
        except Exception as e:
            logger.error(f"Computation failed: {e}")
            return ""

    @staticmethod
    def _extract_confidence(text: str) -> str:
        if "HIGH" in text.upper():
            return "HIGH"
        if "LOW" in text.upper():
            return "LOW"
        return "MEDIUM"

    @staticmethod
    def _extract_insights(text: str) -> List[str]:
        bullets = re.findall(r"[-*•] (.+)", text)
        return bullets[:5]

