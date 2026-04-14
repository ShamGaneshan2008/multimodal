"""
Researcher agent — gathers information using the search tool,
synthesises findings, and stores them in vector memory.

Upgrades vs original:
- _extract_queries now uses an LLM call instead of naive regex splitting,
  producing significantly better queries for complex or multi-part tasks.
- Falls back to regex heuristics if the LLM call fails (network error, etc.)
- Max queries raised from 3 → 4 for richer coverage
"""

from __future__ import annotations

import json
import re

from loguru import logger

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType
from tools.search import SearchTool

SYSTEM_PROMPT = """You are an expert research analyst with access to web search results.

Your role:
1. Analyse the research task and provided search results
2. Extract the most relevant, accurate, and up-to-date information
3. Synthesise findings into a clear, well-structured research summary
4. Always cite sources (URLs) for key claims
5. Note any conflicting information or gaps in the data
6. Be objective — do not editorialise or inject opinion

Format your response as:
## Summary
<2-4 sentence high-level overview>

## Key Findings
<bullet points with source citations>

## Detailed Analysis
<deeper dive into the most important points>

## Sources
<numbered list of URLs referenced>

## Gaps & Uncertainties
<what you couldn't find or is unclear>
"""

_QUERY_EXTRACTION_PROMPT = """You are a search query planner.

Given a research task, output a JSON array of 1–4 targeted web search queries that
together would gather all the information needed to complete the task.

Rules:
- Each query must be short (3–8 words), specific, and independently useful
- Do not repeat the same topic with different wording
- Cover different aspects of the task across queries
- Output ONLY valid JSON — a flat array of strings, no other text

Example output: ["Python asyncio tutorial 2024", "asyncio vs threading performance"]
"""


class ResearcherAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        self._search = SearchTool()

    @property
    def name(self) -> str:
        return "researcher"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.RESEARCH

    def _build_prompt(self, inp: AgentInput) -> str:
        search_results = inp.context.get("search_results", "")
        ctx = self._format_context(
            {k: v for k, v in inp.context.items() if k != "search_results"}
        )
        parts = [
            f"Research task: {inp.task}",
            ctx,
            f"Search Results:\n{search_results}" if search_results else "",
            "Synthesise the above into a comprehensive research report.",
        ]
        return "\n\n".join(p for p in parts if p)

    async def run(self, inp: AgentInput) -> AgentOutput:
        queries = await self._extract_queries_llm(inp.task)
        logger.info(f"[researcher] Running {len(queries)} search(es): {queries}")

        responses = await self._search.multi_search(queries, max_results_each=4)
        all_results = "\n\n".join(r.formatted for r in responses)
        inp.context["search_results"] = all_results

        output = await super().run(inp)

        for resp in responses:
            for sr in resp.results:
                self._memory.add_text(
                    content=f"{sr.title}: {sr.snippet}",
                    memory_type=MemoryType.CONTEXT,
                    agent=self.name,
                    task_id=inp.task_id,
                    metadata={"url": sr.url, "query": resp.query},
                )
        return output

    # ------------------------------------------------------------------
    # Query extraction — LLM-based with regex fallback
    # ------------------------------------------------------------------

    async def _extract_queries_llm(self, task: str) -> list[str]:
        """
        Use the configured LLM to generate targeted search queries.
        Falls back to _extract_queries_regex on any error.
        """
        try:
            raw = await self._complete(_QUERY_EXTRACTION_PROMPT + f"\n\nTask: {task}", max_tokens=256)
            # Strip markdown fences if model wraps the output
            cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
            queries = json.loads(cleaned)
            if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
                queries = [q.strip() for q in queries if q.strip()][:4]
                if queries:
                    logger.debug(f"[researcher] LLM queries: {queries}")
                    return queries
        except Exception as exc:
            logger.warning(f"[researcher] LLM query extraction failed ({exc}) — using regex fallback")

        return self._extract_queries_regex(task)

    def _extract_queries_regex(self, task: str) -> list[str]:
        """
        Fallback: simple heuristic splitting used when the LLM call fails.
        Kept from the original implementation.
        """
        task_clean = re.sub(
            r"\b(please|could you|i need|find out about|research)\b",
            "", task, flags=re.I
        ).strip()

        if len(task_clean.split()) <= 8:
            return [task_clean]

        parts = re.split(r"\band\b|\bas well as\b|\balso\b", task_clean, flags=re.I)
        queries = [p.strip() for p in parts if p.strip()]
        return queries[:4] if queries else [task_clean]