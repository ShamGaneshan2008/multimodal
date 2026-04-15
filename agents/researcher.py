from __future__ import annotations

import json
import re
from datetime import datetime
from typing import List, Any
from urllib.parse import urlparse

from loguru import logger

from agents.base import AgentInput, AgentOutput, BaseAgent
from memory.vector_store import MemoryType
from tools.search import SearchTool

# ── NEW: Filtering + Quality Config ───────────────────────────────
BLOCKED_DOMAINS = [
    "zhihu.com",
    "baidu.com",
    "csdn.net",
    "weibo.com"
]

TRUSTED_DOMAINS = [
    ".gov",
    ".edu",
    "arxiv.org",
    "ieee.org",
    "nature.com",
    "sciencedirect.com"
]

MAX_SOURCES_TO_STORE = 10
MAX_RESULTS = 15

# ── System Prompts ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior investigative journalist and expert research analyst.

Your Objective:
Synthesize the provided search results into a masterful, accurate, and well-sourced report.

Strict Guidelines:
1. **Precision**: Stick strictly to the facts found in the search results. Do not hallucinate.
2. **Citations**: Every factual claim MUST reference a source ID [1], [2], etc.
3. **Critical Analysis**: Compare conflicting sources. Note which sources are more authoritative (e.g., .gov, .edu vs. blogs).
4. **Structure**: Use clear markdown headers.
5. **Currency**: Explicitly mention if the data appears outdated (older than 2 years).

Required Output Format:
## Executive Summary
<High-level overview of the topic based on findings>

## Key Findings
- **Insight 1**: Description with citation [1].
- **Insight 2**: Description with citation [2].

## Comparative Analysis
<Discuss conflicting info, consensus, or debates found in sources>

## Detailed Breakdown
<Deep dive into specific technical or complex aspects>

## References
1. [Source Title](URL) - <Brief credibility note>
2. [Source Title](URL) - <Brief credibility note>
"""

# ── Agent Implementation ────────────────────────────────────────────────

class ResearcherAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__()
        self._search = SearchTool()
        self._current_year = datetime.now().year

    def _build_prompt(self, inp: AgentInput) -> str:
        parts = [f"Task: {inp.task}"]

        # Add search results if available
        if "search_results" in inp.context:
            parts.append("Search Results:\n" + inp.context["search_results"])

        parts.append("Generate a structured research report based on the above data.")

        return "\n\n".join(parts)

    @property
    def name(self) -> str:
        return "researcher"

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    @property
    def memory_type(self) -> MemoryType:
        return MemoryType.RESEARCH

    # ── NEW: Cleaning ─────────────────────────────────────────────
    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[^\x00-\x7F]+", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # ── NEW: Source Scoring ──────────────────────────────────────
    def _score_source(self, url: str) -> int:
        domain = urlparse(url).netloc
        if any(domain.endswith(t) for t in TRUSTED_DOMAINS):
            return 3
        if "medium.com" in domain:
            return 1
        return 2

    # ── NEW: Filtering ───────────────────────────────────────────
    def _filter_results(self, responses: List[Any]) -> List[Any]:
        filtered = []
        for resp in responses:
            good_results = []
            for res in resp.results:
                domain = urlparse(res.url).netloc.lower()
                if any(bad in domain for bad in BLOCKED_DOMAINS):
                    continue
                good_results.append(res)

            if good_results:
                resp.results = good_results
                filtered.append(resp)
        return filtered

    async def run(self, inp: AgentInput) -> AgentOutput:

        initial_queries = await self._generate_queries(inp.task)
        initial_queries = self._inject_temporal_bias(initial_queries)

        logger.info(f"[researcher] Round 1: {len(initial_queries)} queries")
        all_search_responses = await self._execute_searches(initial_queries)

        # APPLY FILTER
        all_search_responses = self._filter_results(all_search_responses)

        findings_summary = self._summarize_search_results(all_search_responses)

        needs_followup = len(all_search_responses) < 5 or self._is_sparse_findings(findings_summary)

        if needs_followup:
            logger.info("[researcher] Information gaps detected. Initiating Round 2...")
            followup_queries = await self._generate_gap_queries(inp.task, findings_summary)
            followup_queries = self._inject_temporal_bias(followup_queries)

            round2_responses = await self._execute_searches(followup_queries)
            round2_responses = self._filter_results(round2_responses)

            all_search_responses.extend(round2_responses)
            all_search_responses = self._deduplicate_results(all_search_responses)

        #  FLATTEN + SCORE + LIMIT (WITHOUT BREAKING STRUCTURE)
        flat_results = []
        for resp in all_search_responses:
            flat_results.extend(resp.results)

        flat_results = sorted(flat_results, key=lambda x: self._score_source(x.url), reverse=True)
        flat_results = flat_results[:MAX_RESULTS]

        #  PRESERVE ORIGINAL STRUCTURE
        idx = 0
        for resp in all_search_responses:
            new_results = []
            for _ in resp.results:
                if idx < len(flat_results):
                    new_results.append(flat_results[idx])
                    idx += 1
            resp.results = new_results

        formatted_results = self._format_search_results(all_search_responses)
        inp.context["search_results"] = formatted_results

        output = await super().run(inp)

        if output.success and output.result:
            self._memory.add_text(
                content=f"Research Summary for '{inp.task}':\n{output.result}",
                memory_type=MemoryType.RESULT,
                agent=self.name,
                task_id=inp.task_id,
                metadata={"sources": len(flat_results)}
            )

        #  LIMITED MEMORY STORAGE
        count = 0
        for resp in all_search_responses:
            for sr in resp.results:
                if count >= MAX_SOURCES_TO_STORE:
                    break
                self._memory.add_text(
                    content=f"Source: {sr.title}",
                    memory_type=MemoryType.CONTEXT,
                    agent=self.name,
                    task_id=inp.task_id,
                    metadata={"url": sr.url}
                )
                count += 1

        return output

    def _format_search_results(self, responses: List[Any]) -> str:
        formatted_blocks = []
        idx_counter = 1

        for resp in responses:
            for res in resp.results:
                domain = urlparse(res.url or "").netloc.lower()
                title = self._clean_text(res.title)
                snippet = self._clean_text(res.snippet or "")[:300]
                block = (
                    f"[{idx_counter}] {title} | {domain}\n"
                    f"URL: {res.url}\n"
                    f"Snippet: {snippet}\n"
                )
                formatted_blocks.append(block)
                idx_counter += 1

        return "\n".join(formatted_blocks)