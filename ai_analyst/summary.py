"""Function 5: executive summary from metrics that were already computed."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from . import prompts
from .llm import BaseLLM
from .markdown import escape_dollars
from .verify import NumberCheck, check_numbers, texts_of


WORD_LIMIT = 120
SHORTEN = ("\n\nYour previous summary had {words} words, which is too long. Write it again in at most 100 words: "
           "shorter bullets, keep only the most important numbers.")


class ExecSummary(BaseModel):
    headline: str
    what_happened: list[str] = Field(description="Up to 3 short bullet points")
    why_it_matters: str
    next_steps: list[str] = Field(description="Up to 3 concrete actions")


@dataclass
class SummaryReport:
    summary: ExecSummary
    number_check: NumberCheck
    words: int

    def to_markdown(self) -> str:
        s = self.summary
        lines = [f"**{s.headline}**", ""] + [f"- {x}" for x in s.what_happened]
        lines += ["", f"Why it matters: {s.why_it_matters}", "", "Next steps:"] + [f"{i}. {x}" for i, x in enumerate(s.next_steps, 1)]
        limit = "" if self.words <= WORD_LIMIT else f" (over the {WORD_LIMIT}-word limit)"
        lines += ["", f"*{self.words} words{limit}. Number check: {self.number_check.summary()}*"]
        return escape_dollars("\n".join(lines))


def executive_summary(metrics: Any, llm: BaseLLM, audience: str = "product manager") -> SummaryReport:
    """Turn computed metrics (a dict, list or anything JSON-serialisable) into a short business text."""
    if not metrics:
        raise ValueError("No metrics given")
    system = prompts.SUMMARY_SYSTEM.format(audience=audience)
    user = prompts.SUMMARY_USER.format(facts=json.dumps(metrics, ensure_ascii=False, default=str))
    summary = llm.generate(system, user, ExecSummary, "executive_summary")
    words = _count_words(summary)
    if words > WORD_LIMIT:  # one more try with the exact word count, like a human editor would ask
        retry = user + SHORTEN.format(words=words)
        summary = llm.generate(system, retry, ExecSummary, "executive_summary_shorten")
        words = _count_words(summary)
    return SummaryReport(summary, check_numbers(texts_of(summary), metrics), words)


def _count_words(summary: ExecSummary) -> int:
    return sum(len(t.split()) for t in texts_of(summary))
