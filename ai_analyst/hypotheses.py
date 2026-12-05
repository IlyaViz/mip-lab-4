"""Function 2: hypotheses. The LLM proposes them, but only from computed facts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from . import prompts
from .facts import Fact
from .llm import BaseLLM
from .markdown import escape_dollars
from .verify import NumberCheck, check_numbers


class Hypothesis(BaseModel):
    title: str = Field(description="Short name of the hypothesis, up to 10 words")
    observation: str = Field(description="What the data shows, with numbers from the cited facts")
    fact_ids: list[str] = Field(description="Ids of the facts this hypothesis is based on, e.g. ['F3', 'F6']")
    possible_cause: str = Field(description="Mechanism that could explain the observation")
    how_to_check: str = Field(description="Concrete data cut or experiment that would confirm or reject it")
    impact: Literal["high", "medium", "low"]


class HypothesisList(BaseModel):
    hypotheses: list[Hypothesis]


class FreeHypotheses(BaseModel):
    """Schema for the first prompt version: just a list of strings."""
    hypotheses: list[str]


@dataclass
class HypothesesReport:
    hypotheses: list[Hypothesis]
    number_check: NumberCheck
    unknown_fact_ids: list[str]
    without_facts: int
    prompt_version: str

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([h.model_dump() for h in self.hypotheses])

    def to_markdown(self) -> str:
        lines = []
        for i, h in enumerate(self.hypotheses, start=1):
            lines.append(f"**{i}. {h.title}** ({h.impact} impact; facts {', '.join(h.fact_ids)})")
            lines.append(f"- Observation: {h.observation}")
            lines.append(f"- Possible cause: {h.possible_cause}")
            lines.append(f"- How to check: {h.how_to_check}")
            lines.append("")
        lines.append(f"*Number check: {self.number_check.summary()}. Unknown fact ids: "
                     f"{', '.join(self.unknown_fact_ids) or 'none'}.*")
        return escape_dollars("\n".join(lines))


def _facts_json(facts: list[Fact]) -> str:
    return json.dumps([f.as_dict() for f in facts], ensure_ascii=False, default=str)


def suggest_hypotheses(facts: list[Fact], llm: BaseLLM, n: int = 7) -> HypothesesReport:
    """Ask for n hypotheses (5-10) grounded in the facts and check every number and fact id."""
    if not facts:
        raise ValueError("No facts given: build them with build_app_facts() first")
    n = max(5, min(10, n))
    user = prompts.HYPOTHESES_USER.format(facts=_facts_json(facts), n=n)
    result = llm.generate(prompts.HYPOTHESES_SYSTEM, user, HypothesisList, "suggest_hypotheses")
    known_ids = {f.id for f in facts}
    cited = [fid.strip() for h in result.hypotheses for fid in h.fact_ids]
    unknown = sorted({fid for fid in cited if fid not in known_ids})
    texts = [t for h in result.hypotheses for t in (h.observation, h.possible_cause, h.how_to_check)]
    check = check_numbers(texts, [f.as_dict() for f in facts])
    without = sum(1 for h in result.hypotheses if not h.fact_ids)
    return HypothesesReport(result.hypotheses, check, unknown, without, "v2")


def suggest_hypotheses_v1(facts: list[Fact], llm: BaseLLM, n: int = 7) -> dict:
    """The first, naive prompt. Kept only to compare with the current version in the demo."""
    user = prompts.HYPOTHESES_USER_V1.format(facts="\n".join(f.statement for f in facts), n=n)
    result = llm.generate(prompts.HYPOTHESES_SYSTEM_V1, user, FreeHypotheses, "suggest_hypotheses_v1")
    check = check_numbers(result.hypotheses, [f.as_dict() for f in facts])
    with_numbers = sum(1 for h in result.hypotheses if any(ch.isdigit() for ch in h))
    return {"hypotheses": result.hypotheses, "number_check": check, "with_numbers": with_numbers}
