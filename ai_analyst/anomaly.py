"""Function 4: explain why a metric went up or down between two periods.

Pandas splits the change into contributions of segments (platform, country, ...).
The LLM reads the decomposition and writes the explanation and a hypothesis.
All metrics are daily averages, so periods of different length can be compared
and segment contributions add up to the total change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from . import prompts
from .llm import BaseLLM
from .markdown import escape_dollars
from .verify import NumberCheck, check_numbers, texts_of

METRICS = {
    "daily_active_users": ("nunique", "user_id"),
    "daily_revenue": ("sum", "amount_usd"),
    "daily_payers": ("nunique", "user_id"),
    "daily_sessions": ("count", None),
}


def _period_mask(dates: pd.Series, period: tuple[str, str]) -> pd.Series:
    start = pd.Timestamp(period[0])
    end = pd.Timestamp(period[1]) + pd.Timedelta(days=1)
    return (dates >= start) & (dates < end)


def _daily_value(events: pd.DataFrame, date_col: str, how: str, column: str | None) -> pd.Series:
    """Metric per day, then the mean over days. Grouped by segment if a 'segment' column exists."""
    day = events[date_col].dt.normalize()
    keys = [day] if "segment" not in events else [events["segment"], day]
    grouped = events.groupby(keys)
    if how == "sum":
        per_day = grouped[column].sum()
    elif how == "nunique":
        per_day = grouped[column].nunique()
    else:
        per_day = grouped.size()
    return per_day


def decompose_change(events: pd.DataFrame, date_col: str, metric: str, period_a: tuple[str, str],
                     period_b: tuple[str, str], dims: list[str], top: int = 5) -> dict:
    how, column = METRICS[metric]
    days_a = pd.date_range(period_a[0], period_a[1]).size
    days_b = pd.date_range(period_b[0], period_b[1]).size
    part_a = events[_period_mask(events[date_col], period_a)]
    part_b = events[_period_mask(events[date_col], period_b)]
    if part_a.empty or part_b.empty:
        raise ValueError("One of the periods has no data: check the dates")
    total_a = _daily_value(part_a, date_col, how, column).sum() / days_a
    total_b = _daily_value(part_b, date_col, how, column).sum() / days_b
    delta = total_b - total_a
    result = {"metric": metric, "period_a": list(period_a), "period_b": list(period_b),
              "value_a": round(total_a, 2), "value_b": round(total_b, 2), "change": round(delta, 2),
              "change_pct": round(100 * delta / total_a, 2) if total_a else None, "dimensions": {}}
    for dim in dims:
        a = _daily_value(part_a.assign(segment=part_a[dim]), date_col, how, column).groupby(level=0).sum() / days_a
        b = _daily_value(part_b.assign(segment=part_b[dim]), date_col, how, column).groupby(level=0).sum() / days_b
        table = pd.DataFrame({"value_a": a, "value_b": b}).fillna(0)
        table["change"] = table["value_b"] - table["value_a"]
        table["change_pct"] = (100 * table["change"] / table["value_a"].where(table["value_a"] > 0)).round(1)
        table["contribution_pct"] = (100 * table["change"] / delta).round(1) if delta else 0.0
        table["share_a_pct"] = (100 * table["value_a"] / total_a).round(1)
        table = table.reindex(table["change"].abs().sort_values(ascending=False).index)
        shown = table.head(top)
        rest = table.iloc[top:]
        rows = shown.round(2).reset_index().rename(columns={"index": "segment", dim: "segment"}).to_dict("records")
        if len(rest):
            rows.append({"segment": f"other ({len(rest)} segments)", "value_a": round(rest["value_a"].sum(), 2),
                         "value_b": round(rest["value_b"].sum(), 2), "change": round(rest["change"].sum(), 2),
                         "change_pct": None, "contribution_pct": round(100 * rest["change"].sum() / delta, 1) if delta else 0.0,
                         "share_a_pct": round(100 * rest["value_a"].sum() / total_a, 1)})
        same_direction = table.loc[table["change"] * delta > 0, "value_a"].sum() / table["value_a"].sum()
        result["dimensions"][dim] = {"segments": rows,
                                     "share_of_base_moving_same_way_pct": round(100 * same_direction, 1)}
    return result


class Driver(BaseModel):
    dimension: str
    segment: str
    comment: str = Field(description="How this segment changed and how much of the total change it explains")


class ChangeExplanation(BaseModel):
    headline: str = Field(description="One sentence: what changed and by how much")
    drivers: list[Driver]
    pattern: Literal["broad", "concentrated", "mixed"]
    likely_cause: str = Field(description="One hypothesis about the cause, marked as a hypothesis")
    next_checks: list[str]


@dataclass
class ChangeReport:
    decomposition: dict
    explanation: ChangeExplanation
    number_check: NumberCheck

    def segments_frame(self, dim: str) -> pd.DataFrame:
        return pd.DataFrame(self.decomposition["dimensions"][dim]["segments"])

    def to_markdown(self) -> str:
        e = self.explanation
        lines = [f"**{e.headline}**", "", f"Pattern: {e.pattern}", "", "**Drivers**"]
        lines += [f"- {d.dimension} = {d.segment}: {d.comment}" for d in e.drivers]
        lines += ["", f"**Likely cause (hypothesis):** {e.likely_cause}", "", "**Next checks**"]
        lines += [f"- {c}" for c in e.next_checks]
        lines += ["", f"*Number check: {self.number_check.summary()}*"]
        return escape_dollars("\n".join(lines))


def explain_change(events: pd.DataFrame, date_col: str, metric: str, period_a: tuple[str, str],
                   period_b: tuple[str, str], dims: list[str], llm: BaseLLM, context: str = "") -> ChangeReport:
    """Decompose the change of a daily metric by segments and ask the LLM to explain it.

    `context` is optional background the analyst already knows (for example earlier facts);
    it is passed to the model and its numbers also count as verified.
    """
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric}. Use one of: {', '.join(METRICS)}")
    missing = [d for d in dims if d not in events.columns]
    if missing:
        raise ValueError(f"Columns not found in the events table: {missing}")
    decomposition = decompose_change(events, date_col, metric, period_a, period_b, dims)
    user = prompts.CHANGE_USER.format(metric=metric, period_a=" to ".join(period_a), period_b=" to ".join(period_b),
                                      facts=json.dumps(decomposition, ensure_ascii=False, default=str),
                                      context=context or "-")
    explanation = llm.generate(prompts.CHANGE_SYSTEM, user, ChangeExplanation, "explain_change")
    check = check_numbers(texts_of(explanation), [decomposition, context])
    return ChangeReport(decomposition, explanation, check)
