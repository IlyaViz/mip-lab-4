"""Function 1: automatic EDA. Pandas builds the profile, the LLM interprets it."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import prompts
from .llm import BaseLLM
from .markdown import escape_dollars
from .verify import NumberCheck, check_numbers, texts_of


# ----------------------------------------------------------------------------- profile
def _kind(series: pd.Series, name: str) -> str:
    if name == "id" or name.endswith("_id"):
        return "id"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def _round(value, digits: int = 2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), digits)


def profile_column(series: pd.Series, name: str, rows: int) -> dict:
    kind = _kind(series, name)
    missing = int(series.isna().sum())
    info = {"column": name, "kind": kind, "dtype": str(series.dtype), "missing": missing,
            "missing_pct": _round(100 * missing / rows) if rows else 0.0,
            "unique": int(series.nunique(dropna=True))}
    values = series.dropna()
    if kind == "id":
        info["is_unique"] = bool(info["unique"] == len(values))
        if info["unique"] <= 20:  # a code of a small dictionary: show how often each value occurs
            top = values.value_counts().head(5)
            info["top_values"] = [{"value": str(v), "count": int(c), "pct": _round(100 * c / len(values))}
                                  for v, c in top.items()]
    elif kind == "numeric" and len(values):
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        extreme = int(((values < q1 - 3 * iqr) | (values > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
        info.update(min=_round(values.min()), p25=_round(q1), median=_round(median), mean=_round(values.mean()),
                    p75=_round(q3), max=_round(values.max()), negatives=int((values < 0).sum()),
                    zeros=int((values == 0).sum()), extreme_outliers_3iqr=extreme)
    elif kind == "datetime" and len(values):
        days = values.dt.normalize()
        per_day = days.value_counts()
        info.update(min=str(values.min()), max=str(values.max()), days_covered=int(per_day.size),
                    calendar_days=int((days.max() - days.min()).days + 1),
                    rows_per_day_min=int(per_day.min()), rows_per_day_max=int(per_day.max()))
    elif kind in ("text", "boolean") and len(values):
        top = values.astype(str).value_counts().head(5)
        info["top_values"] = [{"value": value, "count": int(count), "pct": _round(100 * count / len(values))}
                              for value, count in top.items()]
    return info


def profile_table(df: pd.DataFrame, name: str) -> dict:
    rows = len(df)
    return {"table": name, "rows": rows, "columns": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum()) if rows else 0,
            "column_profiles": [profile_column(df[c], c, rows) for c in df.columns]}


def check_keys(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """For columns shared by two tables, check that every value exists in the table where it is unique."""
    results = []
    columns = {}
    for name, df in tables.items():
        for column in df.columns:
            columns.setdefault(column, []).append(name)
    for column, owners in columns.items():
        if len(owners) < 2:
            continue
        sample = tables[owners[0]][column]
        if pd.api.types.is_datetime64_any_dtype(sample) or pd.api.types.is_float_dtype(sample):
            continue  # dates and measurements are not keys
        parents = [t for t in owners if tables[t][column].dropna().is_unique]
        if not parents:
            continue
        parent = min(parents, key=lambda t: len(tables[t]))
        parent_values = set(tables[parent][column].dropna())
        for child in owners:
            if child == parent:
                continue
            values = tables[child][column]
            orphan_mask = values.notna() & ~values.isin(parent_values)
            results.append({"key": column, "parent_table": parent, "child_table": child,
                            "child_rows": int(len(values)), "orphan_rows": int(orphan_mask.sum()),
                            "orphan_distinct_values": int(values[orphan_mask].nunique()),
                            "missing_keys": int(values.isna().sum())})
    return results


def build_profile(data: Union[pd.DataFrame, dict[str, pd.DataFrame]]) -> dict:
    tables = data if isinstance(data, dict) else {"data": data}
    return {"tables": [profile_table(df, name) for name, df in tables.items()],
            "key_checks": check_keys(tables) if len(tables) > 1 else []}


def profile_frame(profile: dict) -> pd.DataFrame:
    """Flat column-level view of the profile for display."""
    rows = []
    for table in profile["tables"]:
        for col in table["column_profiles"]:
            rows.append({"table": table["table"], "rows": table["rows"], "column": col["column"],
                         "kind": col["kind"], "missing_pct": col["missing_pct"], "unique": col["unique"],
                         "min": col.get("min"), "max": col.get("max"),
                         "extreme_outliers": col.get("extreme_outliers_3iqr")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- LLM part
class Issue(BaseModel):
    table: str
    column: str = Field(description="Column name, or '-' for a table-level issue")
    issue: str
    evidence: str = Field(description="Numbers from the profile that show the issue")
    severity: Literal["high", "medium", "low"]
    action: str = Field(description="What the analyst should do about it")


class EDAInterpretation(BaseModel):
    overview: str = Field(description="2-3 sentences: what the data is and whether it is fit for analysis")
    issues: list[Issue]
    first_insights: list[str] = Field(description="Up to 5 first observations about the data itself")
    questions_for_data_owner: list[str] = Field(description="Up to 3 questions to clarify with whoever owns the data")


@dataclass
class EDAReport:
    profile: dict
    table: pd.DataFrame
    interpretation: EDAInterpretation
    number_check: NumberCheck
    unknown_columns: list[str]

    def to_markdown(self) -> str:
        r = self.interpretation
        lines = [f"**Overview.** {r.overview}", "", "**Data quality issues**"]
        for i in r.issues:
            lines.append(f"- [{i.severity}] `{i.table}.{i.column}`: {i.issue} Evidence: {i.evidence} Action: {i.action}")
        lines += ["", "**First insights**"] + [f"- {x}" for x in r.first_insights]
        lines += ["", "**Questions for the data owner**"] + [f"- {x}" for x in r.questions_for_data_owner]
        lines += ["", f"*Number check: {self.number_check.summary()}. Table and column names not found in the data: "
                  f"{', '.join(self.unknown_columns) or 'none'}.*"]
        return escape_dollars("\n".join(lines))


def _unknown_columns(interpretation: EDAInterpretation, profile: dict) -> list[str]:
    columns = {t["table"]: {c["column"] for c in t["column_profiles"]} for t in profile["tables"]}
    unknown = []
    for issue in interpretation.issues:
        if issue.table not in columns:
            unknown.append(issue.table)
        elif issue.column not in columns[issue.table] and issue.column.strip() not in ("-", ""):
            unknown.append(f"{issue.table}.{issue.column}")
    return unknown


def auto_eda(data: Union[pd.DataFrame, dict[str, pd.DataFrame]], llm: BaseLLM) -> EDAReport:
    """Profile one DataFrame or a dict of tables and ask the LLM to interpret the profile."""
    tables = data if isinstance(data, dict) else {"data": data}
    if not tables or all(len(df) == 0 for df in tables.values()):
        raise ValueError("auto_eda got no rows: load the data first")
    profile = build_profile(tables)
    user = prompts.EDA_USER.format(profile=json.dumps(profile, ensure_ascii=False, default=str))
    interpretation = llm.generate(prompts.EDA_SYSTEM, user, EDAInterpretation, "auto_eda")
    check = check_numbers(texts_of(interpretation), profile)
    return EDAReport(profile, profile_frame(profile), interpretation, check, _unknown_columns(interpretation, profile))
