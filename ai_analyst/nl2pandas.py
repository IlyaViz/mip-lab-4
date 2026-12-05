"""Function 3: natural language to pandas.

The LLM writes pandas code, the code is shown to the analyst, checked for
unsafe operations and run on the real tables. If it fails, the error goes back
to the model once so it can fix its own code.
"""
from __future__ import annotations

import ast
import builtins
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import prompts
from .llm import BaseLLM
from .markdown import escape_dollars

FORBIDDEN_NAMES = {"eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "__import__", "breakpoint", "exit", "quit", "os", "sys",
                   "subprocess", "shutil", "pathlib", "importlib", "builtins"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_json", "to_pickle", "to_parquet", "to_sql", "to_hdf",
                   "to_feather", "to_clipboard", "to_html", "to_latex", "to_markdown", "read_csv",
                   "read_excel", "read_json", "read_pickle", "read_parquet", "read_sql", "read_html",
                   "plot", "hist", "eval", "query"}
SAFE_BUILTINS = {name: getattr(builtins, name)
                 for name in ("len", "min", "max", "sum", "round", "sorted", "range", "abs", "list", "dict",
                              "set", "tuple", "str", "int", "float", "bool", "zip", "enumerate", "any", "all",
                              "isinstance", "reversed", "map", "filter")}


class CodeAnswer(BaseModel):
    can_answer: bool
    reason: str = Field(description="Why the question cannot be answered; empty when can_answer is true")
    code: str = Field(description="pandas code that stores the answer in `result`; empty when can_answer is false")
    explanation: str = Field(description="1-3 sentences: what the code does and which assumptions it makes")


class CodeOnly(BaseModel):
    """Schema for the first prompt version."""
    code: str


@dataclass
class AskResult:
    question: str
    can_answer: bool
    code: str = ""
    explanation: str = ""
    reason: str = ""
    result: Any = None
    error: str = ""
    attempts: int = 0
    warnings: list[str] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)  # earlier attempts: code and error

    @property
    def ok(self) -> bool:
        return self.can_answer and not self.error

    def to_markdown(self, max_rows: int = 15) -> str:
        lines = [f"**Question:** {self.question}"]
        if not self.can_answer:
            lines.append(f"**Cannot answer:** {self.reason}")
            return escape_dollars("\n".join(lines))
        for i, fail in enumerate(self.failed, start=1):
            lines += [f"*Attempt {i} failed with `{fail['error'].splitlines()[-1]}`, the error was sent back to the model.*"]
        lines += [f"**Explanation:** {self.explanation}", "", "```python", self.code, "```"]
        if self.error:
            lines.append(f"**Error after {self.attempts} attempt(s):** `{self.error}`")
        else:
            lines.append(f"**Result** (attempts: {self.attempts}):")
            lines.append(_as_frame(self.result).head(max_rows).to_markdown())
        lines += [f"*Warning: {w}*" for w in self.warnings]
        return escape_dollars("\n".join(lines))


def _as_frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        return value.to_frame()
    return pd.DataFrame({"result": [value]})


# ----------------------------------------------------------------------------- schema for the prompt
def describe_tables(tables: dict[str, pd.DataFrame], examples: int = 3) -> str:
    lines = []
    for name, df in tables.items():
        lines.append(f"{name} ({len(df):,} rows)")
        for column in df.columns:
            values = df[column].dropna()
            sample = ", ".join(str(v) for v in values.drop_duplicates().head(examples))
            lines.append(f"  - {column}: {df[column].dtype}; examples: {sample}")
    return "\n".join(lines)


def describe_relations(tables: dict[str, pd.DataFrame]) -> str:
    from .eda import check_keys
    links = check_keys(tables)
    if not links:
        return "No shared key columns."
    return "\n".join(f"{l['child_table']}.{l['key']} -> {l['parent_table']}.{l['key']}" for l in links)


# ----------------------------------------------------------------------------- safety
class UnsafeCode(ValueError):
    pass


def check_code(code: str) -> None:
    """Reject imports, file and system access, private attributes and string-evaluated filters."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCode("imports are not allowed")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise UnsafeCode(f"name '{node.id}' is not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS):
            raise UnsafeCode(f"attribute '{node.attr}' is not allowed")
    if not any(isinstance(n, ast.Name) and n.id == "result" and isinstance(n.ctx, ast.Store) for n in ast.walk(tree)):
        raise UnsafeCode("the code does not assign `result`")


def run_code(code: str, tables: dict[str, pd.DataFrame]) -> Any:
    """Run checked code on copies of the tables it uses, so the originals cannot be changed."""
    check_code(code)
    used = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)} & set(tables)
    scope = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np, **{name: tables[name].copy() for name in used}}
    exec(compile(code, "<llm-code>", "exec"), scope)  # noqa: S102 - checked by check_code above
    return scope["result"]


def tidy_code(code: str) -> str:
    """Put every statement on its own line (the model sometimes joins them with ';')."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if all(";" not in line for line in code.splitlines()):
        return code
    return "\n".join(ast.unparse(statement) for statement in tree.body)


def _short_error(exc: BaseException) -> str:
    text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return text[-600:]


# ----------------------------------------------------------------------------- main function
def ask(question: str, tables: dict[str, pd.DataFrame], llm: BaseLLM, notes: str = "",
        max_attempts: int = 2) -> AskResult:
    """Answer a question in natural language with visible, checked pandas code."""
    question = (question or "").strip()
    if not question:
        return AskResult(question, False, reason="The question is empty.")
    schema = describe_tables(tables)
    relations = describe_relations(tables)
    user = prompts.ASK_USER.format(schema=schema, relations=relations, notes=notes or "-", question=question)
    answer = llm.generate(prompts.ASK_SYSTEM, user, CodeAnswer, "ask")
    out = AskResult(question, answer.can_answer, tidy_code(answer.code.strip()), answer.explanation, answer.reason)
    if not answer.can_answer or not out.code:
        out.can_answer = False
        out.reason = out.reason or "The model returned no code."
        return out
    for attempt in range(1, max_attempts + 1):
        out.attempts = attempt
        try:
            out.result = run_code(out.code, tables)
            out.error = ""
            break
        except Exception as exc:  # the model's code failed: show it the error once
            out.error = _short_error(exc)
            if attempt == max_attempts:
                break
            out.failed.append({"code": out.code, "error": out.error})
            fix_user = prompts.ASK_FIX_USER.format(question=question, code=out.code, error=out.error, schema=schema,
                                                   relations=relations, notes=notes or "-")
            fixed = llm.generate(prompts.ASK_SYSTEM, fix_user, CodeAnswer, "ask_fix")
            if not fixed.can_answer or not fixed.code.strip():
                break
            out.code, out.explanation = tidy_code(fixed.code.strip()), fixed.explanation
    if out.error == "" and out.result is not None:
        frame = _as_frame(out.result)
        if frame.empty:
            out.warnings.append("the result is empty; check the filters and dates in the code")
    return out


def ask_v1(question: str, tables: dict[str, pd.DataFrame], llm: BaseLLM) -> AskResult:
    """The first, naive prompt: only table names, no schema. Kept for the comparison in the demo."""
    user = prompts.ASK_USER_V1.format(table_names=", ".join(tables), question=question)
    answer = llm.generate(prompts.ASK_SYSTEM_V1, user, CodeOnly, "ask_v1")
    out = AskResult(question, True, answer.code.strip(), attempts=1)
    try:
        out.result = run_code(out.code, tables)
    except Exception as exc:
        out.error = _short_error(exc)
    return out
