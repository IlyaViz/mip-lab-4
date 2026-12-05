"""Offline tests: no API key needed. The LLM is replaced with ScriptedLLM.

Run with:  python -m pytest tests -q   (or simply: python tests/test_offline.py)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_analyst import ScriptedLLM, ask, auto_eda, check_numbers, decompose_change, executive_summary  # noqa: E402
from ai_analyst.nl2pandas import UnsafeCode, check_code  # noqa: E402
from ai_analyst.verify import extract_numbers  # noqa: E402


def small_tables():
    users = pd.DataFrame({"user_id": [1, 2, 3, 4], "platform": ["ios", "ios", "android", "web"],
                          "reg_dt": pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-02", "2024-04-03"])})
    payments = pd.DataFrame({"user_id": [1, 1, 2, 3, 3, 9],
                             "pay_dt": pd.to_datetime(["2024-04-01", "2024-04-08", "2024-04-02", "2024-04-03",
                                                       "2024-04-09", "2024-04-09"]),
                             "amount_usd": [10.0, 20.0, 5.0, 7.5, -1.0, 3.0]})
    return {"users": users, "payments": payments}


def test_extract_numbers_skips_dates_ids_and_small_counts():
    found = [n.text for n in extract_numbers("On 2024-04-19 at 11:05 F12 showed 5 hypotheses, $93,750 and 4.7x, 33K")]
    assert found == ["$93,750", "4.7x", "33K"]


def test_check_numbers_flags_invented_values():
    facts = {"revenue": 93749.58, "share": 0.2092, "dau_peak": 33071}
    result = check_numbers(["Revenue $93,750, vip 20.9% of it, peak 33K, but also 12,345 users"], facts)
    assert result.checked == 4 and result.verified == 3 and result.unverified == ["12,345"]


def test_check_numbers_checks_dates_and_ignores_sign():
    facts = {"first": "2024-04-05", "last": "2024-04-18", "change": -9501.57}
    result = check_numbers(["Activities cover 2024-04-05 to 2024-01-18, users decreased by 9,501.57"], facts)
    assert result.checked == 3 and result.unverified == ["2024-01-18"]


def test_check_code_blocks_unsafe_operations():
    for code in ["import os\nresult = 1", "result = open('x').read()", "result = payments.to_csv('x.csv')",
                 "result = payments.__class__", "result = payments.query('amount_usd > 0')", "x = 1"]:
        try:
            check_code(code)
        except UnsafeCode:
            continue
        raise AssertionError(f"not blocked: {code}")


def test_ask_runs_code_on_copies_and_fixes_errors():
    tables = small_tables()
    good = "result = payments.groupby('user_id')['amount_usd'].sum().rename('revenue').reset_index()"
    replies = iter([
        {"can_answer": True, "reason": "", "code": "payments['amount_usd'] = 0\nresult = payments['revenu'].sum()",
         "explanation": "first try"},
        {"can_answer": True, "reason": "", "code": good, "explanation": "fixed"},
    ])
    llm = ScriptedLLM(lambda name, user: next(replies))
    out = ask("Revenue by user", tables, llm)
    assert out.ok and out.attempts == 2
    assert tables["payments"]["amount_usd"].sum() == 44.5  # the first code changed only a copy
    assert [c.name for c in llm.calls] == ["ask", "ask_fix"]


def test_ask_handles_empty_and_impossible_questions():
    tables = small_tables()
    llm = ScriptedLLM(lambda name, user: {"can_answer": False, "reason": "No marketing spend in the data.",
                                          "code": "", "explanation": ""})
    assert ask("   ", tables, llm).reason == "The question is empty."
    assert len(llm.calls) == 0  # an empty question does not reach the model
    out = ask("What was the ad spend by channel?", tables, llm)
    assert not out.can_answer and "marketing" in out.reason


def test_ask_warns_about_empty_result():
    llm = ScriptedLLM(lambda name, user: {"can_answer": True, "reason": "", "explanation": "",
                                          "code": "result = payments[payments['pay_dt'] > '2030-01-01']"})
    out = ask("Payments in 2030", small_tables(), llm)
    assert out.ok and out.warnings


def test_auto_eda_profiles_and_checks_keys():
    reply = {"overview": "Two small tables.", "issues": [{"table": "payments", "column": "amount_usd",
             "issue": "Negative amount.", "evidence": "1 negative value", "severity": "high",
             "action": "Remove refunds."}], "first_insights": [], "questions_for_data_owner": []}
    report = auto_eda(small_tables(), ScriptedLLM(lambda n, u: reply))
    payments = report.profile["tables"][1]
    amount = [c for c in payments["column_profiles"] if c["column"] == "amount_usd"][0]
    assert amount["negatives"] == 1
    orphan = [k for k in report.profile["key_checks"] if k["child_table"] == "payments"][0]
    assert orphan["orphan_rows"] == 1  # user 9 is not in users
    try:
        auto_eda(pd.DataFrame(), ScriptedLLM(lambda n, u: reply))
    except ValueError:
        pass
    else:
        raise AssertionError("empty data must be rejected")


def test_decomposition_contributions_add_up():
    tables = small_tables()
    events = tables["payments"].merge(tables["users"][["user_id", "platform"]], on="user_id", how="left").fillna(
        {"platform": "unknown"})
    d = decompose_change(events, "pay_dt", "daily_revenue", ("2024-04-01", "2024-04-03"), ("2024-04-08", "2024-04-09"),
                         ["platform"])
    total = sum(row["change"] for row in d["dimensions"]["platform"]["segments"])
    assert abs(total - d["change"]) < 0.02


def test_summary_counts_words_and_checks_numbers():
    reply = {"headline": "Revenue grew to $44.5.", "what_happened": ["Revenue reached $44.5 from 6 payments."],
             "why_it_matters": "It shows demand.", "next_steps": ["Check refunds of 99 users."]}
    report = executive_summary({"revenue": 44.5, "payments": 6}, ScriptedLLM(lambda n, u: reply))
    assert report.number_check.unverified == ["99"] and report.number_check.checked == 3


def test_summary_is_shortened_when_too_long():
    long = {"headline": "word " * 70, "what_happened": ["word " * 70], "why_it_matters": "x", "next_steps": ["y"]}
    short = {"headline": "Revenue was $44.5.", "what_happened": ["6 payments."], "why_it_matters": "x", "next_steps": ["y"]}
    replies = iter([long, short])
    llm = ScriptedLLM(lambda n, u: next(replies))
    report = executive_summary({"revenue": 44.5}, llm)
    assert [c.name for c in llm.calls] == ["executive_summary", "executive_summary_shorten"] and report.words < 120


def test_markdown_escapes_money_outside_code():
    from ai_analyst.markdown import escape_dollars
    assert escape_dollars("$2 and $3\n```\nx = '$'\n```") == "\\$2 and \\$3\n```\nx = '$'\n```"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
