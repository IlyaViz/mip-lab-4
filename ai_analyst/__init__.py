"""AI analyst: pandas computes the numbers, Gemini explains them.

Main entry points:
    load_tables, build_user_table, enrich_events   - data preparation
    auto_eda                                       - 1. automatic EDA
    build_app_facts, suggest_hypotheses            - 2. hypotheses
    ask                                            - 3. natural language to pandas
    explain_change                                 - 4. explaining a metric change
    executive_summary                              - 5. executive summary
    check_numbers                                  - 6. hallucination guard used by all of them
"""
from .anomaly import decompose_change, explain_change
from .data import build_user_table, enrich_events, load_tables
from .eda import auto_eda, build_profile
from .facts import build_app_facts, daily_metrics, facts_frame, kpis
from .hypotheses import suggest_hypotheses, suggest_hypotheses_v1
from .llm import GeminiLLM, LLMError, ScriptedLLM
from .nl2pandas import ask, ask_v1, run_code
from .summary import executive_summary
from .verify import check_numbers

__all__ = ["load_tables", "build_user_table", "enrich_events", "auto_eda", "build_profile", "build_app_facts",
           "daily_metrics", "facts_frame", "kpis", "suggest_hypotheses", "suggest_hypotheses_v1", "ask", "ask_v1",
           "run_code", "explain_change", "decompose_change", "executive_summary", "check_numbers",
           "GeminiLLM", "ScriptedLLM", "LLMError"]
