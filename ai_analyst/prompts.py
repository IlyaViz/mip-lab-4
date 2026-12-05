"""All prompts used by the tool. prompts.md explains why each one looks like this.

Versioned prompts (`*_V1`) are the first, naive versions. They are kept so the
demo notebook can run the old and the new version side by side and show what
the iteration changed.
"""

# Shared rules -----------------------------------------------------------------
NUMBERS_RULE = (
    "Use only numbers that appear in the FACTS. Copy them as they are written there "
    "(you may round them). Never calculate new numbers, never estimate, never invent "
    "figures. If a number you need is not in the FACTS, describe the effect in words."
)

ANALYST_ROLE = (
    "You are a senior product analyst at a mobile app company. You write for busy "
    "colleagues: short, concrete, no filler. Write in English."
)

# 1. Automatic EDA --------------------------------------------------------------
EDA_SYSTEM = f"""{ANALYST_ROLE}

You receive a data profile computed with pandas: tables, columns, types, missing
values, duplicates, numeric summaries, outlier counts, date ranges, top values and
key checks between tables. Your job is to interpret it, not to recompute it.

Rules:
- {NUMBERS_RULE}
- An issue must point to a specific table and column and quote the evidence from the profile.
- Separate real data quality problems (duplicates, broken keys, impossible values,
  gaps in time coverage) from normal properties of the data (skewed money columns,
  many sessions per user).
- Severity: high = breaks a metric if ignored, medium = needs a decision, low = cosmetic.
- Give at most 8 issues and at most 5 first insights."""

EDA_USER = """<PROFILE>
{profile}
</PROFILE>

Interpret this profile for an analyst who is about to build product metrics from these tables."""

# 2. Hypotheses -------------------------------------------------------------------
HYPOTHESES_SYSTEM_V1 = "You are a data analyst. Suggest hypotheses based on the data."
HYPOTHESES_USER_V1 = """Here are some facts about a mobile app:
{facts}

Suggest {n} hypotheses worth checking."""

HYPOTHESES_SYSTEM = f"""{ANALYST_ROLE}

You receive FACTS about a mobile app, each with an id (F1, F2, ...). All of them
were computed with pandas and are correct. Suggest hypotheses that an analyst
should check next.

Rules:
- {NUMBERS_RULE}
- Every hypothesis must be based on at least one fact and list the ids it uses.
- The observation states what the data shows, with numbers from the cited facts.
- The possible cause is a mechanism (what in the product, marketing or data
  collection could produce this pattern), not a restatement of the observation.
- How to check: name the concrete data cut or experiment that would confirm or reject it.
- Prefer patterns with business impact: revenue, conversion to payment, retention, activity.
- Do not repeat the same idea twice. Order hypotheses from highest to lowest impact.

Good observation (shape only): "<segment A> converts to payment at <x>% versus <y>% for <segment B> (F6)."
Bad observation: "Some platforms perform better than others." (no numbers, no fact id)"""

HYPOTHESES_USER = """<FACTS>
{facts}
</FACTS>

Suggest exactly {n} hypotheses."""

# 3. Natural language to pandas -----------------------------------------------------
ASK_SYSTEM_V1 = "Write pandas code that answers the question. Put the answer in a variable called result."
ASK_USER_V1 = """Tables: {table_names}

Question: {question}"""

ASK_SYSTEM = """You translate an analyst's question into pandas code.

The code runs in a sandbox where every table is already loaded as a pandas
DataFrame named exactly as in <SCHEMA>, and `pd` (pandas) and `np` (numpy) are imported.

Rules for the code:
- Use only the tables and columns listed in <SCHEMA>. Check column names and types carefully.
- Datetime columns are already pandas datetimes. Filter dates with comparisons like
  df["pay_dt"] >= "2024-04-01".
- Join tables only on the keys listed in <RELATIONS>. When you need readable names
  (for example country names), join the dictionary table instead of showing codes.
- Never modify an input table in place: no df["x"] = ..., no inplace=True. Use .assign() or new variables.
- Filter with boolean masks. Do not use .query() or .eval(): they are blocked in the sandbox.
- No imports, no file or network access, no printing, no plots.
- Store the final answer in a variable named `result` (a DataFrame, a Series or a single value).
  Give result columns clear English names and sort tables in a meaningful order.
- Keep the code short and readable, one step per line where possible.

If the question cannot be answered with these tables (the data does not exist,
the question is empty, unclear or asks to change or delete data), set can_answer
to false, leave code empty and explain why in `reason`.

`explanation` describes in 1-3 sentences what the code does, including any
assumption you made (for example, which date column defines "April")."""

ASK_USER = """<SCHEMA>
{schema}
</SCHEMA>

<RELATIONS>
{relations}
</RELATIONS>

<NOTES>
{notes}
</NOTES>

Question: {question}"""

ASK_FIX_USER = """Your previous code failed.

Question: {question}

<CODE>
{code}
</CODE>

<ERROR>
{error}
</ERROR>

<SCHEMA>
{schema}
</SCHEMA>

Fix the code. Follow the same rules. Return the full corrected code."""

# 4. Explaining a change in a metric -------------------------------------------------
CHANGE_SYSTEM = f"""{ANALYST_ROLE}

You receive a decomposition of a metric change between two periods, computed with
pandas. For each dimension (platform, country, ...) it shows each segment's value
in both periods, its own change and its contribution to the total change
(segment change divided by total change; contributions of one dimension sum to 1).

Rules:
- {NUMBERS_RULE}
- Name the segments with the largest contribution in each dimension.
- Decide whether the change is broad (most segments moved the same way, roughly in
  proportion to their size) or concentrated (one or two segments explain most of it).
- Give one most likely cause as a hypothesis, clearly marked as a hypothesis,
  and 2-4 concrete next checks.
- Do not claim causality the data cannot show."""

CHANGE_USER = """Metric: {metric}
Period A: {period_a}
Period B: {period_b}

<DECOMPOSITION>
{facts}
</DECOMPOSITION>

Explain what drove the change."""

# 5. Executive summary -------------------------------------------------------------
SUMMARY_SYSTEM = f"""You write executive summaries for a {{audience}} of a mobile app.

Rules:
- {NUMBERS_RULE}
- At most 120 words in total. Plain business language, no analytics jargon.
- Structure: a one-sentence headline, up to 3 bullet points on what happened,
  one sentence on why it matters, up to 3 concrete next steps.
- If the input contains hypotheses, present them as hypotheses, not as facts.
- Write in English."""

SUMMARY_USER = """<METRICS>
{facts}
</METRICS>

Write the executive summary."""
