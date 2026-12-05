# Prompts

All prompts live in [`ai_analyst/prompts.py`](ai_analyst/prompts.py). This file explains why each one is built
the way it is, what was tried before and how the prompts changed between real runs on the dataset.
The outputs of every run are kept in [`runs/`](runs), the final one is [`demo.ipynb`](demo.ipynb).

## How every call is built

Every call to Gemini has three parts:

1. **System prompt**: the role, the task and the rules.
2. **User prompt**: the data wrapped in tags (`<PROFILE>`, `<FACTS>`, `<SCHEMA>`, `<RELATIONS>`, `<NOTES>`,
   `<DECOMPOSITION>`, `<CONTEXT>`, `<METRICS>`) and the request itself.
3. **JSON schema**: a Pydantic model passed as `response_schema` with `response_mime_type="application/json"`.
   The answer is validated by Pydantic, invalid JSON is retried.

Why this structure:

- **Pandas computes, the model interprets.** LLMs write numbers confidently even when they are wrong, so the model
  never calculates anything. It receives facts that pandas already computed and only explains them.
- **Data in tags, instructions outside.** The model clearly sees what is data and what is the task, and a long
  JSON block does not mix with the rules.
- **JSON instead of free text.** Every field (hypothesis, evidence, severity, code) is a separate value. This makes
  checks possible: fact ids can be compared with the list of facts, table names with the profile, the code can be
  run, the word count can be measured.
- **One shared rule about numbers** (`NUMBERS_RULE`): use only numbers and dates from the input, copy them, never
  calculate or invent. The rule alone is not enough, so after every answer `check_numbers` looks for every number
  and date of the answer in the input and lists the ones it cannot find.
- **English output.** The code and its output are in English, so the answers are too.

## The prompts

### 1. `EDA_SYSTEM` + `EDA_USER` (automatic EDA)

Input: the profile built by pandas (rows, types, missing values, duplicates, numeric summaries, outliers,
date ranges, top values, key checks between tables). Output schema `EDAInterpretation`: overview, issues
(table, column, issue, evidence, severity, action), first insights, questions for the data owner.

The rules ask to separate real quality problems from normal properties of the data (a skewed money column is normal),
to judge severity by the share of affected rows, to look at extreme values and to name only tables and columns that
exist. The code checks the names afterwards.

### 2. `HYPOTHESES_SYSTEM` + `HYPOTHESES_USER` (hypotheses)

Input: facts F1-F12 with ids. Output schema `HypothesisList`: title, observation, fact ids, possible cause,
how to check, impact. Rules: every hypothesis cites facts, the observation has numbers from those facts,
the cause is a mechanism and not a restatement, the check is a concrete data cut or experiment, small segments
(under 1,000 active users) are marked as possible noise. One example shows the shape of a good observation with
placeholders instead of numbers, so the model cannot copy example numbers into the answer.

### 3. `ASK_SYSTEM` + `ASK_USER` + `ASK_FIX_USER` (natural language to pandas)

Input: the schema (columns, types, three example values per column), relations between tables found by the key
check, notes from the analyst (units, periods) and the question. Output schema `CodeAnswer`: can_answer, reason,
code, explanation. Rules: use only listed columns, join only on listed keys, show names instead of codes, do not
modify inputs, no `query`/`eval`, no imports or files, store the answer in `result`, one statement per line,
respect time filters. Empty, impossible or destructive questions get `can_answer = false` and a reason.
If the code fails, `ASK_FIX_USER` sends the code, the error and the same schema, relations and notes back once.

### 4. `CHANGE_SYSTEM` + `CHANGE_USER` (explaining a change)

Input: the decomposition of a daily metric between two periods by dimensions (value in each period, change,
contribution in percent, share in period A) and optional context the analyst already knows.
Output schema `ChangeExplanation`: headline, drivers, pattern (broad / concentrated / mixed), likely cause,
next checks. Rules: quote contributions in percent, decide if the change is broad or concentrated, treat a segment
that appears only in period B as a sign of a product or tracking change, give the cause as a mechanism.

### 5. `SUMMARY_SYSTEM` + `SUMMARY_USER` (executive summary)

Input: headline KPIs, the activity drop with its likely cause, top hypotheses. Output schema `ExecSummary`:
headline, what happened, why it matters, next steps. Rules: at most 100 words, plain language, hypotheses stay
hypotheses ("may", "possibly"), "why it matters" is a business consequence. If the answer is longer than 120 words,
the code asks once more with the exact word count.

## Iteration history

### v1: one-line prompts (kept in the code as `*_V1`)

The first versions were the simplest possible:
`"You are a data analyst. Suggest hypotheses based on the data."` with facts as plain text, and
`"Write pandas code that answers the question."` with only the table names. The demo runs them on the same input
as the current prompts in every run:

| Run | Hypotheses v1: numbers written / found in facts / fact ids | Hypotheses current: numbers / found / fact ids | `ask_v1` "Top 5 countries by revenue" |
|-----|------|------|------|
| 1 | 9 / 9 / 0 | 20 / 20 / 7 of 7 | `KeyError: 'country_id'` |
| 2 | 1 / 1 / 0 | 35 / 35 / 7 of 7 | `NameError: name 'users' is not defined` |
| 3 | 13 / 13 / 0 | 34 / 34 / 7 of 7 | `KeyError: 'country_id'` |
| 4 | 2 / 2 / 0 | 32 / 32 / 7 of 7 | `KeyError: 'id'` |
| 5 | 10 / 10 / 0 | 38 / 36 / 7 of 7 | `NameError: name 'users' is not defined` |
| 6 (final) | 9 / 9 / 0 | 28 / 28 / 7 of 7 | `NameError: name 'users' is not defined` |

What this showed: when the facts are given, even the one-line prompt rarely invents numbers. The problem of v1
is different: the amount of evidence jumps from run to run (1 to 13 numbers for the same input), nothing points to
the source, and there is no cause or way to check. Without the schema, the code version guesses column names and
fails every time.

### v2: structured prompts (the first version used in the demo)

Added the role, the data in tags, the shared numbers rule, the JSON schemas, the rules listed above for each
function, and `check_numbers` in the code. Run 1 used these prompts.

### v3: after run 1 ([`runs/run1_prompts_v2.ipynb`](runs/run1_prompts_v2.ipynb))

| What happened in run 1 | What was changed |
|------------------------|------------------|
| EDA wrote that activities end on **2024-01-18** (the profile says 2024-04-18). The number check did not see it, because dates were skipped. | `check_numbers` now checks dates too; the numbers rule asks to copy dates exactly. |
| EDA marked 3 orphan rows out of 1,507,685 sessions as **high** severity. | Severity is judged by the share of affected rows: under 0.1% is low unless it breaks a key. |
| Hypothesis "android converts at 13.07% vs mobile 3.8%" ignored segment sizes (android has 1,171 active users, mobile 93.58% of all). | The prompt asks to look at segment sizes and to mark segments under 1,000 active users as possible noise. In run 2 the same hypothesis mentioned "only 1,171 active users". |
| `ask`: statements joined with `;` in one line; "registered each week in the data period" returned weeks from 2013. | One statement per line; respect every time filter, "data period" comes from the notes; reset the index. |
| `explain_change`: "decreased by 9501.57" was flagged as an invented number, because the fact is -9501.57. | `check_numbers` compares absolute values (the sign is usually said in words). |
| The likely cause was a restatement: "a widespread drop led by mobile users". | The cause must be a mechanism; the analyst can pass known facts as `<CONTEXT>`. |
| Contributions written as "explains 0.96 of the change". | Quote contributions in percent. |
| The summary had 127 words (limit 120). | Limit lowered to 100 words in the prompt. |

### v4: after run 2 ([`runs/run2_prompts_v3.ipynb`](runs/run2_prompts_v3.ipynb))

| What happened in run 2 | What was changed |
|------------------------|------------------|
| EDA named a column that does not exist (`activities.ércoles`). | The code checks every table and column name in the issues and lists unknown ones; the prompt asks for existing names or "-". |
| EDA read `repeated_values` of `feature_type_id` as "heavily skewed" payments. | Id columns now show `is_unique` and value counts for small dictionaries; the prompt explains that non-unique ids are normal in event tables. |
| `ask` still joined statements with `;` and still returned weeks from 2013. | The code splits joined statements itself (`tidy_code`); the period is written in the notes as `reg_dt >= 2024-04-05`. |
| `explain_change`: contributions sometimes still fractions, "decreased by -9,085.0". | The decomposition itself gives `contribution_pct`; the prompt asks to describe a decrease in words. |
| The summary said "Why it matters: understanding growth helps evaluate performance". | "Why it matters" must be a business consequence. |
| Two answers were `503 UNAVAILABLE` (model overloaded). | Nothing: the client retried them automatically, the call log shows it. |

### v5: after run 3 ([`runs/run3_prompts_v4.ipynb`](runs/run3_prompts_v4.ipynb))

| What happened in run 3 | What was changed |
|------------------------|------------------|
| The summary had 131 words and stated a hypothesis as a fact ("revenue fluctuates because a campaign ended"). | Inputs named "hypotheses" or "likely_cause" must be written with "may"/"possibly"; bullets under 25 words; if the answer is over 120 words, the code asks again with the exact word count. |
| Money like `$2.057 ... $0.453` was rendered by Colab as a formula. | Markdown output escapes `$` (code, not prompt). |

Run 4 ([`runs/run4_prompts_v5.ipynb`](runs/run4_prompts_v5.ipynb)) passed: every number and date verified in all
functions, summary 105 words, and the self-fix loop worked live (`NameError: name 'false' is not defined`, fixed on
the second attempt).

Run 5 ([`runs/run5_prompts_v5.ipynb`](runs/run5_prompts_v5.ipynb)) found one more problem: after a failed first
attempt, the fixed code for "registered each week in the data period" dropped the period filter. The fix prompt
contained the schema but not the notes, so the model lost the definition of the period. `ASK_FIX_USER` now gets the
relations and the notes too. The same run also shows the number guard at work: a hypothesis suggested checking
"cohorts acquired between 2024-04-25 and 2024-05-01", dates that are not in the facts, and the check listed both.

### Final run ([`demo.ipynb`](demo.ipynb))

Run 6 is the final demo. Every number and date written by the model was found in the input
(EDA 14/14, hypotheses 28/28, change explanations 24/24 and 22/22, summary 10/10), all table and column names
existed, all five answerable questions were answered correctly on the first attempt (including the weekly
registrations limited to the data period), the three impossible ones were refused with a reason, and the summary
had 102 words. The model was overloaded during several runs (`503 UNAVAILABLE`); the retries are visible in the
call log at the end of each notebook.

## What is still not solved

- The model (Gemini 3.5 Flash-Lite, chosen for the free tier) sometimes ignores a rule even when it is written
  clearly. Rules that matter were moved into code where possible: number and date checks, name checks,
  splitting statements, the word limit.
- The same prompt gives different hypotheses in different runs (order, wording, which facts are used).
  The checks make every run traceable, but they do not make it repeatable.
- The number guard checks that a number exists in the input, not that it is used in the right sentence.
