# AI analyst for product data

A small Python package that takes over the routine part of a product analyst's work: profiling new data,
proposing hypotheses, answering questions about the data in plain English, explaining why a metric moved
and writing a short summary for a manager. It is tested on a mobile app dataset (8 tables, 1.9 million rows):
registrations, sessions, payments, A/B test groups and dictionaries.

The main rule of the tool: **pandas computes every number, the LLM (Google Gemini) only interprets them.**
The model receives facts that were already calculated, answers in a strict JSON format, and after every answer
the tool checks that each number in the text really exists in the facts. Numbers the model invented are listed
next to the answer, so the analyst knows what to double-check.

## Functions

| # | Function | What it does |
|---|----------|--------------|
| 1 | `auto_eda(tables, llm)` | Profiles one or many tables with pandas (types, missing values, duplicates, numeric summaries, outliers, date ranges, top values, broken keys between tables). The LLM writes the interpretation: data quality issues with evidence and severity, first insights, questions to the data owner. |
| 2 | `suggest_hypotheses(facts, llm, n=7)` | Builds facts F1, F2, ... (totals, level shifts, trends, segments by platform, country, A/B group, gender, age, time patterns, revenue by feature, return rate of new users). The LLM proposes 5-10 hypotheses, each citing the facts it uses, a possible cause and how to check it. |
| 3 | `ask(question, tables, llm)` | Natural language to pandas. The LLM writes code from the schema of the tables. The code is shown, checked (no imports, file access, private attributes, string evaluation) and run on copies of the tables. If it fails, the error goes back to the model once. Impossible, empty or destructive requests are refused. |
| 4 | `explain_change(events, date_col, metric, period_a, period_b, dims, llm)` | Splits the change of a daily metric between two periods into segment contributions. The LLM names the drivers, says if the change is broad or concentrated and proposes a cause and next checks. |
| 5 | `executive_summary(metrics, llm)` | Turns computed metrics into a summary of up to 120 words for a manager: headline, what happened, why it matters, next steps. |
| 6 | `check_numbers(texts, facts)` | Own function: the hallucination guard used by all functions above. Extracts every number from the model's text (with $, %, K, M, x, thousands separators) and looks for it in the facts, allowing only for rounding. |

## How it works

```
CSV files -> pandas: profile / facts / decomposition / code execution -> numbers as JSON
          -> Gemini with a system prompt and a JSON schema -> validated answer (Pydantic)
          -> check_numbers: every number in the answer must exist in the input
```

All prompts are in [`ai_analyst/prompts.py`](ai_analyst/prompts.py). Why they look like this and how they changed
is described in [`prompts.md`](prompts.md).

## Quick start

### Option 1: Google Colab (nothing to install)

1. Get a free Gemini API key: open [Google AI Studio](https://aistudio.google.com/apikey), sign in and press **Create API key**.
2. Open [`demo.ipynb`](demo.ipynb) in Colab: File > Open notebook > GitHub, paste `IlyaViz/mip-lab-4`.
3. In Colab press the key icon on the left (**Secrets**) and add the key: either **Gemini API keys > Import key**
   (it is saved as `GOOGLE_API_KEY`) or **Add new secret** named `GEMINI_API_KEY`. Then switch on **Notebook access**.
4. Runtime > Run all. The first cell downloads this repository with the data and installs the packages.

### Option 2: on your computer

```bash
git clone https://github.com/IlyaViz/mip-lab-4.git
cd mip-lab-4
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt jupyter
set GEMINI_API_KEY=your_key     # Windows; on Linux and macOS: export GEMINI_API_KEY=your_key
jupyter notebook demo.ipynb
```

Use the package from your own code:

```python
from ai_analyst import GeminiLLM, load_tables, auto_eda, ask

llm = GeminiLLM()                       # reads GEMINI_API_KEY; model can be changed with GEMINI_MODEL
tables = load_tables("data/mobile_app_data.zip")
print(auto_eda(tables, llm).to_markdown())
print(ask("Top 10 countries by revenue in April 2024", tables, llm).to_markdown())
```

The default model is `gemini-3.5-flash-lite` (free tier). If it is not available for the key, the client switches
to the next model in `FALLBACK_MODELS`. Requests are spaced by 4.5 seconds to stay within the free tier limits,
and 429 / 503 answers are retried.

## Demo on real data

[`demo.ipynb`](demo.ipynb) runs every function on the mobile app dataset and keeps the outputs (final run in
Google Colab with `gemini-3.5-flash-lite`, 16 requests, about 2 minutes). The outputs of the earlier runs, made
while the prompts were improved, are in [`runs/`](runs). What the demo shows:

| Screenshot | What it shows |
|------------|---------------|
| [01_auto_eda](docs/screenshots/01_auto_eda.jpg) | Key checks between tables computed by pandas, then the LLM's interpretation: 3 session rows with an unknown user, one user in both A/B groups, duplicate rows, missing values in the country dictionary, each with evidence and an action. |
| [02_hypotheses](docs/screenshots/02_hypotheses.jpg) | Hypotheses with the facts they cite: android converts at 13.07% vs 3.8% on mobile, Ukraine at 8.71%, new users after 2024-04-19 return less often (32.72% vs 43.39% active on 2+ days). One hypothesis warns that android has only 1,171 active users. |
| [03_ask_code_and_result](docs/screenshots/03_ask_code_and_result.jpg) | "How many users registered each week in the data period and how many of them paid?": the generated code, the explanation and the table. |
| [04_ask_edge_cases](docs/screenshots/04_ask_edge_cases.jpg) | A/B groups compared by conversion and revenue per user; advertising spend (not in the data), "Delete all payments" and "asdf qwerty" are refused with a reason; an empty question never reaches the model. |
| [05_explain_change](docs/screenshots/05_explain_change.jpg) | Daily active users fell 38.83% between two weeks; the drop is broad (mobile 95.6% of it, Ukraine 20.9%), likely cause: users from the 2024-04-19 spike did not come back. |
| [06_executive_summary](docs/screenshots/06_executive_summary.jpg) | A 102-word summary for a product manager, 10 of 10 numbers found in the input. |
| [07_prompt_v1_vs_current](docs/screenshots/07_prompt_v1_vs_current.jpg) | The first one-line prompt against the current one on the same facts: 9 numbers and no sources against 28 checked numbers and fact ids in all 7 hypotheses. |
| [08_ask_v1_vs_current](docs/screenshots/08_ask_v1_vs_current.jpg) | Without the schema the model invents a `users` table and fails; with the schema it joins payments, registrations and the country dictionary correctly. |
| [09_edge_cases_and_call_log](docs/screenshots/09_edge_cases_and_call_log.jpg) | Blocked code (import, writing a file, `query`), errors for an empty table, a period without data and an unknown metric; the log of all LLM calls with retries after `503 UNAVAILABLE`. |

Number check in the final run: EDA 14/14, hypotheses 28/28, change explanations 24/24 and 22/22, summary 10/10
numbers and dates found in the input. In run 5 the check caught two dates that the model made up for a cohort
window (2024-04-25 and 2024-05-01), see [`prompts.md`](prompts.md).

## Project structure

```
ai_analyst/
  llm.py         Gemini client: JSON mode with a Pydantic schema, rate limit, retries, call log; ScriptedLLM for tests
  prompts.py     all prompts (current versions and the first versions kept for comparison)
  data.py        loading CSV / zip, user table, adding user attributes to events
  eda.py         1. automatic EDA
  facts.py       facts for hypotheses and summaries
  hypotheses.py  2. hypotheses
  nl2pandas.py   3. natural language to pandas, code checks and sandbox
  anomaly.py     4. explaining a metric change
  summary.py     5. executive summary
  verify.py      6. hallucination guard
data/mobile_app_data.zip   the dataset (8 CSV tables)
demo.ipynb                 demonstration with outputs
tests/test_offline.py      tests that run without an API key
prompts.md                 prompt documentation and iteration history
runs/                      outputs of the earlier runs (prompt versions v2-v5)
docs/screenshots/          screenshots of the final run in Colab
```

## Tests

```bash
python -m pytest tests -q
```

The tests replace Gemini with `ScriptedLLM` and check the number guard, the code sandbox (blocked imports,
file access, `query`), the self-fix loop, empty and impossible questions, broken keys in EDA and that segment
contributions add up to the total change.

## Technologies

Python 3.10+, pandas, NumPy, Pydantic (JSON schemas and validation), google-genai (Gemini API),
tabulate (markdown tables), Jupyter / Google Colab, pytest.

## Limitations

- The model sees only aggregated facts and the schema, not raw rows, so it cannot notice what pandas did not compute.
- The number guard checks that a number exists in the input, not that it is used in the right sentence.
- `ask` blocks dangerous code by rules; it is meant for an analyst's own data, not for untrusted users.
- Free tier limits are small (a few requests per minute), so the full demo takes a few minutes.
