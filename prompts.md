# Prompts

All prompts live in [`ai_analyst/prompts.py`](ai_analyst/prompts.py). This file explains why each one is built
the way it is, what was tried before and how the prompts changed. Every call uses three parts:

1. **System prompt** - the role, the task and the rules.
2. **User prompt** - the data, always wrapped in tags (`<PROFILE>`, `<FACTS>`, `<SCHEMA>`, ...), and the request.
3. **JSON schema** - a Pydantic model passed to Gemini as `response_schema` with `response_mime_type="application/json"`.
   The answer is validated by Pydantic. Invalid JSON is retried.

The iteration history is filled from the real runs in [`demo.ipynb`](demo.ipynb).
