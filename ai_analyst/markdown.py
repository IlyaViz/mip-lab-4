"""Markdown helpers for showing results in Jupyter / Colab."""


def escape_dollars(text: str) -> str:
    """Jupyter renders text between two $ signs as a formula, so money like $8.27 must be escaped.

    Code blocks (between ``` marks) are left as they are.
    """
    parts = text.split("```")
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("\\$", "$").replace("$", "\\$")
    return "```".join(parts)
