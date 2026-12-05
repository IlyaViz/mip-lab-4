"""Hallucination guard: every number the model writes must exist in the facts.

The model never calculates anything in this tool. Pandas computes the facts,
the model only describes them. `check_numbers` pulls every number out of the
model's text and looks for it among the numbers of the facts it was given,
allowing only for rounding. Numbers that cannot be found are reported, so an
analyst knows exactly which statements to double-check.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# 1,507,685 | $93,750.42 | 30.1 | 12% | 33K | 2.5M | 4.7x
_NUMBER = re.compile(
    r"(?<![A-Za-z_\d.])"            # not glued to a word or an id such as F12
    r"([-+]?)\$?"
    r"(\d{1,3}(?:,\d{3})+|\d+)"      # integer part, with or without thousands commas
    r"(?:\.(\d+))?"                  # decimals
    r"\s?(%|[kKmM](?![a-zA-Z])|x(?![a-zA-Z]))?"
)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?")
_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")
_SCALE = {"k": 1e3, "m": 1e6}


@dataclass
class Number:
    text: str
    value: float
    tolerance: float


@dataclass
class NumberCheck:
    checked: int = 0
    verified: int = 0
    unverified: list[str] = field(default_factory=list)

    @property
    def share_verified(self) -> float:
        return 1.0 if self.checked == 0 else self.verified / self.checked

    def summary(self) -> str:
        line = f"{self.verified}/{self.checked} numbers and dates found in the facts"
        if self.unverified:
            line += f"; not found: {', '.join(self.unverified[:10])}"
        return line


def extract_numbers(text: str, skip_small_integers: bool = True) -> list[Number]:
    """Numbers written in `text`, with the rounding each of them implies.

    Small integers (0-31) and years are skipped: they are usually day numbers,
    hours or counts like "5 hypotheses", not measured values.
    """
    text = _TIME.sub(" ", _DATE.sub(" ", text))
    text = re.sub(r"(?<![A-Za-z])[xX](?=\d)", "x ", text)  # "x17.9" (a ratio) -> "x 17.9"
    found = []
    for match in _NUMBER.finditer(text):
        sign, whole, decimals, suffix = match.groups()
        value = float(whole.replace(",", "") + ("." + decimals if decimals else ""))
        if sign == "-":
            value = -value
        digits = len(decimals) if decimals else 0
        scale = _SCALE.get((suffix or "").lower(), 1.0)
        if skip_small_integers and not decimals and not suffix:
            if 0 <= abs(value) <= 31 or 1990 <= value <= 2100:
                continue
        found.append(Number(match.group(0).strip(), value * scale, 0.5 * 10 ** -digits * scale + 1e-9))
    return found


def _walk_numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not (isinstance(obj, float) and math.isnan(obj)):
            yield float(obj)
    elif isinstance(obj, str):
        for number in extract_numbers(obj, skip_small_integers=False):
            yield number.value
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_numbers(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk_numbers(value)


def known_numbers(facts: Any) -> list[float]:
    return sorted(set(_walk_numbers(facts)))


def _matches(number: Number, known: list[float]) -> bool:
    # the sign is often said in words ("decreased by 9,501"), so compare absolute values
    for value in known:
        for candidate in (value, value * 100, value / 100):
            if abs(abs(number.value) - abs(candidate)) <= number.tolerance + 1e-6 * abs(candidate):
                return True
    return False


def extract_dates(text: str) -> list[str]:
    return [m.group(0)[:10] for m in _DATE.finditer(text or "")]


def known_dates(facts: Any) -> set[str]:
    dates: set[str] = set()

    def walk(obj):
        if hasattr(obj, "isoformat") and not isinstance(obj, str):
            dates.add(obj.isoformat()[:10])
        elif isinstance(obj, str):
            dates.update(extract_dates(obj))
        elif isinstance(obj, dict):
            for key, value in obj.items():
                walk(key)
                walk(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                walk(value)
    walk(facts)
    return dates


def check_numbers(texts: Iterable[str], facts: Any) -> NumberCheck:
    """Check numbers and dates (YYYY-MM-DD) written by the model against the facts it was given."""
    known = known_numbers(facts)
    dates = known_dates(facts)
    result = NumberCheck()
    for text in texts:
        for date in extract_dates(text or ""):
            result.checked += 1
            if date in dates:
                result.verified += 1
            else:
                result.unverified.append(date)
        for number in extract_numbers(text or ""):
            result.checked += 1
            if _matches(number, known):
                result.verified += 1
            else:
                result.unverified.append(number.text)
    return result


def texts_of(obj: Any) -> list[str]:
    """All strings inside a Pydantic model / dict / list, for `check_numbers`."""
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in texts_of(v)]
    if isinstance(obj, (list, tuple)):
        return [t for v in obj for t in texts_of(v)]
    return []
