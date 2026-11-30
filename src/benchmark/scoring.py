"""Scoring for numeric GSM8K answers."""

from __future__ import annotations

import re

SUFFIX = "\n\nEnd your response with exactly one line in the format: ANSWER: <number>"
NUMBER = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"
MARKED = re.compile(rf"ANSWER:[\s*$]*({NUMBER})", re.IGNORECASE)
ANY = re.compile(NUMBER)


def predicted_number(text: str) -> tuple[float | None, str]:
    """The final answer and how it was found: "marker", "last-number" or "none"."""
    for pattern, how in ((MARKED, "marker"), (ANY, "last-number")):
        matches = pattern.findall(text)
        if matches:
            return float(matches[-1].replace(",", "")), how
    return None, "none"


def is_correct(text: str, gold: str) -> bool:
    value, _ = predicted_number(text)
    return value is not None and abs(value - float(gold.replace(",", ""))) < 1e-6


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    if total == 0:
        return 0.0, 1.0
    p = correct / total
    centre = p + z * z / (2 * total)
    spread = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5
    scale = 1 + z * z / total
    return (centre - spread) / scale, (centre + spread) / scale
