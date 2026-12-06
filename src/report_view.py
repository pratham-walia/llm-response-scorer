"""Display helpers for the dashboard. Pure functions, unit-tested,
so UI honesty rules (show n, show parse failure) are enforced by tests."""
from __future__ import annotations

from src.evaluator import ModuleResult


def score_label(result: ModuleResult) -> str:
    """Human-readable AI score line that ALWAYS shows sample size n."""
    if not result.parse_ok or result.score is None:
        return "AI could not be scored (parse failed) — no comparison"
    return f"AI score: {result.score}/100   (n={len(result.nuggets)} facts)"


def fact_rows(result: ModuleResult) -> list[dict]:
    """Rows for the facts table: text + supported label."""
    return [
        {"fact": n.text, "supported": "yes" if n.supported else "NO"}
        for n in result.nuggets
    ]