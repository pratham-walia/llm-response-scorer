"""Stage 4: reporting logic. Pure functions, unit-tested.

Agreement metric: mean absolute difference (MAD) between AI and human score,
per (question, module). One scorer only, so no inter-rater statistics.
Weighted score out of 1000: sum(weight * score)/100 * 10, weights sum to 100.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.config import Config
from src.evaluator import ModuleResult
from src.human_score import HumanScore


@dataclass(frozen=True)
class AgreementRow:
    question_id: str
    module: str
    ai_score: int | None
    human_score: int
    gap: int | None      # |ai - human|, None if ai_score is None
    n: int | None        # nuggets behind the ai score, None if unscored


def agreement(
    ai_results: dict[str, list[ModuleResult]],
    human_scores: list[HumanScore],
    scorer: str = "me",
) -> list[AgreementRow]:
    """One row per (question, module) that has a human score.

    Questions with no human score are excluded (missing != zero).
    AI scores that are None are included with gap=None so the failure is
    visible, not dropped.
    """
    rows: list[AgreementRow] = []
    for hs in human_scores:
        if hs.scorer != scorer:
            continue
        modules = ai_results.get(hs.question_id, [])
        ai = next((m for m in modules if m.module == hs.module), None)
        if ai is None:
            rows.append(AgreementRow(
                hs.question_id, hs.module, None, hs.score, None, None))
            continue
        gap = None if ai.score is None else abs(ai.score - hs.score)
        rows.append(AgreementRow(
            hs.question_id, hs.module, ai.score, hs.score, gap,
            len(ai.nuggets) if ai.parse_ok else None))
    rows.sort(key=lambda r: (r.question_id, r.module))
    return rows


def mean_absolute_difference(rows: list[AgreementRow]) -> float | None:
    """Mean of non-None gaps. None if there are no comparable rows."""
    gaps = [r.gap for r in rows if r.gap is not None]
    if not gaps:
        return None
    return round(sum(gaps) / len(gaps), 2)


def weighted_score_1000(
    results: list[ModuleResult], config: Config,
) -> int | None:
    """Composite out of 1000. None if any configured module is unscored."""
    if not config.modules:
        return None
    by_name = {m.module: m for m in results}
    total = 0.0
    weight_sum = 0.0
    for mod in config.modules:
        name = mod["name"]
        weight = float(mod.get("weight", 0))
        result = by_name.get(name)
        if result is None or result.score is None:
            return None
        total += result.score * weight
        weight_sum += weight
    if weight_sum == 0:
        return None
    return round(total / weight_sum / 100 * 1000)