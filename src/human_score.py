"""Human scoring: save/load. No Streamlit import here — this is the tested logic."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

SCORE_MIN, SCORE_MAX = 0, 100
DEFAULT_SCORER = "me"


@dataclass(frozen=True)
class HumanScore:
    question_id: str
    module: str
    scorer: str
    score: int
    comment: str = ""


class HumanScoreError(ValueError):
    """Raised on invalid score or malformed store."""


def _validate(hs: HumanScore) -> None:
    if not isinstance(hs.score, int) or isinstance(hs.score, bool):
        raise HumanScoreError(f"score must be int, got {type(hs.score).__name__}")
    if not (SCORE_MIN <= hs.score <= SCORE_MAX):
        raise HumanScoreError(f"score {hs.score} outside {SCORE_MIN}-{SCORE_MAX}")
    for f in ("question_id", "module", "scorer"):
        if not getattr(hs, f):
            raise HumanScoreError(f"{f} must be non-empty")


def _key(hs: HumanScore) -> tuple[str, str, str]:
    return (hs.question_id, hs.module, hs.scorer)


def load_human_scores(path: str | Path = "data/human_scores.json") -> list[HumanScore]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HumanScoreError(f"Invalid JSON in {p}: {e}") from e
    if not isinstance(raw, list):
        raise HumanScoreError("human scores file must be a JSON list")
    out = []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise HumanScoreError(f"entry {i} not an object")
        try:
            out.append(HumanScore(
                question_id=e["question_id"], module=e["module"],
                scorer=e["scorer"], score=e["score"],
                comment=e.get("comment", ""),
            ))
        except KeyError as ke:
            raise HumanScoreError(f"entry {i} missing {ke}") from ke
    return out


def save_human_score(hs: HumanScore, path: str | Path = "data/human_scores.json") -> None:
    _validate(hs)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_human_scores(p)
    k = _key(hs)
    merged = [e for e in existing if _key(e) != k] + [hs]
    merged.sort(key=_key)
    p.write_text(
        json.dumps([asdict(e) for e in merged], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )