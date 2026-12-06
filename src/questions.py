"""Load and validate the question bank (data/questions.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    structure: str
    reference_answer: str


class QuestionError(ValueError):
    """Raised when the question bank is missing, malformed, or has a bad entry."""


_REQUIRED = ("id", "question", "structure", "reference_answer")


def _validate_entry(raw: dict, idx: int) -> Question:
    if not isinstance(raw, dict):
        raise QuestionError(f"Entry {idx} is not an object")
    for field in _REQUIRED:
        if field not in raw:
            raise QuestionError(f"Entry {idx} missing required field '{field}'")
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise QuestionError(f"Entry {idx} field '{field}' must be a non-empty string")
    return Question(
        id=raw["id"],
        question=raw["question"],
        structure=raw["structure"],
        reference_answer=raw["reference_answer"],
    )


def load_questions(path: str | Path = "data/questions.json") -> list[Question]:
    p = Path(path)
    if not p.exists():
        raise QuestionError(f"Question bank not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise QuestionError(f"Invalid JSON in {p}: {e}") from e
    if not isinstance(raw, list):
        raise QuestionError("Question bank must be a JSON list")
    out = [_validate_entry(entry, i) for i, entry in enumerate(raw)]
    ids = [q.id for q in out]
    if len(ids) != len(set(ids)):
        raise QuestionError("Duplicate question ids in question bank")
    return out


def get_question(qid: str, path: str | Path = "data/questions.json") -> Question:
    for q in load_questions(path):
        if q.id == qid:
            return q
    raise QuestionError(f"No question with id '{qid}'")