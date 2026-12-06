import json

import pytest

from src.questions import QuestionError, get_question, load_questions


def _write(tmp_path, payload):
    p = tmp_path / "q.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_loads_valid(tmp_path):
    p = _write(tmp_path, [{
        "id": "a", "question": "Q", "structure": "S", "reference_answer": "R",
    }])
    qs = load_questions(p)
    assert len(qs) == 1
    assert qs[0].id == "a"


def test_missing_file(tmp_path):
    with pytest.raises(QuestionError, match="not found"):
        load_questions(tmp_path / "nope.json")


def test_malformed_entry(tmp_path):
    p = _write(tmp_path, [{"id": "a", "question": "Q", "structure": "S"}])
    with pytest.raises(QuestionError, match="reference_answer"):
        load_questions(p)


def test_duplicate_ids(tmp_path):
    p = _write(tmp_path, [
        {"id": "a", "question": "Q", "structure": "S", "reference_answer": "R"},
        {"id": "a", "question": "Q2", "structure": "S", "reference_answer": "R"},
    ])
    with pytest.raises(QuestionError, match="Duplicate"):
        load_questions(p)


def test_get_question(tmp_path):
    p = _write(tmp_path, [{
        "id": "a", "question": "Q", "structure": "S", "reference_answer": "R",
    }])
    assert get_question("a", p).question == "Q"
    with pytest.raises(QuestionError, match="No question"):
        get_question("zzz", p)