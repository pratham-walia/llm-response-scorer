import json

import pytest

from src.human_score import (
    HumanScore, HumanScoreError, load_human_scores, save_human_score,
)


def _hs(**kw):
    base = dict(question_id="q1", module="fact_correctness",
                scorer="me", score=80, comment="")
    base.update(kw)
    return HumanScore(**base)


def test_save_load_roundtrip(tmp_path):
    p = tmp_path / "h.json"
    save_human_score(_hs(score=75, comment="ok"), p)
    out = load_human_scores(p)
    assert len(out) == 1
    assert out[0].score == 75
    assert out[0].comment == "ok"


def test_overwrite_same_key(tmp_path):
    p = tmp_path / "h.json"
    save_human_score(_hs(score=50), p)
    save_human_score(_hs(score=90), p)
    out = load_human_scores(p)
    assert len(out) == 1
    assert out[0].score == 90


def test_different_scorer_kept(tmp_path):
    p = tmp_path / "h.json"
    save_human_score(_hs(scorer="me", score=50), p)
    save_human_score(_hs(scorer="friend", score=70), p)
    out = load_human_scores(p)
    assert {e.scorer for e in out} == {"me", "friend"}


def test_out_of_range_rejected(tmp_path):
    with pytest.raises(HumanScoreError, match="outside"):
        save_human_score(_hs(score=101), tmp_path / "h.json")


def test_bool_rejected(tmp_path):
    with pytest.raises(HumanScoreError, match="int"):
        save_human_score(_hs(score=True), tmp_path / "h.json")


def test_malformed_file(tmp_path):
    p = tmp_path / "h.json"
    p.write_text("{bad", encoding="utf-8")
    with pytest.raises(HumanScoreError, match="Invalid JSON"):
        load_human_scores(p)


def test_empty_missing_file(tmp_path):
    assert load_human_scores(tmp_path / "nope.json") == []