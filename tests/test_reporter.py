from pathlib import Path

from src.config import Config, ModelConfig
from src.evaluator import ModuleResult, Nugget
from src.human_score import HumanScore
from src.reporter import (
    AgreementRow, agreement, mean_absolute_difference, weighted_score_1000,
)


def _cfg(modules):
    return Config(ModelConfig("m", 1, 100), Path("data/cache"), modules)


def _ai(score, n=2, module="fact_correctness"):
    nuggets = [Nugget(f"f{i}", True) for i in range(n)]
    return ModuleResult(module, score, nuggets, [], score is not None, "")


def _hs(qid, module, score, scorer="me"):
    return HumanScore(qid, module, scorer, score, "")


def test_agreement_gap():
    rows = agreement(
        {"q1": [_ai(100, 4)]}, [_hs("q1", "fact_correctness", 50)],
    )
    assert rows == [AgreementRow("q1", "fact_correctness", 100, 50, 50, 4)]


def test_agreement_excludes_missing_human():
    rows = agreement({"q1": [_ai(100)]}, [])
    assert rows == []


def test_agreement_excludes_other_scorer():
    rows = agreement(
        {"q1": [_ai(100)]}, [_hs("q1", "fact_correctness", 50, scorer="someone")],
    )
    assert rows == []


def test_agreement_ai_unscored_visible_but_no_gap():
    rows = agreement(
        {"q1": [_ai(None, n=0)]}, [_hs("q1", "fact_correctness", 60)],
    )
    assert len(rows) == 1
    assert rows[0].gap is None
    assert rows[0].human_score == 60


def test_mad():
    rows = [
        AgreementRow("q1", "m", 100, 50, 50, 4),
        AgreementRow("q2", "m", 80, 70, 10, 3),
    ]
    assert mean_absolute_difference(rows) == 30.0


def test_mad_ignores_none():
    rows = [
        AgreementRow("q1", "m", None, 50, None, None),
        AgreementRow("q2", "m", 80, 70, 10, 3),
    ]
    assert mean_absolute_difference(rows) == 10.0


def test_mad_empty_is_none():
    assert mean_absolute_difference([]) is None


# Locked formula: sum(score*weight)/sum(weight)/100*1000
def test_weighted_single_module():
    cfg = _cfg([{"name": "fact_correctness", "weight": 100}])
    assert weighted_score_1000([_ai(100)], cfg) == 1000
    assert weighted_score_1000([_ai(50)], cfg) == 500


def test_weighted_two_modules():
    cfg = _cfg([{"name": "fact_correctness", "weight": 60},
                {"name": "structure", "weight": 40}])
    results = [_ai(100, module="fact_correctness"),
               _ai(50, module="structure")]
    # 100*60 + 50*40 = 8000; /100 weight = 80; /100*1000 = 800
    assert weighted_score_1000(results, cfg) == 800


def test_weighted_unscored_module_is_none():
    cfg = _cfg([{"name": "fact_correctness", "weight": 100}])
    assert weighted_score_1000([_ai(None)], cfg) is None


def test_weighted_no_modules_is_none():
    assert weighted_score_1000([], _cfg([])) is None