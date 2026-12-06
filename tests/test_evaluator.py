import json
from pathlib import Path

from src.cache import Cache
from src.config import Config, ModelConfig
from src.evaluator import Evaluator, ModuleResult, Nugget, score_from_nuggets
from src.llm_client import FakeClient
from src.questions import Question


class _Dummy(Evaluator):
    def __init__(self, supported):
        self._supported = supported

    @property
    def name(self):
        return "dummy"

    @property
    def guide(self):
        return "dummy guide"

    def run_llm(self, question, response, client, config):
        nuggets = [Nugget(f"f{i}", s) for i, s in enumerate(self._supported)]
        r = ModuleResult(self.name, score_from_nuggets(nuggets), nuggets,
                         [], True, "raw")
        return r, "debug"


def _cfg():
    return Config(ModelConfig("m", 1, 100), Path("data/cache"), [])


def _q():
    return Question("a", "Q", "S", "R")


def test_score_all_supported():
    assert score_from_nuggets([Nugget("a", True), Nugget("b", True)]) == 100


def test_score_none_supported():
    assert score_from_nuggets([Nugget("a", False), Nugget("b", False)]) == 0


def test_score_half():
    assert score_from_nuggets([Nugget("a", True), Nugget("b", False)]) == 50


def test_score_rounds():
    assert score_from_nuggets([Nugget("a", True), Nugget("b", True),
                               Nugget("c", False)]) == 67


def test_score_empty_is_none():
    assert score_from_nuggets([]) is None


def test_evaluate_returns_result(tmp_path):
    r = _Dummy([True, False]).evaluate(_q(), "R", FakeClient("x"),
                                       _cfg(), Cache(tmp_path))
    assert r.parse_ok and r.score == 50
    assert r.raw == "debug"


def test_cache_hit_skips_run(tmp_path):
    calls = {"n": 0}

    class _D(_Dummy):
        def run_llm(self, question, response, client, config):
            calls["n"] += 1
            return super().run_llm(question, response, client, config)

    cache = Cache(tmp_path)
    _D([True]).evaluate(_q(), "R", FakeClient("x"), _cfg(), cache)
    _D([True]).evaluate(_q(), "R", FakeClient("x"), _cfg(), cache)
    assert calls["n"] == 1