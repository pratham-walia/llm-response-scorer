import json
from pathlib import Path

from src.config import Config, ModelConfig
from src.llm_client import FakeClient
from src.modules import get_evaluator
from src.modules.fact_correctness import (
    FactCorrectnessEvaluator, parse_claims, parse_single_bool,
)
from src.questions import Question


def _cfg():
    return Config(ModelConfig("m", 5, 64), Path("data/cache"), [])


def _q():
    return Question("a", "Q", "S", "R")


def test_name_and_guide():
    e = FactCorrectnessEvaluator()
    assert e.name == "fact_correctness"
    assert "supported" in e.guide.lower()


def test_registry():
    assert isinstance(get_evaluator("fact_correctness"), FactCorrectnessEvaluator)


def test_parse_claims_plain():
    assert parse_claims('["a", "b"]') == ["a", "b"]


def test_parse_claims_with_preamble():
    assert parse_claims('Sure!\n["a", "b"]') == ["a", "b"]


def test_parse_claims_none():
    assert parse_claims("nothing") == []


def test_parse_single_bool_object():
    assert parse_single_bool('{"supported": true}') is True
    assert parse_single_bool('{"supported": false}') is False


def test_parse_single_bool_bare():
    assert parse_single_bool("true") is True
    assert parse_single_bool("False") is False


def test_parse_single_bool_garbage():
    assert parse_single_bool("maybe") is None


def test_per_fact_flow():
    class _C(FakeClient):
        def __init__(self):
            super().__init__("")
            self._seq = [
                '["fact A", "fact B", "fact C"]',
                '{"supported": true}',
                '{"supported": false}',
                '{"supported": true}',
            ]

        def generate(self, system, prompt, max_tokens, timeout):
            self.calls.append({"prompt": prompt})
            return self._seq.pop(0)

    c = _C()
    result, raw = FactCorrectnessEvaluator().run_llm(_q(), "RESP", c, _cfg())
    assert result.parse_ok
    assert [n.supported for n in result.nuggets] == [True, False, True]
    assert result.score == 67
    assert len(c.calls) == 4  # 1 extraction + 3 verifies


def test_unparseable_fact_fails_module():
    class _C(FakeClient):
        def __init__(self):
            super().__init__("")
            self._seq = [
                '["a", "b"]',
                '{"supported": true}',
                'i cannot answer',
            ]

        def generate(self, system, prompt, max_tokens, timeout):
            self.calls.append({"prompt": prompt})
            return self._seq.pop(0)

    c = _C()
    result, _ = FactCorrectnessEvaluator().run_llm(_q(), "RESP", c, _cfg())
    assert not result.parse_ok
    assert result.score is None


def test_empty_extraction_fails_module():
    class _C(FakeClient):
        def __init__(self):
            super().__init__("no array at all")

    c = _C()
    result, raw = FactCorrectnessEvaluator().run_llm(_q(), "RESP", c, _cfg())
    assert not result.parse_ok
    assert result.score is None
    assert raw == "no array at all"