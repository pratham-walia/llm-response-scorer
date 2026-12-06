from pathlib import Path

import pytest

from src.cache import Cache
from src.config import Config, ModelConfig
from src.llm_client import FakeClient
from src.questions import Question
from src.scoring import score_response


def _cfg(modules):
    return Config(ModelConfig("m", 1, 100), Path("data/cache"), modules)


def _q():
    return Question("a", "Q", "S", "R")


class _PerFactClient(FakeClient):
    def __init__(self):
        super().__init__("")
        self._seq = None

    def generate(self, system, prompt, max_tokens, timeout):
        self.calls.append({"prompt": prompt})
        if "Extract the atomic factual claims" in prompt:
            return '["f1", "f2"]'
        if "FACT:" in prompt:
            return '{"supported": true}'
        return "resp"


def test_no_modules_raises(tmp_path):
    with pytest.raises(ValueError, match="No modules"):
        score_response(_q(), "R", _PerFactClient(), _cfg([]), Cache(tmp_path))


def test_unknown_module_raises(tmp_path):
    with pytest.raises(KeyError, match="Unknown evaluator"):
        score_response(_q(), "R", _PerFactClient(),
                       _cfg([{"name": "nope", "weight": 100}]), Cache(tmp_path))


def test_runs_configured_module(tmp_path):
    results = score_response(
        _q(), "R", _PerFactClient(),
        _cfg([{"name": "fact_correctness", "weight": 100}]), Cache(tmp_path),
    )
    assert len(results) == 1
    assert results[0].module == "fact_correctness"
    assert results[0].score == 100  # both facts supported