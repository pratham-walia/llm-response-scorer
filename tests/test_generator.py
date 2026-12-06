from pathlib import Path

from src.cache import Cache
from src.config import Config, ModelConfig
from src.generator import GenerateRequest, build_prompt, generate_response
from src.llm_client import FakeClient


def _config():
    return Config(
        model=ModelConfig(name="m", timeout_s=10, max_tokens=100),
        cache_dir=Path("data/cache"),
        modules=[],
    )


def test_build_prompt_includes_both():
    p = build_prompt("Q?", "include a table")
    assert "Q?" in p
    assert "include a table" in p


def test_generate_calls_client_once_then_cache(tmp_path):
    cache = Cache(tmp_path)
    client = FakeClient("ANSWER")
    req = GenerateRequest(question="Q?", structure="bullets")
    out1 = generate_response(req, client, _config(), cache)
    out2 = generate_response(req, client, _config(), cache)
    assert out1 == out2 == "ANSWER"
    assert len(client.calls) == 1  # second call served from cache


def test_different_structure_misses_cache(tmp_path):
    cache = Cache(tmp_path)
    client = FakeClient("A")
    generate_response(GenerateRequest("Q", "s1"), client, _config(), cache)
    generate_response(GenerateRequest("Q", "s2"), client, _config(), cache)
    assert len(client.calls) == 2