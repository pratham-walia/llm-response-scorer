from unittest.mock import patch

import requests

from src.llm_client import FakeClient, OllamaClient, check_ollama


def test_fake_returns_and_counts():
    c = FakeClient("hello")
    assert c.generate("s", "p", 10, 5) == "hello"
    assert c.generate("s", "p", 10, 5) == "hello"
    assert len(c.calls) == 2
    assert c.calls[0]["system"] == "s"


def test_ollama_payload_shape():
    c = OllamaClient("llama3.2:1b")
    payload = c._build_payload("SYS", "PROMPT", 256)
    assert payload["model"] == "llama3.2:1b"
    assert payload["system"] == "SYS"
    assert payload["prompt"] == "PROMPT"
    assert payload["stream"] is False
    assert payload["options"]["num_predict"] == 256


def test_check_ollama_reachable():
    fake = type("R", (), {
        "raise_for_status": lambda self: None,
        "json": lambda self: {"models": [{"name": "llama3.2:1b"}]},
    })()
    with patch("src.llm_client.requests.get", return_value=fake):
        ok, models = check_ollama("http://x")
    assert ok is True
    assert models == ["llama3.2:1b"]


def test_check_ollama_unreachable():
    with patch("src.llm_client.requests.get",
               side_effect=requests.RequestException("down")):
        ok, models = check_ollama("http://x")
    assert ok is False
    assert models == []