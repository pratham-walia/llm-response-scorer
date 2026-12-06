"""LLM client interface + Fake + Ollama implementations.

Tests never hit Ollama. OllamaClient uses the /api/generate endpoint;
its request-building and check_ollama are covered by mocked tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import requests


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system: str, prompt: str, max_tokens: int, timeout: int) -> str:
        """Return the model's text response."""


class FakeClient(LLMClient):
    """Deterministic client for tests. Returns canned text and counts calls."""

    def __init__(self, response: str = "FAKE RESPONSE"):
        self._response = response
        self.calls: list[dict] = []

    def generate(self, system: str, prompt: str, max_tokens: int, timeout: int) -> str:
        self.calls.append(
            {"system": system, "prompt": prompt, "max_tokens": max_tokens, "timeout": timeout}
        )
        return self._response


class OllamaClient(LLMClient):
    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _build_payload(self, system: str, prompt: str, max_tokens: int) -> dict:
        return {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }

    def generate(self, system: str, prompt: str, max_tokens: int, timeout: int) -> str:
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=self._build_payload(system, prompt, max_tokens),
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if "response" not in data:
            raise ValueError(f"Unexpected Ollama response: {data}")
        return data["response"]


def check_ollama(base_url: str = "http://localhost:11434") -> tuple[bool, list[str]]:
    """Return (reachable, model_names). Never raises."""
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        return True, [m for m in models if m]
    except (requests.RequestException, ValueError):
        return False, []