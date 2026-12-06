"""Stage 1: generate + cache the response to a structured prompt."""
from __future__ import annotations

from dataclasses import dataclass

from src.cache import Cache, make_key
from src.config import Config
from src.llm_client import LLMClient

SYSTEM_PROMPT = (
    "You are answering a hard question. Follow the requested structure exactly."
)


@dataclass(frozen=True)
class GenerateRequest:
    question: str
    structure: str  # free-text output-structure instructions, independent of question


def build_prompt(question: str, structure: str) -> str:
    return (
        f"QUESTION:\n{question}\n\n"
        f"REQUIRED OUTPUT STRUCTURE:\n{structure}\n\n"
        "Answer the question, following the required structure."
    )


def generate_response(
    req: GenerateRequest, client: LLMClient, config: Config, cache: Cache
) -> str:
    key = make_key(
        "generate",
        config.model.name,
        question=req.question,
        structure=req.structure,
    )

    def _call() -> str:
        return client.generate(
            system=SYSTEM_PROMPT,
            prompt=build_prompt(req.question, req.structure),
            max_tokens=config.model.max_tokens,
            timeout=config.model.timeout_s,
        )

    return cache.get_or_compute(key, _call)