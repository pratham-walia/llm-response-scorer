"""Run every configured evaluator module over one response."""
from __future__ import annotations

from src.cache import Cache
from src.config import Config
from src.evaluator import ModuleResult
from src.llm_client import LLMClient
from src.modules import get_evaluator
from src.questions import Question


def score_response(
    question: Question,
    response: str,
    client: LLMClient,
    config: Config,
    cache: Cache,
) -> list[ModuleResult]:
    if not config.modules:
        raise ValueError("No modules configured in configs/config.yaml")

    results: list[ModuleResult] = []
    for mod_cfg in config.modules:
        name = mod_cfg.get("name")
        if not name:
            raise ValueError(f"Module config missing 'name': {mod_cfg}")
        evaluator = get_evaluator(name)  # raises loudly on unknown name
        results.append(evaluator.evaluate(question, response, client, config, cache))
    return results