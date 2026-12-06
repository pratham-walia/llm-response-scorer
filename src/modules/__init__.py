"""Registry of evaluator modules. Config names map to these classes."""
from __future__ import annotations

from src.evaluator import Evaluator
from src.modules.fact_correctness import FactCorrectnessEvaluator

REGISTRY: dict[str, type[Evaluator]] = {
    FactCorrectnessEvaluator().name: FactCorrectnessEvaluator,
}


def get_evaluator(name: str) -> Evaluator:
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown evaluator module '{name}'. Known: {sorted(REGISTRY)}"
        )
    return REGISTRY[name]()