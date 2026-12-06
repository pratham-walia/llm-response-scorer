"""Evaluator base class. Per-module agents subclass this.

Shared flow: build prompts -> LLM call(s) -> JSON parse -> validate -> cache.
Score computed in code from nuggets (FActScore: % atomic facts supported).

Contract per_fact_verify_v1: modules do their own multi-call verification
inside run_llm and return (module_result, raw_debug). The base handles
caching by content hash. Improvements are not collected in v1.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.cache import Cache, make_key
from src.config import Config
from src.llm_client import LLMClient
from src.questions import Question

CONTRACT = "per_fact_verify_v1"


@dataclass(frozen=True)
class Nugget:
    text: str
    supported: bool


@dataclass(frozen=True)
class ModuleResult:
    module: str
    score: int | None
    nuggets: list[Nugget] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    parse_ok: bool = True
    raw: str = ""


def score_from_nuggets(nuggets: list[Nugget]) -> int | None:
    if not nuggets:
        return None
    return round(100 * sum(1 for n in nuggets if n.supported) / len(nuggets))


class Evaluator(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def guide(self) -> str: ...

    @abstractmethod
    def run_llm(self, question: Question, response: str,
                client: LLMClient, config: Config) -> tuple[ModuleResult, str]:
        """Do all LLM calls, return (result, raw_debug_text)."""

    def evaluate(self, question: Question, response: str, client: LLMClient,
                 config: Config, cache: Cache) -> ModuleResult:
        key = make_key(
            "evaluate", config.model.name,
            module=self.name, guide=self.guide,
            question=question.question, structure=question.structure,
            reference=question.reference_answer, response=response,
            flow=type(self).__name__, contract=CONTRACT,
        )
        cached = cache.get(key)
        if cached is not None:
            return ModuleResult(
                module=cached["module"], score=cached["score"],
                nuggets=[Nugget(**n) for n in cached["nuggets"]],
                improvements=cached["improvements"],
                parse_ok=cached["parse_ok"], raw=cached["raw"],
            )

        result, raw = self.run_llm(question, response, client, config)

        cache.set(key, {
            "module": result.module, "score": result.score,
            "nuggets": [{"text": n.text, "supported": n.supported}
                        for n in result.nuggets],
            "improvements": result.improvements,
            "parse_ok": result.parse_ok, "raw": raw,
        })
        return ModuleResult(
            module=result.module, score=result.score,
            nuggets=list(result.nuggets),
            improvements=list(result.improvements),
            parse_ok=result.parse_ok, raw=raw,
        )