"""Fact-correctness via FActScore-style binary support, per-fact verify.

Step 1: one call extracts atomic factual claims (JSON list of sentences).
Step 2: one call PER claim, asking "is this supported by the reference?".
        Single-boolean output -> no counting errors.
Score = 100 * supported / N, computed in code.
Improvements are not collected in v1 (limitation noted in README).
"""
from __future__ import annotations

import json

from src.config import Config
from src.evaluator import Evaluator, ModuleResult, Nugget, score_from_nuggets
from src.llm_client import LLMClient
from src.questions import Question

EXTRACT_PROMPT = (
    "Extract the atomic factual claims made in the RESPONSE below.\n"
    "Each claim must be a COMPLETE, SELF-CONTAINED SENTENCE that asserts a "
    "fact (not a bare noun or phrase).\n"
    "Return ONLY a JSON array of strings. No preamble. No explanation. "
    "No markdown fences.\n\n"
    "RESPONSE:\n{response}"
)

VERIFY_ONE_PROMPT = (
    "Decide whether the FACT below is SUPPORTED by the REFERENCE answer.\n"
    "Supported if the reference states it or directly entails it; otherwise "
    "not supported. Judge ONLY against the reference.\n\n"
    "REFERENCE:\n{reference}\n\n"
    "FACT:\n{fact}\n\n"
    "Return ONLY the JSON object {{\"supported\": true}} or "
    "{{\"supported\": false}}. No other text."
)


def parse_claims(raw: str) -> list[str]:
    """Slice first '['..last ']' and json.loads. Tolerates preamble."""
    if not isinstance(raw, str):
        return []
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [c for c in data if isinstance(c, str) and c.strip()]


def parse_single_bool(raw: str) -> bool | None:
    """Accept {"supported": true} or bare true/false. Return None on failure."""
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    # Find the first {...} object if present
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(s[start:end + 1])
            if isinstance(data, dict):
                v = data.get("supported")
                if isinstance(v, bool):
                    return v
        except json.JSONDecodeError:
            pass
    # Fallbacks for bare tokens
    if s in ("true", "yes"):
        return True
    if s in ("false", "no"):
        return False
    return None


class FactCorrectnessEvaluator(Evaluator):
    @property
    def name(self) -> str:
        return "fact_correctness"

    @property
    def guide(self) -> str:
        return (
            "Whether each stated atomic fact is supported by the reference "
            "answer. Binary support only; missing reference facts are not "
            "penalized (precision, not recall)."
        )

    def run_llm(self, question: Question, response: str,
                client: LLMClient, config: Config) -> tuple[ModuleResult, str]:
        claims_raw = client.generate(
            system="You extract atomic claims and return JSON only.",
            prompt=EXTRACT_PROMPT.format(response=response),
            max_tokens=config.model.max_tokens,
            timeout=config.model.timeout_s,
        )
        claims = parse_claims(claims_raw)
        if not claims:
            return (
                ModuleResult(self.name, None, parse_ok=False, raw=claims_raw),
                claims_raw,
            )

        nuggets: list[Nugget] = []
        debug_parts: list[str] = []
        for fact in claims:
            raw = client.generate(
                system="You judge factual support and return JSON only.",
                prompt=VERIFY_ONE_PROMPT.format(
                    reference=question.reference_answer, fact=fact),
                max_tokens=64,
                timeout=config.model.timeout_s,
            )
            debug_parts.append(raw)
            supported = parse_single_bool(raw)
            if supported is None:
                # Any unparseable fact fails the whole module. No silent default.
                return (
                    ModuleResult(self.name, None, parse_ok=False, raw=raw),
                    "\n---\n".join(debug_parts),
                )
            nuggets.append(Nugget(text=fact, supported=supported))

        score = score_from_nuggets(nuggets)
        result = ModuleResult(
            module=self.name, score=score, nuggets=nuggets,
            improvements=[], parse_ok=score is not None,
            raw=json.dumps({"claims": claims, "verified": len(nuggets)}),
        )
        return result, "\n---\n".join(debug_parts)