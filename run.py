"""CLI entrypoint. Commands: probe, doctor, generate, score, show, report."""
from __future__ import annotations

import argparse
import sys

from tabulate import tabulate

from src.cache import Cache, make_key
from src.config import Config, load_config
from src.evaluator import ModuleResult
from src.generator import GenerateRequest, generate_response
from src.human_score import load_human_scores
from src.llm_client import OllamaClient, check_ollama
from src.modules import get_evaluator
from src.questions import get_question, load_questions
from src.reporter import agreement, mean_absolute_difference, weighted_score_1000
from src.scoring import score_response
from src.system_probe import run_probe

BASE_URL = "http://localhost:11434"
LOW_RAM_WARN_GB = 2.0


def cmd_probe(args, config: Config) -> None:
    r = run_probe(BASE_URL, config.model.name)
    print(f"Model:            {config.model.name}")
    print(f"Total RAM (GB):   {r.total_ram_gb}")
    print(f"Available RAM:    {r.available_ram_gb}")
    print(f"Model on disk:    {r.model_disk_gb}")
    print(f"One call (s):     {r.call_seconds}")


def cmd_doctor(args, config: Config) -> None:
    reachable, models = check_ollama(BASE_URL)
    r = run_probe(BASE_URL, config.model.name, do_call=False)
    rows = [
        ["Ollama reachable", reachable],
        ["Model configured", config.model.name],
        ["Model present", config.model.name in models],
        ["Models available", ", ".join(models) if models else "(none)"],
        ["Total RAM (GB)", r.total_ram_gb],
        ["Available RAM (GB)", r.available_ram_gb],
        ["Model on disk (GB)", r.model_disk_gb],
        ["max_tokens", config.model.max_tokens],
        ["timeout_s", config.model.timeout_s],
    ]
    print(tabulate(rows, headers=["check", "value"], tablefmt="github"))
    if not reachable:
        print("\n[WARN] Ollama is not reachable. Is the Ollama app running?")
    if reachable and config.model.name not in models:
        print(f"\n[WARN] Model '{config.model.name}' not pulled. "
              f"Run: ollama pull {config.model.name}")
    if r.available_ram_gb is not None and r.available_ram_gb < LOW_RAM_WARN_GB:
        print(f"\n[WARN] Only {r.available_ram_gb} GB RAM available. "
              f"Calls may be slow. Close heavy apps.")


def cmd_generate(args, config: Config) -> None:
    client = OllamaClient(config.model.name, BASE_URL)
    cache = Cache(config.cache_dir)
    print(generate_response(
        GenerateRequest(question=args.question, structure=args.structure),
        client, config, cache))


def cmd_score(args, config: Config) -> None:
    reachable, models = check_ollama(BASE_URL)
    if not reachable:
        print("[ERROR] Ollama is not reachable. Start the Ollama app.", file=sys.stderr)
        return
    if config.model.name not in models:
        print(f"[ERROR] Model '{config.model.name}' not pulled. "
              f"Run: ollama pull {config.model.name}", file=sys.stderr)
        return
    q = get_question(args.question_id, args.questions_path)
    client = OllamaClient(config.model.name, BASE_URL)
    cache = Cache(config.cache_dir)
    print(f"Question: {q.id}")
    print("Generating response ...")
    response = generate_response(
        GenerateRequest(question=q.question, structure=q.structure),
        client, config, cache)
    print(f"Response ({len(response)} chars) cached/generated.\n")
    print("Scoring ...")
    results = score_response(q, response, client, config, cache)
    rows = [[r.module, r.score if r.score is not None else "—",
             len(r.nuggets), len(r.improvements),
             "yes" if r.parse_ok else "NO (parse failed)"] for r in results]
    print(tabulate(rows, headers=["module", "score", "nuggets",
                                  "improvements", "parse_ok"], tablefmt="github"))
    for r in results:
        if not r.parse_ok:
            print(f"\n[WARN] {r.module} failed to parse. Raw (first 300):")
            print(r.raw[:300])


def cmd_show(args, config: Config) -> None:
    q = get_question(args.question_id, args.questions_path)
    cache = Cache(config.cache_dir)
    gen_key = make_key("generate", config.model.name,
                       question=q.question, structure=q.structure)
    response = cache.get(gen_key)
    if response is None:
        print(f"[ERROR] No cached response. Run: python run.py score "
              f"--question-id {q.id}", file=sys.stderr)
        return
    client = OllamaClient(config.model.name, BASE_URL)
    for mod_cfg in config.modules:
        ev = get_evaluator(mod_cfg["name"])
        result = ev.evaluate(q, response, client, config, cache)
        print(f"Module: {result.module}    Score: {result.score}    "
              f"n={len(result.nuggets)}    parse_ok: {result.parse_ok}\n")
        print("Atomic facts:")
        for n in result.nuggets:
            print(f"  [{'supported' if n.supported else 'NOT supported'}] {n.text}")
        if not result.parse_ok:
            print("\n[WARN] failed to parse. Raw (first 300):")
            print(result.raw[:300])


def _ai_results_for_all_questions(config: Config, cache: Cache,
                                  questions_path: str) -> dict[str, list[ModuleResult]]:
    """Load cached AI results for every question that has a cached response."""
    client = OllamaClient(config.model.name, BASE_URL)
    out: dict[str, list[ModuleResult]] = {}
    for q in load_questions(questions_path):
        gen_key = make_key("generate", config.model.name,
                           question=q.question, structure=q.structure)
        response = cache.get(gen_key)
        if response is None:
            continue
        results = []
        for mod_cfg in config.modules:
            ev = get_evaluator(mod_cfg["name"])
            results.append(ev.evaluate(q, response, client, config, cache))
        out[q.id] = results
    return out


def cmd_report(args, config: Config) -> None:
    cache = Cache(config.cache_dir)
    human = load_human_scores("data/human_scores.json")
    if not human:
        print("No human scores yet. Run the dashboard and score a question "
              "(python -m streamlit run src/app_streamlit.py).", file=sys.stderr)
        return
    ai = _ai_results_for_all_questions(config, cache, args.questions_path)
    rows = agreement(ai, human, scorer=args.scorer)
    if not rows:
        print(f"No comparable rows for scorer '{args.scorer}'.", file=sys.stderr)
        return

    table = [[r.question_id, r.module,
              r.ai_score if r.ai_score is not None else "—",
              r.human_score,
              r.gap if r.gap is not None else "—",
              r.n if r.n is not None else "—"] for r in rows]
    print(tabulate(table,
                   headers=["question", "module", "AI", "human", "gap", "n"],
                   tablefmt="github"))

    mad = mean_absolute_difference(rows)
    print(f"\nMean absolute difference (AI vs human): "
          f"{mad if mad is not None else '—'}")

    for qid, results in ai.items():
        w = weighted_score_1000(results, config)
        print(f"Weighted score /1000 [{qid}]: {w if w is not None else '—'}")

    n_q = len({r.question_id for r in rows})
    print(f"\nNote: {len(rows)} row(s), {n_q} question(s), single scorer "
          f"'{args.scorer}', single model '{config.model.name}'. "
          f"Illustrative, not conclusive.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    sub.add_parser("doctor")
    g = sub.add_parser("generate")
    g.add_argument("--question", required=True)
    g.add_argument("--structure", required=True)
    s = sub.add_parser("score")
    s.add_argument("--question-id", required=True)
    s.add_argument("--questions-path", default="data/questions.json")
    sh = sub.add_parser("show")
    sh.add_argument("--question-id", required=True)
    sh.add_argument("--questions-path", default="data/questions.json")
    r = sub.add_parser("report")
    r.add_argument("--questions-path", default="data/questions.json")
    r.add_argument("--scorer", default="me")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    {"probe": cmd_probe, "doctor": cmd_doctor, "generate": cmd_generate,
     "score": cmd_score, "show": cmd_show, "report": cmd_report}[args.cmd](args, config)
    return 0


if __name__ == "__main__":
    sys.exit(main())