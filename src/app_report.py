"""Stage 4 dashboard: report view. Run from project root:
    python -m streamlit run src/app_report.py

Shows AI-vs-human per question (bar), fact-status breakdown (pie),
and the weighted /1000 ONLY when there are >=2 modules. Honest about n.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.cache import Cache, make_key
from src.config import load_config
from src.human_score import load_human_scores
from src.llm_client import OllamaClient
from src.modules import get_evaluator
from src.questions import load_questions
from src.reporter import agreement, mean_absolute_difference, weighted_score_1000

BASE_URL = "http://localhost:11434"
HUMAN_SCORES_PATH = "data/human_scores.json"

st.set_page_config(page_title="Model Report", layout="wide")


def _ai_by_question(config, cache):
    client = OllamaClient(config.model.name, BASE_URL)
    out = {}
    for q in load_questions("data/questions.json"):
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


def main() -> None:
    config = load_config("configs/config.yaml")
    cache = Cache(config.cache_dir)
    human = load_human_scores(HUMAN_SCORES_PATH)

    st.title("Model Report")

    if not human:
        st.info("No human scores yet. Run the scoring dashboard first: "
                "`python -m streamlit run src/app_streamlit.py`")
        return

    ai = _ai_by_question(config, cache)
    rows = agreement(ai, human, scorer="me")
    if not rows:
        st.warning("Human scores exist but no matching AI results were found.")
        return

    n_questions = len({r.question_id for r in rows})
    n_modules = len(config.modules)

    # Prominent honesty banner
    st.warning(
        f"**Sample: {n_questions} question(s), {n_modules} module(s), "
        f"1 scorer, 1 model (`{config.model.name}`).** "
        "This is illustrative, not conclusive. Agreement = mean absolute "
        "difference between AI and human scores; lower is closer."
    )

    # --- AI vs human bar chart, per question ---
    st.subheader("AI vs human score, per question")
    chart = {r.question_id: {"AI": r.ai_score if r.ai_score is not None else 0,
                             "Human": r.human_score} for r in rows}
    st.bar_chart(chart, horizontal=True)

    # --- Fact-status pie, per question (from AI nuggets) ---
    st.subheader("What the AI judge saw")
    for qid, results in ai.items():
        for res in results:
            if not res.parse_ok or not res.nuggets:
                st.write(f"`{qid}` / {res.module}: no parseable result.")
                continue
            supported = sum(1 for n in res.nuggets if n.supported)
            unsupported = len(res.nuggets) - supported
            st.write(f"`{qid}` / {res.module}: "
                     f"{supported} supported, {unsupported} not supported "
                     f"(n={len(res.nuggets)})")
            st.bar_chart({"count": {"supported": supported,
                                    "not supported": unsupported}},
                         horizontal=True, color="#2e7d32")

    # --- Detail table ---
    st.subheader("Detail")
    st.dataframe(
        [{"question": r.question_id,
          "module": r.module,
          "AI": r.ai_score if r.ai_score is not None else "—",
          "human": r.human_score,
          "gap (lower=closer)": r.gap if r.gap is not None else "—",
          "facts behind AI score (n)": r.n if r.n is not None else "—"}
         for r in rows],
        width="stretch", hide_index=True,
    )

    mad = mean_absolute_difference(rows)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Mean absolute difference", f"{mad}" if mad is not None else "—")
    with c2:
        st.metric("Scored questions", n_questions)

    # --- Weighted score: only meaningful with >=2 modules ---
    st.subheader("Weighted score")
    if n_modules < 2:
        st.info(
            "Weighted /1000 is only meaningful with 2+ modules with different "
            "weights. With 1 module it would always read 0, 500, or 1000, so "
            "it is hidden. Add modules (readability, structure, ...) to enable it."
        )
    else:
        for qid, results in ai.items():
            w = weighted_score_1000(results, config)
            st.write(f"`{qid}`: **{w if w is not None else '—'} / 1000**")

    st.caption(
        "AI scores are computed in code as % of atomic facts supported against "
        "the reference (precision, not recall). Every score is shown with n — "
        "a 100/100 on 4 facts is not a verdict on the model."
    )


if __name__ == "__main__":
    main()