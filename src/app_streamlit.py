"""Stage 3: human scoring dashboard. Run from project root:
    python -m streamlit run src/app_streamlit.py

The AI score is HIDDEN until the human submits, so the human is not anchored.
The AI result is obtained by re-running evaluate() over the cached response;
the cache makes that free and guarantees the same key that wrote it.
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
from src.human_score import DEFAULT_SCORER, HumanScore, save_human_score
from src.llm_client import OllamaClient
from src.modules import get_evaluator
from src.questions import load_questions
from src.report_view import fact_rows, score_label

HUMAN_SCORES_PATH = "data/human_scores.json"
BASE_URL = "http://localhost:11434"

st.set_page_config(page_title="Human Scoring Dashboard", layout="wide")


def _ai_result(question, response, config, cache):
    """Return the cached evaluate() result, or None. Uses the SAME code path
    that wrote the cache, so the key cannot mismatch."""
    client = OllamaClient(config.model.name, BASE_URL)
    ev = get_evaluator(config.modules[0]["name"])
    return ev.evaluate(question, response, client, config, cache)


def main() -> None:
    config = load_config("configs/config.yaml")
    cache = Cache(config.cache_dir)
    questions = load_questions("data/questions.json")

    qid = st.selectbox("Question", [q.id for q in questions])
    q = next(x for x in questions if x.id == qid)
    module = config.modules[0]["name"]
    guide = get_evaluator(module).guide

    gen_key = make_key("generate", config.model.name,
                       question=q.question, structure=q.structure)
    response = cache.get(gen_key)

    st.title("Human Scoring Dashboard")
    st.caption(f"Question `{qid}` — module `{module}`. Rubric: {guide}")

    if response is None:
        st.warning("No cached response. Run: "
                   f"python run.py score --question-id {qid}")
        return

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Question")
            st.write(q.question)
            st.subheader("Required structure")
            st.text(q.structure)
    with right:
        with st.container(border=True):
            st.subheader("Reference answer")
            st.caption("Benchmark, not ground truth.")
            st.write(q.reference_answer)

    st.subheader("Response to evaluate")
    with st.container(border=True):
        st.markdown(response)

    st.subheader(f"Your score: {module}")
    with st.container(border=True):
        st.caption(f"Score against: {guide}")
        with st.form("score_form"):
            score = st.slider("Score (0-100)", 0, 100, 50)
            comment = st.text_area("Comment (optional)")
            submitted = st.form_submit_button("Submit")

    if submitted:
        save_human_score(
            HumanScore(question_id=qid, module=module, scorer=DEFAULT_SCORER,
                       score=int(score), comment=comment),
            HUMAN_SCORES_PATH)
        st.success(f"Saved your score: {score}/100")

        ai = _ai_result(q, response, config, cache)
        st.subheader("Comparison")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Your score", f"{score}/100")
        with c2:
            if ai is not None and ai.parse_ok and ai.score is not None:
                st.metric(f"AI score (n={len(ai.nuggets)})", f"{ai.score}/100")
            else:
                st.metric("AI score", "—")
        if ai is None:
            st.error("AI could not be scored — no comparison")
        elif not ai.parse_ok:
            st.error(score_label(ai))
        else:
            st.dataframe(fact_rows(ai), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()