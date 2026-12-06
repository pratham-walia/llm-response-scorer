# LLM Response Scorer

A human-in-the-loop eval harness that measures how well a small local LLM
judge agrees with a human scorer on the same rubric.

**Thesis:** given a well-authored reference answer and a precise per-metric
definition, a cheap local model can approximate a human score closely enough
to be useful. The deliverable is the *measured agreement*, including where it
fails — not a fabricated win.

## Pipeline (4 stages)

1. **Generate** — a model under test answers a hard, structured question.
2. **AI score** — per-metric `Evaluator` agents score the response against a
   reference answer. Fact-correctness uses a FActScore-style approach:
   extract atomic facts, then verify each as supported / not supported against
   the reference. The module score is computed in code as
   `100 * supported / total`, never trusted from the model's self-report.
3. **Human score** — a Streamlit dashboard lets a human score the same
   response on the same rubric. The AI score is **hidden until the human
   submits**, so the human is not anchored.
4. **Report** — agreement between AI and human (mean absolute difference),
   plus a per-question comparison and fact-status breakdown.

## How to run

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py doctor              # hardware + Ollama status
python run.py score --question-id seed_q1
python run.py show  --question-id seed_q1
python -m streamlit run src/app_streamlit.py   # stage 3: human scoring
python run.py report                            # stage 4: agreement (CLI)
python -m streamlit run src/app_report.py       # stage 4 dashboard
pytest -q
