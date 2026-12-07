# LLM Response Scorer

Human-in-the-loop eval harness: a small local LLM judge scores responses, a human scores the same, and the repo measures their agreement.

**Thesis:** with a good reference answer and a precise rubric, a cheap local model can approximate a human score usefully. The deliverable is the measured agreement, including failures.

## Pipeline

1. Generate - a model answers a hard structured question.
2. AI score - per-metric evaluators score against a reference. Fact-correctness uses FActScore: extract atomic facts, verify each as supported/not against the reference. Score = 100 * supported / total, computed in code, never trusted from the model.
3. Human score - a Streamlit dashboard, AI score hidden until the human submits (anti-anchoring).
4. Report - AI vs human mean absolute difference, per-question comparison, fact-status breakdown.

## Run

Requires Ollama with a model pulled (default llama3.2:1b in configs/config.yaml).

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py doctor
python run.py score --question-id seed_q1
python run.py show --question-id seed_q1
python -m streamlit run src/app_streamlit.py
python run.py report
python -m streamlit run src/app_report.py
pytest -q
```

## Results (pilot, illustrative only)

| question | module | AI | human | gap | n |
|---|---|---|---|---|---|
| seed_q1 | fact_correctness | 100 | 90 | 10 | 10 |

## Model Comparison
(A = quen2.6, B = chatgpt2.0)

| Prompt | Model A score | Model B score | Winner | Rubric dimensions |
|--------|--------------|--------------|--------|-------------------|
| "Explain RAG" | 8.2 | 7.4 | A | accuracy, concision, clarity |
| "Write a SQL join" | 6.9 | 8.8 | B | correctness, efficiency |
| "Summarize this doc" | 9.1 | 9.0 | A | faithfulness, brevity |
