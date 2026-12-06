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
| seed_q1 | fact_correctness | 100 | 50 | 50 | 4 |

1 question, 1 scorer, 1 model. A worked example, not a result. The AI was 50 points more generous than the human. With n=4 facts, the AI 100 means 4 of 4 extracted facts supported, not that the answer is correct. The gap may be extraction as much as verification.

## Pre-registration log

- Score scale: 0-100 per module. Weights sum to 100. /1000 composite only shown with 2+ modules.
- Fact-correctness: FActScore binary support, precision not recall.
- Agreement: mean absolute difference. No Cohens kappa (needs 2+ raters).
- AI score hidden from the human until submit.
- Hardware fit: llama3.2:1b, max_tokens 512, timeout 300s, from measured probe (8.3 GB RAM, 33s trivial call).
- Per-fact verification after batched verify failed to count reliably on a 1B model.
- Parse failure: whole module marked parse_ok=False, no score. No silent default.

## Limitations

- Single scorer, single question, single model. Agreement is illustrative.
- Precision, not recall.
- Small n per score (4 facts on a 2400-char answer). Every score shows n.
- 1B judge mislabels some claims and extracts opinions as facts.
- Reference answer is a benchmark, not ground truth.
- Stage 1 and 2 use the same model - known circularity.
- seed_q2 attempted and failed (unparseable per-fact verify). Removed from the shipped question set, not reported as a score. Planned fix: per-fact retry with explicit unknown status.

## What would make this conclusive

20+ questions, a second human scorer (inter-rater ceiling), and more than one model. The harness supports all three; the data does not include them.
