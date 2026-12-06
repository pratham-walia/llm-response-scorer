import json

import pytest

import run


@pytest.fixture
def project(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("""
model:
  name: "fake-model"
  timeout_s: 5
  max_tokens: 64
cache:
  dir: "data/cache"
modules:
  - name: fact_correctness
    weight: 100
""", encoding="utf-8")
    qs = tmp_path / "questions.json"
    qs.write_text(json.dumps([{
        "id": "q1", "question": "Q", "structure": "S", "reference_answer": "R",
    }]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return cfg, qs


class _Client:
    def __init__(self, supported):
        self.supported = list(supported)

    def generate(self, system, prompt, max_tokens, timeout):
        if "Extract the atomic factual claims" in prompt:
            return json.dumps([f"f{i}" for i in range(len(self.supported))])
        if "FACT:" in prompt:
            return json.dumps({"supported": self.supported.pop(0)})
        return "GENERATED RESPONSE"


def test_doctor_reports_unreachable(project, monkeypatch, capsys):
    cfg, _ = project
    monkeypatch.setattr(run, "check_ollama", lambda base: (False, []))
    monkeypatch.setattr(run, "run_probe",
                        lambda base, model, do_call=True: type("P", (), {
                            "total_ram_gb": 8.0, "available_ram_gb": 1.0,
                            "model_disk_gb": 1.3, "call_seconds": None})())
    rc = run.main(["--config", str(cfg), "doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Ollama is not reachable" in out
    assert "Only 1.0 GB RAM" in out


def test_score_errors_when_unreachable(project, monkeypatch, capsys):
    cfg, qs = project
    monkeypatch.setattr(run, "check_ollama", lambda base: (False, []))
    rc = run.main(["--config", str(cfg), "score",
                   "--question-id", "q1", "--questions-path", str(qs)])
    assert rc == 0
    assert "not reachable" in capsys.readouterr().err


def test_score_runs_end_to_end(project, monkeypatch, capsys):
    cfg, qs = project
    monkeypatch.setattr(run, "check_ollama", lambda base: (True, ["fake-model"]))
    monkeypatch.setattr(run, "OllamaClient",
                        lambda *a, **k: _Client([True, False]))
    rc = run.main(["--config", str(cfg), "score",
                   "--question-id", "q1", "--questions-path", str(qs)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "fact_correctness" in out
    assert "50" in out


def test_show_prints_cached_result(project, monkeypatch, capsys):
    cfg, qs = project
    monkeypatch.setattr(run, "check_ollama", lambda base: (True, ["fake-model"]))
    monkeypatch.setattr(run, "OllamaClient",
                        lambda *a, **k: _Client([True]))
    run.main(["--config", str(cfg), "score",
              "--question-id", "q1", "--questions-path", str(qs)])
    capsys.readouterr()
    rc = run.main(["--config", str(cfg), "show",
                   "--question-id", "q1", "--questions-path", str(qs)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "supported" in out


def test_show_missing_generation(project, monkeypatch, capsys):
    cfg, qs = project
    monkeypatch.setattr(run, "check_ollama", lambda base: (True, ["fake-model"]))
    monkeypatch.setattr(run, "OllamaClient",
                        lambda *a, **k: _Client([True]))
    rc = run.main(["--config", str(cfg), "show",
                   "--question-id", "q1", "--questions-path", str(qs)])
    assert rc == 0
    assert "No cached response" in capsys.readouterr().err