import pytest

from src.config import ConfigError, load_config


def _write(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_loads_valid_config(tmp_path):
    p = _write(tmp_path, """
model:
  name: "m"
  timeout_s: 10
  max_tokens: 100
cache:
  dir: "data/cache"
modules: []
""")
    c = load_config(p)
    assert c.model.name == "m"
    assert c.model.timeout_s == 10
    assert c.modules == []


def test_missing_model_key_errors(tmp_path):
    p = _write(tmp_path, "cache:\n  dir: d\n")
    with pytest.raises(ConfigError, match="model"):
        load_config(p)


def test_missing_required_field_errors(tmp_path):
    p = _write(tmp_path, """
model:
  name: "m"
cache:
  dir: d
""")
    with pytest.raises(ConfigError, match="timeout_s"):
        load_config(p)


def test_missing_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")