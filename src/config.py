"""Load and validate project config from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    name: str
    timeout_s: int
    max_tokens: int


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    cache_dir: Path
    modules: list[dict[str, Any]] = field(default_factory=list)


class ConfigError(ValueError):
    """Raised when config is missing required keys or malformed."""


def _require(d: dict, key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"Missing required key '{key}' in {where}")
    return d[key]


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Config file not found: {p}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("Top-level config must be a mapping")

    model_raw = _require(raw, "model", "config")
    if not isinstance(model_raw, dict):
        raise ConfigError("'model' must be a mapping")

    model = ModelConfig(
        name=_require(model_raw, "name", "model"),
        timeout_s=int(_require(model_raw, "timeout_s", "model")),
        max_tokens=int(_require(model_raw, "max_tokens", "model")),
    )

    cache_raw = _require(raw, "cache", "config")
    if not isinstance(cache_raw, dict):
        raise ConfigError("'cache' must be a mapping")
    cache_dir = Path(_require(cache_raw, "dir", "cache"))

    modules = raw.get("modules", [])
    if not isinstance(modules, list):
        raise ConfigError("'modules' must be a list")

    return Config(model=model, cache_dir=cache_dir, modules=modules)