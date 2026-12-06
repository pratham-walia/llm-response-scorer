"""Manual diagnostic: RAM, model size, one real call's latency. Not run in pytest."""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

try:
    import psutil  # optional; used only if installed
except ImportError:  # pragma: no cover
    psutil = None


@dataclass(frozen=True)
class ProbeResult:
    total_ram_gb: float | None
    available_ram_gb: float | None
    model_disk_gb: float | None
    call_seconds: float | None


def _ram() -> tuple[float | None, float | None]:
    if psutil is None:
        return None, None
    vm = psutil.virtual_memory()
    return round(vm.total / 1e9, 2), round(vm.available / 1e9, 2)


def _model_disk_gb(base_url: str, model: str) -> float | None:
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=5)
        r.raise_for_status()
        for m in r.json().get("models", []):
            if m.get("name") == model:
                return round(m.get("size", 0) / 1e9, 2)
    except (requests.RequestException, ValueError):
        return None
    return None


def run_probe(base_url: str, model: str, do_call: bool = True) -> ProbeResult:
    total, avail = _ram()
    disk = _model_disk_gb(base_url, model)
    secs = None
    if do_call:
        t0 = time.perf_counter()
        try:
            requests.post(
                f"{base_url}/api/generate",
                json={"model": model, "prompt": "Say OK.", "stream": False,
                      "options": {"num_predict": 8}},
                timeout=120,
            ).raise_for_status()
        except requests.RequestException:
            secs = None
        else:
            secs = round(time.perf_counter() - t0, 2)
    return ProbeResult(total, avail, disk, secs)