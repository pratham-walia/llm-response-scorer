from src.system_probe import ProbeResult, _ram


def test_probe_result_fields():
    r = ProbeResult(16.0, 8.0, 0.7, 3.5)
    assert r.total_ram_gb == 16.0
    assert r.call_seconds == 3.5


def test_ram_returns_tuple_or_none():
    total, avail = _ram()
    assert (total is None) == (avail is None)