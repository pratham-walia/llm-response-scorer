from src.cache import Cache, make_key


def test_key_stable_and_input_sensitive():
    a = make_key("gen", "m", q="x", s="y")
    b = make_key("gen", "m", q="x", s="y")
    c = make_key("gen", "m", q="x", s="z")
    assert a == b
    assert a != c


def test_get_or_compute_caches(tmp_path):
    cache = Cache(tmp_path)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        return "value"

    assert cache.get_or_compute("k", fn) == "value"
    assert cache.get_or_compute("k", fn) == "value"
    assert calls["n"] == 1


def test_corrupt_entry_recomputes(tmp_path):
    cache = Cache(tmp_path)
    (tmp_path / "k.json").write_text("{not json", encoding="utf-8")
    assert cache.get_or_compute("k", lambda: "fresh") == "fresh"