from mrrobo.embodiments.embodiment import cached_layouts, layout_key


def test_layouts_are_solved_once_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setenv("MRROBO_LAYOUT_CACHE", str(tmp_path))
    solves = []
    solve = lambda: solves.append(1) or [{"positions": {"a": [0.1, 0.2, 0.3]}}]  # noqa: E731
    first = cached_layouts("t-0", solve)
    assert cached_layouts("t-0", solve) == first and len(solves) == 1
    assert layout_key(["a", 1]) == layout_key(["a", 1]) != layout_key(["a", 2])
