import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.build_draft_table import completions, fit
from mrrobo.config import SamplingConfig
from mrrobo.proxy.draft import ToolCallProposer, check_table


def load_proposer(tmp_path, entries):
    path = tmp_path / "table.jsonl"
    header = {"window": 3, "entries": len(entries), "model": "model", "revision": "rev"}
    path.write_text("\n".join(map(json.dumps, [header, *entries])))
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
        model_config=SimpleNamespace(get_vocab_size=lambda: 64, max_model_len=8),
        additional_config={"mrrobo_lookup_table": str(path)},
    )
    return ToolCallProposer(config)


def test_only_sampled_completions_are_counted(tmp_path):
    root = tmp_path / "episodes" / "a"
    root.mkdir(parents=True)
    meta = {"key": "step020/a", "turns": [{"prompt_len": n, "sampled": 3} for n in [2, 6, 10]]}
    (root / "episode.json").write_text(json.dumps(meta))
    np.savez(
        root / "tokens.npz",
        token_ids=[30, 15, 1, 2, 3, 40, 1, 2, 3, 41, 1, 2, 7],
        loss_mask=[0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0],
    )
    assert not list(completions(tmp_path, "other/"))
    seqs = list(completions(tmp_path, "step020/"))
    assert seqs == [[1, 2, 3]] * 2
    assert set(fit(seqs, 3, 2)) == {(1, 2), (2, 3), (1, 2, 3)}
    assert not fit(seqs, 3, 3)


def test_longest_suffix_ignores_padded_tokens_and_finished_requests(tmp_path):
    p = load_proposer(tmp_path, [(4, 1), (2, 4, 3), (3, 5), (5, 6), (6, 8), (8, 1)])
    ids = np.tile([1, 2, 4, 3, 5, 6, 8, 1], (6, 1))
    measured = p.propose([[4], [3], [5], [1], [], [1]], [3, 4, 5, 8, 6, 1], ids)
    assert measured == [[3, 5, 6, 8], [5, 6, 8, 1], [6, 8, 1], [], [], []]
    assert ids[0].tolist() == [1, 2, 4, 3, 5, 6, 8, 1]
    check_table(tmp_path / "table.jsonl", "model", "rev")
    with pytest.raises(ValueError, match="different model"):
        check_table(tmp_path / "table.jsonl", "other", "rev")


@pytest.mark.parametrize("entries", [[], [(1, 3), (1, 2)], [(3, -1)], [(2, 64)], [(1, True)], [(1,)]])
def test_reject_damaged_or_mismatched_tables(tmp_path, entries):
    with pytest.raises(ValueError, match="draft"):
        load_proposer(tmp_path, entries)


def test_table_needs_a_path():
    with pytest.raises(ValueError, match="prompt_lookup_table"):
        SamplingConfig(prompt_lookup_tokens=2, prompt_lookup_backend="table")
