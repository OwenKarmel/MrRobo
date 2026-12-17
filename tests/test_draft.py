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
    assert list(completions(tmp_path, ("step019/", "step020/"))) == seqs
    assert list(completions(tmp_path, ("step02", "step020/"))) == seqs
    assert not list(completions(tmp_path, ("step019/", "step021/")))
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


@pytest.mark.parametrize("backend", ["table", "table_local"])
def test_table_needs_a_path(backend):
    with pytest.raises(ValueError, match="prompt_lookup_table"):
        SamplingConfig(prompt_lookup_tokens=2, prompt_lookup_backend=backend)


def test_gpu_table_preserves_batch_mapping_and_resolves_collisions(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from mrrobo.proxy.draft_lookup import DraftLookup

    # With these six entries there are 32 buckets. The one-token suffixes
    # 4 and 36 collide but require different proposals. A longer key can
    # match the same tail. No lookup may see a token past the current end.
    proposer = load_proposer(tmp_path, [(4, 1), (36, 2), (2, 4, 3), (3, 5), (5, 6), (6, 8)])
    lookup = DraftLookup(proposer, "cuda")
    assert lookup.capacity >= 2
    rng = np.random.default_rng(561)
    for _ in range(16):
        ids = np.tile([36, 2, 4, 3, 5, 6, 4, 36], (128, 1)).astype(np.int32)
        ids[rng.random(ids.shape) < 0.3] = 29
        order = rng.permutation(len(ids))[:101]
        lengths = rng.integers(0, 9, size=len(ids), dtype=np.int32)
        active = rng.integers(0, 5, size=len(order), dtype=np.int32)
        previous = rng.integers(0, 64, size=len(ids), dtype=np.int64)
        output = torch.empty((len(order), proposer.k), device="cuda", dtype=torch.int32)
        lookup.fill(*(torch.as_tensor(x, device="cuda") for x in (ids, lengths, active, order, previous)), output)
        expected = []
        for i, row in enumerate(order):
            end = int(lengths[row])
            history = ids[row, max(0, end - proposer.window) : end]
            proposal = proposer._draft(history, min(proposer.k, proposer.limit - end)) if active[i] else []
            expected.append(proposal + [previous[row]] * (proposer.k - len(proposal)))
        np.testing.assert_array_equal(output.cpu().numpy(), expected)


def test_gpu_recent_matches_are_request_local_and_bounded(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from mrrobo.proxy.draft_lookup import DraftLookup

    proposer = load_proposer(tmp_path, [(4, 5), (5, 6), (6, 7), (7, 8)])
    proposer.limit = 24
    lookup = DraftLookup(proposer, "cuda", local=True)
    ids = np.zeros((7, proposer.limit), dtype=np.int32)
    history = [1, 2, 3, 4, 8, 9, 10, 11, 1, 2, 3, 4, 20, 21, 22, 23, 1, 2, 3, 4]
    ids[:, :20] = history
    ids[1, 12] = 64
    ids[2, 13] = -1
    ids[3, 8] = 50
    ids[4, 18:22] = [1, 2, 3, 4]
    lengths = [20, 20, 20, 20, 22, 20, 4]
    previous = [4] * len(lengths)
    order = [5, 1, 3, 2, 4, 0, 6]
    active = [0, 1, 1, 1, 1, 1, 1]
    output = torch.empty((len(order), proposer.k), device="cuda", dtype=torch.int32)
    lookup.fill(*(torch.as_tensor(x, device="cuda") for x in (ids, lengths, active, order, previous)), output)
    assert output.tolist() == [
        [4] * 4, [5, 6, 7, 8], [8, 9, 10, 11], [5, 6, 7, 8],
        [20, 21, 4, 4], [20, 21, 22, 23], [5, 6, 7, 8],
    ]
