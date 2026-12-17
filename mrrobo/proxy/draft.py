"""CPU reference and preprocessing for deterministic tool-call drafts.

Only the verifier's sampled token IDs and log probabilities reach the GRPO
episode store. A draft hit never causes the proxy to replay a cached answer.
"""

from __future__ import annotations

import json
from pathlib import Path


def check_table(path: Path, model: str, revision: str) -> None:
    with path.open() as f:
        header = json.loads(f.readline())
    if header.get("model") != model or header.get("revision") != revision:
        raise ValueError(f"Draft table {path} is for a different model or revision")


class ToolCallProposer:
    """Greedy longest suffix lookup. Return fewer drafts when no continuation is known."""

    def __init__(self, vllm_config):
        self.k = vllm_config.speculative_config.num_speculative_tokens
        self.limit = vllm_config.model_config.max_model_len
        self.vocab = vllm_config.model_config.get_vocab_size()
        path = Path(vllm_config.additional_config["mrrobo_lookup_table"])
        self.table = {}
        with path.open() as f:
            header = json.loads(f.readline())
            self.window = header["window"]
            if not 1 <= self.window <= 64:
                raise ValueError("Unsupported draft window")
            for line in f:
                ids = json.loads(line)
                if (
                    not isinstance(ids, list)
                    or not 2 <= len(ids) <= self.window + 1
                    or any(type(i) is not int or not 0 <= i < self.vocab for i in ids)
                ):
                    raise ValueError("Invalid draft entry")
                self.table[tuple(ids[:-1])] = ids[-1]
        if not self.table or len(self.table) != header["entries"]:
            raise ValueError("Empty, duplicate or missing draft entries")

    def _draft(self, context, n):
        history = tuple(context.tolist())
        out = []
        for _ in range(n):
            for i in range(len(history)):
                token = self.table.get(history[i:])
                if token is not None:
                    out.append(token)
                    history = (*history, token)[-self.window :]
                    break
            else:
                break
        return out

    def propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, **kwargs):
        """vLLM supplies CPU token buffers including newly verified tokens."""
        drafts = []
        for i, sampled in enumerate(sampled_token_ids):
            end = int(num_tokens_no_spec[i])
            n = min(self.k, self.limit - end)
            if not sampled or end < 1 or n < 1:
                drafts.append([])
                continue
            context = token_ids_cpu[i, max(0, end - self.window) : end]
            drafts.append(self._draft(context, n))
        return drafts
