"""Worker hook for the vLLM 0.32 V2 GPU n-gram speculator.

Only the proposed token IDs change. The existing scheduler, verifier, target
log probabilities, prefix state and sleep lifecycle remain under vLLM.
"""

from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator
from vllm.v1.worker.gpu_worker import Worker

from mrrobo.proxy.draft import ToolCallProposer
from mrrobo.proxy.draft_lookup import DraftLookup


class _TableSpeculator(NgramGPUSpeculator):
    def __init__(self, config, device, states):
        super().__init__(config, device, states)
        local = config.additional_config.get("mrrobo_local_drafts", False)
        self.lookup = DraftLookup(ToolCallProposer(config), device, local=local)

    def propose(
        self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
        num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
        dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
        is_profile=False, num_speculative_tokens=None,
    ):
        out = self.drafts[:input_batch.num_reqs]
        if not dummy_run:
            self.lookup.fill(
                self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu,
                num_sampled, input_batch.idx_mapping, last_sampled.view(-1), out,
            )
        return out


class DraftWorker(Worker):
    def _make_model_runner(self):
        runner = super()._make_model_runner()
        if not self.use_v2_model_runner or not isinstance(runner.speculator, NgramGPUSpeculator):
            raise RuntimeError("Table drafting requires the vLLM V2 n-gram GPU runner")
        runner.speculator = _TableSpeculator(self.vllm_config, self.device, runner.req_states)
        return runner
