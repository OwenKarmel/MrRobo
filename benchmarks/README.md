# Parallel DROID GRPO

Use the usual learner and Arena environments. Run from this checkout with
`$LEARNER` and `$WORKER` set to their Python interpreters. Set `ARENA_ROOT`,
configure `workers.worker_python` and make the matching `isaac_sim_accelerator`
package visible to workers. For a native solver set `ISAAC_ACCELERATOR_DIR`
to the build for the worker GPU. Use a shared layout cache per Arena, asset
and task revision. The example assumes GPU 0 for the policy and GPU 1 for Kit.

The tested learner uses Python 3.12, vLLM 0.32.0+cu129, PyTorch 2.13.0+cu129,
Triton 3.7.1, Transformers 5.19.0 and PEFT 0.22.0. The project's general
`local` extra pins vLLM 0.34.0. Use the tested environment for these
results. The table proposer uses internal V2 interfaces. After any version
change, test the proposer and a full sampling, sleep and adapter reset
cycle, then rescore the saved responses before training.

## Collect rollouts

Each process owns one Kit instance. An eight-lane worker takes a full group
with the same task and seed. Each lane gets independent policy replies.
It waits at the current step while its peers request images or plan actions.
Ended lanes stay unused until the next group. Teachers and the Harbor evaluation
path remain scalar.

Set `ADAPTER` to the published step-20 PEFT directory. Give each run a fresh
output directory.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MRROBO_LAYOUT_CACHE="$PWD/runs/layouts"
export PYTORCH_ALLOC_CONF=expandable_segments:True
"$LEARNER" benchmarks/grpo_rollouts.py --out runs/baseline --adapter "$ADAPTER" \
    --workers 3 --lanes 1
"$LEARNER" benchmarks/grpo_rollouts.py --out runs/grouped --adapter "$ADAPTER" \
    --workers 3 --lanes 8 --backend batched --memory 0.92 \
    --lookup-backend ngram_gpu --lookup 5 --host-kv 32 --worker-python "$WORKER"
"$LEARNER" benchmarks/score_policy.py runs/grouped --max-logprob-gap 8
```

The benchmark defaults to banana in bowl, bowl in bin and clutter pumpkin
with seed 100. It times startup separately. Report construction and layout
cache conditions. Compare scored attempts, useful controls, calls and sampled
tokens per second. For fixed work, replay the same actions as described below.

### Sharing a simulator GPU

On a dedicated Linux workstation, add `--sim-mps` to either rollout collection
or continuation to run the Isaac processes through NVIDIA Multi-Process Service.
This requires `nvidia-smi` and `nvidia-cuda-mps-control` on PATH and full GPUs
in PCI order. Each active simulation GPU gets a private controller and socket
directory. Only simulator clients receive its environment. The controller
persists across worker restarts and closes when the pool stops. Its logs are
under `workers/mps-g*/`. The option leaves the device compute mode unchanged.
Use `--no-sim-mps` for an unshared comparison or a machine without MPS.
Check the controller log for attached workers. Compare a full rollout wave,
including policy waits and resets. A single process gets little benefit.

For the tested eight-clone RoboLab DROID scenes, `--compact-pairs` reduces
the PhysX GPU found/lost aggregate pair buffer to 1,048,576 entries. This
saves about 1 GiB per Kit worker here. The rigid contact and patch capacities,
solver settings and collision filters stay unchanged. Use this only after
replaying every supported scene. Pass `--compact-pairs` to the rollout side
of the replay and leave the stock reference unchanged. A buffer overflow
can drop interactions. The worker pool checks for the pinned PhysX aggregate
overflow diagnostic before accepting a wave. Also inspect each replay log
and disable this option for larger scenes or after changing assets. The
ordinary default keeps Isaac Lab's own memory settings.

## Continue GRPO

`continue_grpo.py` creates an equal-weight plan for the DROID training
split. It starts from step 20 with fresh AdamW state in a new run directory.
To preserve an existing curriculum, keep its schedule and optimizer and edit
the rollout settings in its own config. The helper selects four eight-lane
workers. Once rollouts drain it uses both GPUs to accumulate gradients. The
primary clips once after summing both gradients with one global loss denominator.
Allow host memory for KV offload, activations and the model during phase changes.

With the Qwen3.5-4B hybrid cache on vLLM 0.32, `--host-kv 32` keeps 32 GiB
for prefix blocks on the host. In a continuation, sampler benchmark or
rollout benchmark, `--kv-prefix-tokens 64` additionally selects the simple
CPU connector. It lets the GPU and host caches match 64-token boundaries
inside 576-token attention blocks. The interval must divide the installed
runner's cache blocks. Use `--kv-prefix-tokens 0` on continuation to return to
full blocks. Keep requests isolated by episode and adapter.
Compare consecutive live turns as well as fixed prompts before selecting
the interval. In a 32-lane DROID run the partial cache missed complete
prefixes more often and reduced online throughput. Full blocks are the
recommended starting point.

`--image-profile-px 256` asks vLLM to profile memory with a 256 × 256
dummy image. Use this only for a run with fixed square camera frames. The
sampler keeps the original image count limit and checks every supplied
image against the fixed size before generation. It never resizes an image.
For varied sizes omit the flag, or use `--image-profile-px 0` on a
continuation to restore dynamic profiling. Check actual memory use during
the largest prompt batch as well as startup.

For the Qwen3.5-4B DROID recipe, `--image-encoder-graphs` in combination
with `--image-profile-px 256` captures nine CUDA graphs for batches of
vision tokens. Each 256-pixel frame uses 64 tokens. This affects how vLLM
encodes uncached frames and adds startup and GPU memory cost. Compare full
rollouts as well as the warm replay before choosing it. To resume with
dynamic frames, pass `--no-image-encoder-graphs --image-profile-px 0`.

Run `benchmarks/sampler_replay.py --cycle` with the same model, cache and
draft settings to check the transition to training. A pending copy can keep
a block in use when a request finishes. The sampler retries the joint
device and host reset for up to two seconds, then stops before training if
either cache cannot be cleared. Check the first request with the new adapter
and compare log probabilities independently with `benchmarks/score_policy.py`.

On the 4B CUDA learner, pass `--fused-delta-inputs` to `continue_grpo.py` to
combine the FP32 normalization, padding and beta products in one Triton
kernel. On Ada it also applies the shared causal decay to the system and
attention matrices, recomputing that factor in backward. This requires a
single BF16 sequence of up to 32,768 tokens with 32
value heads of width 128. Run `python -m pytest tests/test_delta_inputs.py`
on the intended GPU before using it. The tests compare the complete scan,
final state and gradients at zero tolerance. `--no-fused-delta-inputs`
keeps the PyTorch input operations for comparison.

`--fused-delta-carry` uses one CUDA program per head and column tile to
advance the FP32 state through all chunks in order. The reverse scan walks
the same chunks backwards. The triangular solves, batched readouts and
gradient reductions stay in PyTorch. This optional path requires
`train.torch_delta_scan` and specializes the 32-head, 128-wide layout on Ada.
Other layouts use the regular loop. `tests/test_delta_carry.py` checks
the final state, readout and all input gradients at zero tolerance.

With unit-scale FP32 rank-32 adapters, `--fused-lora-output` combines the
second LoRA matrix product with the BF16 projection write. The product
accumulates in FP32 before adding the base projection. Unsupported dimensions
or module hooks keep their regular PyTorch projection. Check both outputs
and gradients with `python -m pytest tests/test_lora_output.py` on the target
GPU before enabling it. Use `--no-fused-lora-output` to switch back.

On Ada (SM 8.9), `--fused-qwen-layers` combines frozen BF16 RMSNorm for
the hidden states and the 256-wide attention heads,
gated RMSNorm, the four-tap depthwise convolution with its SiLU and
the SiLU product between the trainable MLP projections. For at most 4,096
sampled positions with the frozen 4B vocabulary head, it also reuses up to
2 GiB of BF16 logits in backward. Both paths use the same chunked FP32
log-normalizers. Check `tests/test_frozen_head.py` on the learner GPU.
These kernels target single Qwen3.5-4B training episodes. They preserve
intermediate BF16 rounding and compute first-order input gradients. Other
architectures, trainable weights and unsupported layouts use the original
layers. Run `python -m pytest tests/test_qwen_layers.py` on the learner
to check outputs and gradients against the installed Transformers and
PyTorch versions. The feature is off by default.

The continuation recipe offloads large activation checkpoints to pinned
memory. To use free learner memory, set `--offload-after-tokens N`. Both
learners keep checkpoints on the GPU for sequences of at most `N` tokens,
including all prompt and image tokens. Longer sequences keep the host path.
Size the threshold with the optimizer and sleeping sampler resident. Use
`--offload-after-tokens 0` to return to the original host policy.

```sh
run="$PWD/runs/continuation"
cfg=$("$LEARNER" benchmarks/continue_grpo.py "$run" --init-adapter "$ADAPTER" \
    --until 21 --backend batched --longest-first --host-kv 32 --max-logprob-gap 8 \
    --worker-python "$WORKER" | tail -1)
"$WORKER" benchmarks/prepare_layouts.py "$cfg" --construction-width 8 --include-spares
"$LEARNER" -m mrrobo.cli droid grpo "$cfg"
"$LEARNER" benchmarks/audit_grpo.py "$cfg"
```

The previous round's completions can supply speculative tool-call drafts.
The table backend uses the V2 GPU n-gram worker interface in vLLM 0.32.
It fails during startup if the corresponding GPU runner is unavailable.
vLLM verifies them with the active adapter. Only the verifier's sampled tokens
and log probabilities are saved. `step020/` identifies the policy that collected
the batch for update 21. Use `--ngram-gpu` for local prompt lookup or `--lookup 0`
to disable drafting.

To rebuild a table from a fixed pool of earlier batches, repeat the
`--prefix` argument with the complete episode prefix for each, for
example `--prefix step020/ --prefix step021/`. Each completion counts
once. A broad prefix can accidentally include later training rounds.

To combine the table with repeated arguments from the same request, use
`--table-local "$run/draft.jsonl"` in the continuation command or
`--lookup-backend table_local --table "$run/draft.jsonl"` in a replay.
The GPU searches for suffixes of 4 to 16 tokens up to 4,096 positions
back. A local suffix within two tokens of the table match takes priority.
The entire proposed span must already exist in the current request.
The same target policy verifies both sources of drafts.

```sh
"$LEARNER" benchmarks/build_draft_table.py "$run" --prefix step020/ --out "$run/draft.jsonl"
cfg=$("$LEARNER" benchmarks/continue_grpo.py "$run" --until 22 \
    --table "$run/draft.jsonl" --lookup 10 --sim-mps \
    --fused-delta-inputs --fused-delta-carry --fused-lora-output --fused-lora-input \
    --fused-qwen-layers | tail -1)
"$LEARNER" -m mrrobo.cli droid grpo "$cfg"
"$LEARNER" benchmarks/audit_grpo.py "$cfg"
```

The two LoRA switches require in-place adapters. On long rank-32 BF16
projections, the input path shares FP32 casts of identical unmodified inputs
and rounds the input gradient directly to BF16. The output path writes the
sum of the base and the FP32 adapter result into the base buffer.
Both retain full FP32 products for trainable weights.

Resuming keeps the schedule, spare cursor, latest updated adapter and optimizer
state. `--until` is the inclusive checkpoint number. Reuse the generated YAML
to launch an already prepared step.

On-policy checks compare the saved log probabilities with a fresh full-context
learner pass. A mean ratio near one can hide a few corrupt predictions. The
example uses an absolute per-token log ratio limit of 8 as a gross error check.
Choose a bound after measuring normal variation on the intended backend. If a
token violates it, either learner aborts the whole step before the optimizer
runs. The check leaves rewards, advantages and the CISPO clip unchanged.

## Compare motion and grading

Arena makes a temporary placement draw before applying the seeded reset.
Reusing that original draw controls first-contact history. It is keyed by
task and width, separately from seeded layout blocks. Use a fresh cache for
the capture. Pair runs on the same device with the same clone count. Changing
world-space clone origins can change contact history even under stock PhysX.

```bash
export MRROBO_LAYOUT_CACHE="$PWD/runs/replay-layouts"
"$WORKER" benchmarks/droid_replay.py record --out runs/commands --seeds 125
args=(--input runs/commands --width 8 --seeds 125 --tail 25 --substeps)
"$WORKER" benchmarks/droid_replay.py stock "${args[@]}" --capture-construction --out runs/stock
"$WORKER" benchmarks/droid_replay.py stock "${args[@]}" --replay-construction --out runs/repeat
ISAAC_PHYSX_BACKEND=batched EHSBENCH_PREFILL_LAYOUTS=0 \
    "$WORKER" -m isaac_sim_accelerator "$WORKER" -m isaac_sim_accelerator.lab \
    benchmarks/droid_replay.py rollout "${args[@]}" --check-control --out runs/fast
"$LEARNER" benchmarks/compare_replays.py runs/stock runs/repeat --out runs/repeat.jsonl --exact
"$LEARNER" benchmarks/compare_replays.py runs/stock runs/fast --out runs/fast.jsonl --exact
```

For an independent byte comparison of runs at the same width, hash the raw
120 Hz motion arrays, input actions and grading events. File names must
match. The hashes include signed zeros, the signs of quaternions and the
last tick before each lane resets. Supply multiple directories for distinct
parts of one suite. Continue to use `compare_replays.py` for force sensors,
contact thresholds, pixel differences and numerical error measurements.
The comparator reports the timestamps of low-variance images from both
runs in `flat_frames`. It still exits with an error when either camera
stream contains these images, even if both recordings went dark together.
The other measurements remain available in the JSONL report.

```sh
"$LEARNER" benchmarks/hash_replays.py runs/stock > runs/stock-hashes.json
"$LEARNER" benchmarks/hash_replays.py runs/fast > runs/fast-hashes.json
diff -u runs/stock-hashes.json runs/fast-hashes.json
```

Use the same `--tasks` list for record and replay. `--check-control` compares IK
joint targets at each substep and reapplies the original command. Omit it to
time the optimized controller independently. `--substeps` adds synchronous
reads at 120 Hz. Each lane stops comparison at the first terminal action before
auto-reset replaces its pose. Grader flags and progress include that action.

Exact comparison exits nonzero on any force difference by default. For a
repeatability study set `--force-atol` in newtons and `--force-rtol` as a
fraction of the stock vector magnitude on both comparisons. These affect only
the force test. Any change across the 0.01 N contact threshold still fails the
check. `force_120hz` counts unique substep samples. Camera checks detect missing,
blank or frozen streams and report pixel differences separately from motion.

### Time one robot with the usual cameras

Use a separate, fresh cache for this test. Choose one free GPU for both
runs and use the matching accelerator package. These commands measure
the regular Gym control path with the wrist and external cameras enabled.
The `stock` replay mode selects that control path. The launcher determines
which solver runs. No DROID policy, MPS pool or draft table is needed.

```bash
export MRROBO_LAYOUT_CACHE="$PWD/runs/single-layouts"
tasks=(banana_in_bowl bowl_in_bin clamp_in_right_bin food_packing_1_cans)
"$WORKER" benchmarks/droid_replay.py record --tasks "${tasks[@]}" --seeds 125 --out runs/single-input
args=(stock --tasks "${tasks[@]}" --seeds 125 --width 1 --input runs/single-input --step-latency)
"$WORKER" benchmarks/droid_replay.py "${args[@]}" --capture-construction --out runs/single-stock
ISAAC_PHYSX_BACKEND=accelerated "$WORKER" -m isaac_sim_accelerator "$WORKER" \
    -m isaac_sim_accelerator.lab benchmarks/droid_replay.py "${args[@]}" \
    --replay-construction --out runs/single-fast
"$LEARNER" benchmarks/compare_replays.py runs/single-stock runs/single-fast \
    --out runs/single.jsonl --exact --force-atol 1e-5 --force-rtol 1e-6
```

Each `*.latency.json` records the individual step times, median, p95, p99,
count within 66.67 ms and replay rate in Hz. The rate includes the trace
reads between commands. Setup, reset and the operator's input, network and
display path are excluded. For a precision check repeat both replays with
`--substeps` in place of `--step-latency` and new output directories. Reuse
the construction cache with `--replay-construction` on both sides.

### Replay policy messages

`policy_replay.py` accepts runs made with `grpo_rollouts.py --record-responses`
and earlier scalar benchmarks with full wire logs. The optional recording
writes the exact returned messages and usage in `responses.jsonl` alongside
each episode without duplicating its image history. Pass the benchmark run
directory as `--input`. Specify the same
`--groups bench0-g0 bench0-g1 bench0-g2`, `--limit-to-recording`, `--width 8` and
`--substeps` in stock and rollout modes. It replays policy responses through
the real tools and grader. All eight per-attempt files repeat the group's wall
time, so count that time once per group.

### Reproduce the live worker order

For a recorded vector rollout on one simulation GPU, keep the worker logs,
construction cache and episode directories. Run from the same checkout with
the same `MRROBO_LAYOUT_CACHE` and assets. The launcher assigns the recorded
group sequence to each worker and uses the recorded MPS setting. It runs
stock Isaac without the accelerator wrapper and compares the batched solver
using the same responses. Use a new output directory each time.

```sh
for mode in stock rollout; do
    "$LEARNER" benchmarks/replay_workers.py "$mode" --input runs/recorded \
        --out "runs/replayed-$mode" --gpu 1 --worker-python "$WORKER"
    "$LEARNER" benchmarks/hash_replays.py "runs/replayed-$mode" > "runs/hash-$mode.json"
done
diff -u runs/hash-stock.json runs/hash-rollout.json
"$LEARNER" benchmarks/compare_replays.py runs/replayed-stock runs/replayed-rollout \
    --out runs/worker-errors.jsonl --exact
```

The launcher checks each replay against the live tool-call count and full
outcome. It reports any changes in `timing.json`. An MPS run also checks
that every worker connected to the private controller. The wall time includes
Kit startup and saving all physics traces. It excludes policy inference.
Compare the two motion hashes and the per-sensor errors even if all final
rewards agree.
