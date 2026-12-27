# Inspect Robots confinement

The agent controls the **chat replies**. MrRobo owns the simulator, policy interpreter,
trial settings, logs and scoring. In generated Harbor tasks the untrusted container
connects to `/policy/agent.sock`. The trusted worker runs
[`ModelPolicy`](../mrrobo/train/inspect_policy.py) and exchanges chat bodies through
[`AgentChannel`](../mrrobo/harbor/inspect_channel.py). With this transport the worker
rejects teacher mode and omits the episode key from requests.

The direct training worker uses the same policy with a trusted proxy, which receives
the episode key. For a direct Inspect run with a trusted Python environment and a
configured chat endpoint, select the policy explicitly.

```sh
task=harbor/droid/banana_in_bowl
inspect-robots run --task mrrobo -T task_dir="$task" -T seeds=0 \
  --embodiment mrrobo_franka -E scene="$task" \
  --policy mrrobo_agent -P model=mrrobo -P base_url="$MRROBO_BASE_URL" -P max_llm_calls=15
```

Use the [ReBot setup](rebot.md) and `--embodiment mrrobo_rebot` for the two-arm
simulator. The scripted teacher and oracles are trusted code with explicit access to
private state. Arbitrary Python policies run in the worker process and have its full
authority. Keep untrusted code on the agent side of the Harbor boundary.

## What is checked

Run the checks in the repository root with the verification extra installed.

```sh
python -m verification.inspect_confinement
python -m pytest -q tests/test_inspect_confinement.py
```

The [checker](../verification/inspect_confinement.py) imports the runtime gates.
It rejects both a Z3 counterexample and an inconclusive solver result. For each
checked-in DROID scene it binds the Franka and ReBot policies without starting Isaac.

| Boundary | Checked property |
|---|---|
| Tool lookup | For every tool name the actual bound handler table permits exactly `move_to`, `sleep`, `done` and `give_up`, with their corresponding motion, hold and two stop handlers. The policy refuses contributed tools. |
| Proxy | The request builder fixes the chat URL, credentials and redirect policy independently of the body. Distinct slash-free Compose project names yield distinct conversation keys, even for identical labels. The proof assumes a trusted normalized base URL, HTTP client and proxy history store. |
| Observation | With arbitrary symbolic field values the projection returns only declared camera images, `eef_state`, instruction and `env_step`. Equal public inputs give equal projections even if every private field differs. |
| Motion | For every binary64 request, target and pair of bounds, the [axis predicate](../mrrobo/embodiments/confinement.py) admits exactly finite values with the target between the bounds. This includes NaN and infinity in the input domain. Finite requests are clipped to the workspace. The runtime checks shape and dtype before applying the predicate to all five or ten axes. |
| Episode | Induction on the number of steps proves the gate reserves at most the configured number, for any nonnegative budget. A reservation blocks further admission until completion. A terminal result, truncation or stop prevents another step until reset. |
| Grading | Exhaustive Boolean cases check the trusted step finalizer and binary success scorer. A model stop cannot award success. The model's stop text stays in the transcript so it cannot impersonate the automatic call-budget marker in scoring. |

The CPU tests exercise the installed Inspect chat client and rollout, including a
successful motion and an unsuccessful `done` against a small simulator double.
They also check invalid shapes, both ReBot arms, hidden fields, stale scene
settings and a deliberately weakened copy of the axis predicate.

## Assumptions and limits

The proof covers the stated decisions under synchronous, trusted orchestration.
It assumes the installed Inspect Robots 1.0.0 and agent 0.30.0 implement their
documented dispatch, parsing, interpolation and rollout semantics. It trusts
Python, NumPy array handling and reduction, the HTTP client and transport, the
simulator, sensor selection, scene files and operator configuration. It does
not verify these dependencies or the operating system. Direct execution
requires a trusted endpoint and a trusted worker host.

The intended public channels include camera pixels, the measured pose, task and
embodiment descriptions, budgets, timing, the model's previous messages, tool
feedback and trial termination. They can reveal information about the scene.
The observation proof concerns the explicit field projection. It excludes
inference from public data, timing and other side channels, availability, and
downstream interpretation of transcripts. The motion property concerns Cartesian
requests at the controller interface. It gives no guarantee about actual
kinematics, collision avoidance or physical safety.
