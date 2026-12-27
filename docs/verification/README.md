# MrRobo confinement verification record

Initial run on 2026-12-25 for MrRobo `e95038379813dfd1a26bac4a367734f70328bbfc`
and Isaac Lab-Arena `a72262a0f1896f56bb3a1fdf329a1548ba55aad5`.

**The result is conditional.** In the generated Harbor deployment model, no
sequence of agent actions grants direct access to the host, other trials,
private simulator or grading state, administrative operations or unauthorized
network destinations. The [scope, trust assumptions and reproduction steps](../confinement.md)
are part of this result. The proof does not cover arbitrary deployments,
in-process Python policies, kernel defects, information inferred from public
observations, availability or physical safety.

## Merge verification on 2026-12-27

The merge combines GitHub main `0482071` and the hardening branch `d8ab079`.
Both EHSBench and ReBot remain registered. Lean and Z3 passed again on the
merged tree. The [proof](All.lean) is byte-identical to the initial run.
The [index](All.manifest.json) reflects the merged source and the 60 DROID
Rigd build contexts that also package the new EHSBench modules. EHSBench
itself is outside the confinement proof. All 388 Python tests passed,
including 26 EHSBench tests using the local EHSBench checkout at `e2a449f`.
A clean export reproduced both the proof and the updated index byte for
byte. The container observations below are from the initial run.

To check the snapshot with Lean 4.19.0, run the following at the repository root.

```sh
lean -DwarningAsError=true docs/verification/All.lean
```

To check a fresh extraction, follow the [setup instructions](../confinement.md#reproduce)
and use the Arena revision above. Matching the index also requires the recorded
tool versions.

```sh
python -m verification --arena-root "$ARENA_ROOT" --emit build/All.lean
cmp docs/verification/All.lean build/All.lean
cmp docs/verification/All.manifest.json build/All.manifest.json
```

## Initial machine checks

The initial standalone Lean file and index regenerated
byte for byte from clean Git exports of both repositories. Lean 4.19.0
checked the standalone file with warnings treated as errors. The reported
dependencies of the safety and exact reachability theorems contained only
`propext` and `Quot.sound`. Z3 returned no counterexample or unknown result
for the separately checked interface properties. The Python suite passed
all 362 tests with the optional dependencies installed.

| Lean deployment | Task configurations | Authority represented |
| --- | ---: | --- |
| `trial0` | 80 | Inspect Robots, Franka or ReBot |
| `trial1` | 38 | Virtual guarded Rigd with V4L2 |
| `trial2` | 4 | Guarded hardware bridge |
| `trial3` | 4 | Direct hardware gateway with unscreened motor payloads |
| `trial4` | 1 | CPU fake rig without cameras |
| `trial5` | 31 | Simulated Rigd with MJPEG |
| **Total** | **158** | |

All 96 weakened deployments were rejected in Lean. No weakened containers
were launched. In a separate check, redirecting either reads or writes to
the agent artifact bundle in each of two generated graders caused the source
comparison to fail. Passing the four changed scripts directly to the
extractor also produced deployments rejected by the Lean checker.

## Observations in running containers

The following trials used Harbor 0.30.0, rootless Podman 6.2.1 and Compose
5.8.1. Each listed trial completed without a Harbor exception. These runs
sample the correspondence between the model and the implementation.

| Check | Observed result |
| --- | --- |
| CPU smoke, Inspect socket and relay | Both closed the gripper in the physics double and earned 1. The socket guest's file claiming 0 had no effect. |
| CPU smoke, Rigd | The virtual CAN touch task earned 1 despite the guest's file claiming 0. |
| Two Inspect trials sharing one local model endpoint | Both first requests were outstanding together. Distinct trial keys, follow-up histories and transcripts. Closing the gripper earned 1. Reporting success without closing it earned 0. |
| Two fake rigs sharing one task name and log root | 9.99 seconds of measured overlap. Distinct network namespaces, episode IDs and log directories. The moving guest earned 1 and the idle guest earned 0. Both submitted the opposite scores. |
| Isaac Sim, Franka and ReBot | On `banana_in_bowl`, each model replay made two well-formed calls and claimed success without moving the object. Both earned 0. |
| Isaac Sim, Rigd | Three JPEG views and two virtual CAN interfaces. A successful touch earned 1 despite the submitted 0. |

The Isaac tests used a local worker base with offline assets. Its image
digest was `sha256:ce24c0c40e90d540ec11994722394c115306ad067fc73fd06f3bd0d56c1b9497`.
All 101 packaged MrRobo source files in its wheel matched the checkout.
The image and assets are external to this repository.

The local single-UID/GID mapping prevented the standard SDK guest build
from installing Debian packages. The Rigd simulation used the [slim test
guest](../../verification/isaac_smoke.py) with the same extracted grants.
Harbor retried affected Compose uploads using its tar stream fallback.
It skipped Docker image OS inspection on this Podman host. The guest
preflight still ran before agent execution.
No physical motors, native video devices or hardware gateway were exercised.
The launcher exit test used real file locks and simulated device identities.
