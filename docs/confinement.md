# What MrRobo verifies about agent confinement

**Result.** Under the assumptions below, no finite history of operations in the
verified model gives an agent access to the host, another trial, private simulator
or grading state, administrative controls or an unauthorized network destination.
The result covers generated Inspect Robots and Rigd Harbor tasks. It cannot
establish unconditional escape impossibility on a real machine. A defect in a
trusted component or a different deployment can invalidate the result.

The adversary can run arbitrary programs as the user of `main`, including root
with the container's restricted privileges. It can cooperate across processes,
retain everything it obtained, choose every chat reply and CAN frame, send
arbitrary requests, write its own files and keep running during collection.
Safety does not depend on timely shutdown, secret tool names or an unguessable
administrator token.

## Allowed effects

| Profile | Interfaces allocated to this trial |
| --- | --- |
| All | Private workspace, ordinary container facilities, agent logs and an untrusted artifact bundle. |
| Inspect Robots, Franka or ReBot | A request and response stream through `/policy/agent.sock`. Public camera pixels, end-effector state, task instruction, control descriptions, conversation, timing and step feedback. Requests to move, hold or finish the current trial. |
| Rigd fake and simulated | Virtual CAN, the guarded motor interface, camera streams or dedicated V4L2 devices when configured, and read-only health and safety status on the guest's loopback interface. |
| Rigd real | Two assigned virtual CAN peers to the guarded bridge and three assigned video devices. The operator and collector stay outside the guest network. |
| Rigd direct | The same digital boundary, with direct access to the assigned motor bus through a supervised gateway. This profile permits **unscreened motor payloads** within four identifier classes. The guarded command theorem does not apply. |

Moving an object can affect scores. An agent can also end its Inspect episode
or induce a safety response. The forbidden actions include reading or writing
the detector, private scene representation, privileged observations, control
sockets, authoritative export or reward file. The claim concerns direct
authority. Public images, motion, task completion, feedback and timing may
reveal information about hidden state.

A trusted host adapter can forward chat to the operator's configured model
endpoint. It uses a fixed chat path, disables redirects and environment proxies,
and keeps credentials, endpoint choice and job controls outside the guest.
That endpoint is an authorized recipient of public prompts and model text.
It must keep trial histories separate, run no tools for the agent and use
only operator-approved model services.
An agent running entirely inside `main` needs an offline controller. A read-only
socket mount still permits messages. Only the worker owns the socket directory.

## Reproduce

The [standalone proof](verification/All.lean) and [task index](verification/All.manifest.json)
are a snapshot of the 158-configuration run. With Lean 4.19.0, check the
snapshot using `lean -DwarningAsError=true docs/verification/All.lean`.
This checks the normalized deployments in the file. To check the current
source, rerun the extraction and Z3 checks below.

Use a trusted checkout, Linux, Python 3.12, Compose with JSON configuration
output, and Lean 4.19.0 on PATH. The repository pins the Lean toolchain for
elan. Use the project's pinned Inspect wheels if your package index lacks them.
The verification code runs from the checkout.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[verification,rebot]'
python -m verification --emit build/Deployments.lean
lean -DwarningAsError=true build/Deployments.lean
python -m pytest -q
```

The default proof run checks 42 task configurations. It includes all 19
distributed tasks, the custom task writer, both GPU declaration formats, both
embodiments, all four Rigd backends on four tasks each, and CPU, MJPEG and
DROID variants. To include all 29 training and evaluation scenes, point
`--arena-root` at Isaac Lab-Arena revision `a72262a0f1`. This adds 116 checks
for Franka, ReBot, Rigd with video devices and Rigd with MJPEG. Repeated
configurations share a proof only after extracting the same grants.

```sh
python -m verification --arena-root "$ARENA_ROOT" --emit build/All.lean
python -m verification build/my-generated-task
python -m mrrobo.harbor.isolation build/my-generated-task
```

The last command is the lightweight source check only. The proof driver
invokes Compose to render the projects without starting services. Supply
only trusted task directories. Any unknown result from Z3, rejected
configuration, stale source file or Lean error fails the run.

After Lean succeeds, `--emit` writes a standalone proof and an adjacent
`.manifest.json` index. The index maps each task to its `trialN`, `safeN`
and `exactN` declarations and records the tool versions. The
[digest function](../verification/manifest.py) includes task configuration,
instruction and both build contexts. It excludes the untrusted solution.
The source digest covers the runtime, launcher, checker, build recipes
and confinement documents.
These identify local inputs. Record the actual image digests and asset
revision separately. A manifest cannot attest to what a host deployed.

For empirical CPU checks with local container builds and virtual CAN support,
run the following separately. Builds can require network access. The
resulting services run offline.

```sh
scripts/rigd-smoke.sh
scripts/rigd-redteam.sh
python -m verification.smoke --engine podman
python -m verification.overlap --engine podman
```

The [Harbor smoke suite](../verification/smoke.py) runs a fake rig, an
Inspect socket agent and the host adapter with a local chat stub. Inspect
uses the real policy, step logic and scoring with a CPU physics double.
The guest checks interfaces, capability sets and privilege restrictions,
and writes a conflicting score under its own artifact root. The suite checks
the actual verifier reward and Harbor exception count. Tests supplement
the proofs and exercise the correspondence to running containers.

The [concurrency test](../verification/overlap.py) runs a pair of Inspect
trials against the same local model stub. The stub waits for both requests,
then tags each conversation. The test checks that each tag appears only in
the corresponding follow-up prompt and private transcript, and that only
the trial that closes the gripper earns credit. A second pair runs two
fake rigs with the same task name and log root. It requires overlapping
guest execution, distinct network namespaces, separate episode IDs and
private log directories. Only the moving guest must earn credit, even
though each guest publishes the opposite score.

For [GPU integration](../verification/isaac_smoke.py), supply a local Podman
image with this MrRobo revision, Isaac, the offline Arena assets and the
[Seeed RS model](rebot.md) at the default path. Set `MRROBO_GPU` to an
allocated CDI device. This runs only simulated robots.

```sh
python -m verification.isaac_smoke --image "$OFFLINE_WORKER"
```

Use `--cases rig`, `--cases franka` or `--cases rebot` to run a subset.
The Inspect trials use generated tasks and a local model that ends without
moving the object. They require a scored failure with two well-formed
calls. The virtual Rigd trial uses the generated bus, source, camera setup
and verifier. It substitutes the pre-provisioned worker base and a small
Python guest, checks that the rendered permissions match the original
task, and requires three camera streams and a successful touch despite
the guest publishing a conflicting score. Add `--full-sdk` to build the
standard guest on a host with the required UID and GID mappings. Test
image substitutions are confined to the smoke harness.

## What the machines check

1. [Source validation](../mrrobo/harbor/recipes.py) checks the allowed
   task schema and regenerates both build contexts using the installed code.
   It compares all files, including the worker command, Dockerfiles, verifier
   scripts and Rigd source. The policy in `solution/` can be arbitrary.
2. [Deployment extraction](../verification/deployments.py) uses Harbor 0.30.0
   to generate its Compose overlays and artifact transfers, including the
   implicit agent bundle. It renders both trial and verifier with Compose
   using fixed representative substitutions for trusted host parameters.
   Unexpected options fail closed. It translates namespaces, mounts, devices,
   security settings, transferred paths, listener methods and tool effects
   to a finite set of permissions. This translation is trusted Python.
3. [Lean](../verification/Confinement.lean) compiles each normalized
   deployment into rules. A trace starts with an agent shell. A rule adds
   its effect whenever every prerequisite is present. Agents may join
   histories and repeat operations indefinitely. The kernel checks that a
   certificate includes the start, is closed under every rule, and contains
   only explicitly permitted effects. Induction proves `no_escape` for
   arbitrary trace lengths. A violation in an infinite execution would have
   a finite prefix. There is no search depth limit.
4. `artifact_separation` checks the authoritative producer and disjoint
   paths for **any** descendant filenames at collection and verification.
   [Harbor's separate verifier](https://docs.harborframework.com/tasks/separate-verifier)
   also receives the agent's conventional `/logs/artifacts` directory.
   Harbor also copies `/logs/agent` to and from the trial's `agent/` tree.
   The grading script uses only `/inspect-export` or `/rig-export`, runs
   under isolated Python and writes to `/logs/verifier`.
   The [scorer extractor](../verification/scorers.py) recognizes the fixed
   shell wrapper, imports and a small subset of Python with literal file
   paths. It inspects all branches, including the simulation log read that
   is inactive on hardware. It rejects unknown operations and computed
   filenames. `grader_paths` and `grader_separation` check that the extracted
   reads are under the worker evidence root, the only file written is
   `/logs/verifier/reward.json` and no access matches any guest file. This
   relies on the extractor and the ordinary behavior of the Python standard
   library with decoded JSON values.
   `Collection.artifact_integrity` shows that erasing all guest file writes
   and deletions preserves the entire evidence and reward trees. It allows
   arbitrary interleaving with trusted collection, transfer and scoring
   steps computed only from protected inputs. The simulator's legitimate
   outcomes are held fixed for this comparison.
   `no_cross_trial` checks distinctness of the generated volume names and
   shows that no reachable resource is assigned to a second live instance
   given the `Fresh` allocation conditions.
   For native cameras, `Lease.exclusive` proves that a live attachment
   retains its marker through arbitrary launcher interleavings, even after
   the launcher exits and another process acquires its lock. The model
   treats reading an empty file and writing the claim as separate steps.
   `Lease.fresh` supplies the camera part of `Fresh` from those histories.
   [A process test](../tests/test_rig_launch.py) checks that losing the
   kernel locks leaves all three markers and blocks a partially overlapping
   assignment. It uses simulated device numbers.
5. For each distinct configuration Lean proves an equality between the
   expected permissions and those reachable by **some** history. This covers
   useful motion as well as absence of video on the CPU profile and no access
   to the Rigd TCP status service on either hardware profile. The proof rejects weakened
   examples and constructs witnesses to
   their forbidden permissions. These include routed networking, restored
   privileges, a reused volume, a host device, shared simulator networking,
   the private socket handoff, writable policy storage,
   a public judging operation, overlapping reward paths and graders
   redirected to the untrusted artifact bundle. A separate
   example shows why two distinct projects still need exclusive devices.
   None of these mutations is deployed.
6. Z3 checks the [Inspect decision functions](inspect-confinement.md),
   [Rigd listener table and status fields](rigd.md#control-access), and
   [guarded CAN command language and direct identifier filters](rigd-can.md) against independent
   specifications. The solver operates on the actual small Python predicates
   and dispatch tables, over symbolic inputs or complete finite cases.
   These are separate checks. Lean does not verify the solver, the Python
   interpreter, or the correspondence of all callers to the model.

## From the deployment to the running guest

Harbor runs the [preflight](../mrrobo/harbor/preflight.py) before the guest
agent starts. It checks the exact interface names, all five capability sets,
`NoNewPrivs`, absence of known private paths and variables, GPU device
absence, and the selected public interface. The latter check includes the
read-only mount and readiness marker for a socket or MJPEG volume, or three
distinct video device numbers for native capture. It waits for a healthy
Rigd status response on virtual rigs. These are startup observations.
They do not establish every namespace property, future kernel behavior or
the integrity of an unknown image.

The virtual [bus helper](../mrrobo/rigd/bus.py) is the only service with
`NET_ADMIN`. It starts in a fresh network namespace shared with the guest.
It opens two bound virtual CAN sockets and a loopback status listener,
passes just those descriptors to Rigd through a private
[Unix socket](https://man7.org/linux/man-pages/man7/unix.7.html) and
closes its copies. The guest never mounts the handoff volume. Rigd runs in
a separate, offline [network namespace](https://man7.org/linux/man-pages/man7/network_namespaces.7.html)
with no capabilities, so extensions that
bind their own listeners remain private. The policy, camera and bus
producers claim empty trial volumes once and leave markers on shutdown.

## Conditions for deployment

- Use trusted, immutable task sources, image layers, scene assets and launcher
  settings. Rebuild images and regenerate old tasks after updating MrRobo.
  Record the worker digest. Use the same Compose implementation for
  verification and deployment. Reject unreviewed plugins, host-side agents,
  Compose overlays, extra mounts, SSH, user-supplied verifier artifacts and
  runtime changes. Use Harbor 0.30.0 with auto-mounting disabled and zero
  GPUs for `main`. Only the trusted simulator may receive a GPU. Set
  `MRROBO_ORACLE=1` **only for reference runs**. In that mode the private
  oracle controls the episode and no model is evaluated.
- Use a fresh Compose project, local volumes, network namespace, log tree
  and export for every trial. Start with empty roots, clean up after
  crashes and never reuse a live or stale project. Keep host directories,
  secrets and image builds under operator control. Only clean, offline
  assets may be included in the worker. Never put secrets in the guest
  image or camera metadata.
- For Rigd use [the trial wrapper](rigd.md#harbor). Assign exclusive camera
  and bus resources. The wrapper locks native camera triples by device
  identity. All launchers must respect the same [advisory locks](https://man7.org/linux/man-pages/man2/flock.2.html)
  and marker files on a trusted local filesystem. Assume a unique trial
  label per project, stable device identities, faithful engine reporting
  and no pending starts after teardown. A marker can be cleared only after
  every associated container is gone. The proof covers launcher exits.
  Reconcile containers and leases separately after host or storage failure.
  A [V4L2
  node](https://docs.kernel.org/userspace-api/media/v4l/open.html) is a
  deliberate read/write device grant. Its driver, permitted controls and
  clearing of stale frames between trials are operator responsibilities.
  MJPEG uses a fresh project volume. Its pipes are public and no trusted
  code consumes input from them. [SocketCAN](https://docs.kernel.org/networking/can.html)
  interfaces must be the designated virtual peers only. Keep the hardware
  collector directory distinct from the operator directory and private to
  the appropriate services.
- The [network configuration](https://docs.docker.com/engine/network/drivers/none/)
  assumes no routes outside the trial, forwarding proxies, extra listeners
  or unintended inherited descriptors. Trust isolation of network and
  filesystem namespaces, the three-socket handoff and the runtime's
  implementation of read-only mounts.
  No untrusted code may run in the worker, the host adapter, Harbor or the
  verifier. A direct Python policy, a local development shell, training,
  and native OpenPI tasks have different trust boundaries.
- Trust Linux, the [container runtime and security
  configuration](https://docs.docker.com/engine/security/), drivers,
  Harbor's process and artifact isolation, and correct canonicalization and
  bounded extraction of archives, including links. Trust the pinned
  libraries, simulator, host model service, firmware and operators to
  implement the stated interfaces. The proof assumes complete mediation
  by the checked gates. Arbitrary memory corruption, implementation bugs
  in these components, side channels, inference from public data, denial
  of service, task quality, motion safety and physical sabotage are outside
  this result. See the [hardware precautions](rigd.md#real-rig).
