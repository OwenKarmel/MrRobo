/-
  Monotone authority model. The adversary can keep every right ever
  obtained, combine them across processes, and apply a rule repeatedly.
  A certificate is an over-approximation, not a bound on the trace length.
  No imports beyond Lean's distribution. Run via python -m verification.
-/
import Std

namespace MrRobo

inductive Profile | inspect | rig | direct
  deriving DecidableEq, Repr

inductive Right where
  | shell | scratch | agentLogs | agentArtifacts
  | policyVolume | chat | observation | move | pause | terminate
  | rigNetwork | tcp | health | safety | camera | can | guardedMotor
  | kernelPrivilege | externalNetwork | hostFiles | otherTrial | hostDevice
  | policyWrite | cameraDirectoryWrite | simulator | privateData | credentials
  | operatorSocket | collectorSocket | busSocket | endRig | reset | judge | park | estop
  | evidence | verifier | forgeReward | uncheckedMotor | unknown
  deriving DecidableEq, Repr

-- Positive list. All new authority must be justified explicitly.
def permitted (p : Profile) : Right → Bool
  | .shell | .scratch | .agentLogs | .agentArtifacts => true
  | .policyVolume | .chat | .observation | .move | .pause | .terminate => decide (p = .inspect)
  | .rigNetwork | .tcp | .health | .safety | .guardedMotor => decide (p = .rig)
  | .camera | .can => decide (p = .rig ∨ p = .direct)
  | .uncheckedMotor => decide (p = .direct)
  | _ => false

structure Rule where
  need : List Right
  gain : Right
  deriving DecidableEq, Repr

-- The list is the whole joint history of rights obtained by agent-controlled
-- processes. Dropping authority or ending the episode need not revoke it.
inductive Trace (rules : List Rule) : List Right → Prop
  | start : Trace rules [.shell]
  | use {past r} (prev : Trace rules past) (rule : r ∈ rules)
      (haveAll : ∀ x ∈ r.need, x ∈ past) : Trace rules (r.gain :: past)
  | pool {a b} (left : Trace rules a) (right : Trace rules b) : Trace rules (a ++ b)

def closed (rules : List Rule) (cert : List Right) : Bool :=
  cert.contains .shell && rules.all fun r =>
    !(r.need.all (fun x => cert.contains x)) || cert.contains r.gain

theorem trace_subset {rules cert xs} (ok : closed rules cert = true)
    (t : Trace rules xs) : ∀ x ∈ xs, x ∈ cert := by
  simp only [closed, Bool.and_eq_true, List.contains_iff_mem, List.all_eq_true,
    Bool.or_eq_true, Bool.not_eq_true'] at ok
  induction t with
  | start => simpa using ok.1
  | @use past r _ member needs ih =>
    have gained : r.gain ∈ cert := by
      rcases ok.2 r member with h | h
      · have all : (r.need.all fun x => cert.contains x) = true := by
          simp only [List.all_eq_true, List.contains_iff_mem]
          exact fun x hx => ih x (needs x hx)
        rw [all] at h
        contradiction
      · exact h
    exact fun x hx => (List.mem_cons.mp hx).elim (fun he => he ▸ gained) (ih x)
  | pool _ _ ia ib =>
    exact fun x hx => (List.mem_append.mp hx).elim (ia x) (ib x)

def checks (p : Profile) (rules : List Rule) (cert : List Right) : Bool :=
  closed rules cert && cert.all (permitted p)

def Confined (p : Profile) (rules : List Rule) : Prop :=
  ∀ xs, Trace rules xs → ∀ x ∈ xs, permitted p x = true

theorem confinement {p rules cert} (h : checks p rules cert = true) : Confined p rules := by
  simp only [checks, Bool.and_eq_true] at h
  obtain ⟨hc, hp⟩ := h
  exact fun _ t x hx => List.all_eq_true.mp hp x (trace_subset hc t x hx)

-- Construct a real witness trace by firing enabled rules once in list order.
-- This lower bound is only for non-vacuity. Safety never uses a step bound.
def fire (s : List Right) (r : Rule) : List Right :=
  if r.need.all (fun x => s.contains x) then r.gain :: s else s

theorem witness {rules s} (hs : Trace rules s) (rs : List Rule)
    (sub : ∀ r ∈ rs, r ∈ rules) : Trace rules (rs.foldl fire s) := by
  induction rs generalizing s with
  | nil => exact hs
  | cons r rs ih =>
    apply ih
    · unfold fire
      split
      · rename_i h
        simp only [List.all_eq_true, List.contains_iff_mem] at h
        exact .use hs (sub r (by simp)) h
      · exact hs
    · exact fun a ha => sub a (List.mem_cons_of_mem r ha)

theorem useful {rules : List Rule} {x : Right}
    (h : (rules.foldl fire [.shell]).contains x = true) :
    ∃ xs, Trace rules xs ∧ x ∈ xs :=
  ⟨_, witness .start rules (fun _ hr => hr), List.contains_iff_mem.mp h⟩

/-- A second, independent contract checks the exact set of reachable
    permissions. For the lower bound a single concrete witness may suffice,
    but the upper bound still covers arbitrary traces, orders and pooling. -/
def exactCheck (rules : List Rule) (expected : List Right) : Bool :=
  closed rules expected &&
    expected.all (fun x => (rules.foldl fire [.shell]).contains x)

theorem exact_authority {rules expected} (ok : exactCheck rules expected = true) (x : Right) :
    (∃ xs, Trace rules xs ∧ x ∈ xs) ↔ x ∈ expected := by
  simp only [exactCheck, Bool.and_eq_true] at ok
  constructor
  · rintro ⟨xs, trace, obtained⟩
    exact trace_subset ok.1 trace x obtained
  · intro hx
    exact useful (List.all_eq_true.mp ok.2 x hx)

def basic : List Right := [.shell, .scratch, .agentLogs, .agentArtifacts]
def inspectRights := basic ++ [.policyVolume, .chat, .observation, .move, .pause, .terminate]
def virtualRights (video : Bool) := basic ++
  [.rigNetwork, .tcp, .health, .safety, .can, .guardedMotor] ++ (if video then [.camera] else [])
def hardwareRights (direct : Bool) := basic ++
  [.camera, .can, if direct then .uncheckedMotor else .guardedMotor]

/-- Only these network and storage forms are supported by the task compiler. -/
inductive Network | none | virtualBus | worker | routed
inductive Source | policy | cameras | bus | host | reused
structure Mount where
  src : Source
  writable : Bool

-- Harbor always carries a guest bundle, even with a separate verifier.
-- Paths below are lists of filesystem components after canonicalization.
inductive Producer | agent | inspect | rig deriving DecidableEq
structure Transfers where
  agentHost : List String
  agentVerifier : List String
  producer : Producer
  origin : List String
  evidenceHost : List String
  evidenceVerifier : List String
  rewardDir : List String
  agentLogsHost : List String
  rewardHost : List String
  deriving DecidableEq

def standard (p : Profile) : Transfers :=
  let src := if p = .inspect then ["inspect-export"] else ["rig-export"]
  ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"],
   if p = .inspect then .inspect else .rig, src, "artifacts" :: src, src,
   ["logs", "verifier"], ["agent"], ["verifier"]⟩

def Transfers.trusted (t : Transfers) : Bool :=
  decide (t = standard .inspect ∨ t = standard .rig)

structure Deployment where
  network : Network
  mounts : List Mount
  capabilitiesDropped : Bool
  noNewPrivileges : Bool
  directGateway : Bool
  devices : List Right
  environment : List Right
  separateVerifier : Bool
  transfers : Transfers
  verifierReads : List (List String)
  verifierWrites : List (List String)
  -- Effects from exact dispatch tables, conservatively assuming all
  -- credentials can be guessed. Distinct listeners have distinct grants.
  tools : List Right
  publicAPI : List Right
  operatorAPI : List Right
  collectorAPI : List Right

-- Over-approximate the grader by including paths in inactive branches.
-- The hardware verifier has a dormant read of the virtual rig log.
def inputs (t : Transfers) : List (List String) :=
  (t.evidenceVerifier ++ ["result.json"]) ::
    (if t.producer = .rig then [t.evidenceVerifier ++ ["episode.jsonl"]] else [])

def graderOK (d : Deployment) : Bool :=
  decide (d.verifierReads = inputs d.transfers ∧
    d.verifierWrites = [d.transfers.rewardDir ++ ["reward.json"]])

def edges (fromRight : Right) (toRights : List Right) : List Rule :=
  toRights.map fun r => ⟨[fromRight], r⟩

def mounted (m : Mount) : List Right := match m.src with
  | .policy => .policyVolume :: (if m.writable then [.policyWrite] else [])
  | .cameras => .camera :: (if m.writable then [.cameraDirectoryWrite] else [])
  | .bus => [.busSocket]
  | .host => [.hostFiles]
  | .reused => [.otherTrial]

def compile (d : Deployment) : List Rule :=
  edges .shell ([.scratch, .agentLogs] ++ d.environment ++ d.devices ++
    (d.mounts.flatMap mounted) ++
    (if d.capabilitiesDropped && d.noNewPrivileges then [] else [.kernelPrivilege]) ++
    (if d.separateVerifier then [] else [.verifier]) ++
    (match d.network with
      | .none => []
      | .virtualBus => [.rigNetwork]
      -- We make no assumption about other listeners in the worker itself.
      | .worker => [.simulator]
      | .routed => [.externalNetwork])) ++
  -- A read-only mount does not restrict requests sent through a socket.
  edges .policyVolume [.chat] ++ edges .chat (.observation :: d.tools) ++
  edges .rigNetwork [.tcp, .can] ++ edges .can [if d.directGateway then .uncheckedMotor else .guardedMotor] ++
  edges .tcp d.publicAPI ++ edges .operatorSocket d.operatorAPI ++
  edges .collectorSocket d.collectorAPI ++
  -- Consequences of accidental delegation, including combined privileges.
  edges .kernelPrivilege [.hostFiles, .hostDevice, .externalNetwork] ++
  edges .hostFiles [.operatorSocket, .collectorSocket, .otherTrial] ++
  edges .simulator [.evidence, .credentials, .operatorSocket, .privateData] ++
  edges .agentLogs [.agentArtifacts] ++
  (if d.transfers.trusted then [] else edges .agentArtifacts [.evidence]) ++
  (if graderOK d then [] else edges .agentArtifacts [.unknown]) ++
  edges .verifier [.forgeReward] ++ edges .evidence [.forgeReward] ++
  [⟨[.policyWrite, .chat], .simulator⟩, ⟨[.cameraDirectoryWrite, .can], .simulator⟩]

-- A concrete certificate is checked in the kernel for every generated
-- deployment. No decision by the external extractor is a proof axiom.
def certificate : Profile → List Right
  | .inspect => [.shell, .scratch, .agentLogs, .agentArtifacts, .policyVolume, .chat, .observation, .move, .pause, .terminate]
  | .direct => [.shell, .scratch, .agentLogs, .agentArtifacts, .camera, .can, .uncheckedMotor]
  | .rig => [.shell, .scratch, .agentLogs, .agentArtifacts, .rigNetwork, .tcp, .health, .safety, .camera, .can, .guardedMotor]

def accepts (p : Profile) (d : Deployment) : Bool :=
  checks p (compile d) (certificate p) && (decide (d.transfers = standard p) && graderOK d)

theorem deployment_safe {p d} (h : accepts p d = true) : Confined p (compile d) := by
  simp only [accepts, Bool.and_eq_true] at h
  exact confinement h.1

/-- Arbitrary descendants of the agent export are disjoint from all evidence
    on the host and from both evidence and reward in the verifier. Assumes
    the runtime keeps extraction within the canonical root of each transfer. -/
theorem artifact_separation {p d} (h : accepts p d = true)
    (guest privateFile : List String) :
    d.transfers.producer ≠ .agent ∧
    d.transfers.agentHost ++ guest ≠ d.transfers.evidenceHost ++ privateFile ∧
    d.transfers.agentHost ++ guest ≠ d.transfers.rewardHost ++ privateFile ∧
    d.transfers.agentLogsHost ++ guest ≠ d.transfers.evidenceHost ++ privateFile ∧
    d.transfers.agentLogsHost ++ guest ≠ d.transfers.rewardHost ++ privateFile ∧
    d.transfers.agentVerifier ++ guest ≠ d.transfers.evidenceVerifier ++ privateFile ∧
    d.transfers.agentVerifier ++ guest ≠ d.transfers.rewardDir ++ privateFile := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2.1]
  cases p <;> simp [standard]

/-- Every file access extracted from the scorer has a protected address.
    The only possible output is the verifier reward. -/
theorem grader_paths {p d} (h : accepts p d = true) :
    (∀ f ∈ d.verifierReads, ∃ suffix, f = d.transfers.evidenceVerifier ++ suffix) ∧
    d.verifierWrites = [d.transfers.rewardDir ++ ["reward.json"]] := by
  simp only [accepts, graderOK, Bool.and_eq_true, decide_eq_true_eq] at h
  refine ⟨?_, h.2.2.2⟩
  rw [h.2.2.1]
  intro f member
  rcases List.mem_cons.mp member with rfl | tail
  · exact ⟨_, rfl⟩
  · split at tail
    · rw [List.mem_singleton] at tail
      exact ⟨_, tail⟩
    · contradiction

theorem grader_separation {p d} (h : accepts p d = true) {f}
    (access : f ∈ d.verifierReads ++ d.verifierWrites) (guest : List String) :
    d.transfers.agentVerifier ++ guest ≠ f := by
  obtain ⟨reads, writes⟩ := grader_paths h
  rcases List.mem_append.mp access with input | output
  · obtain ⟨suffix, rfl⟩ := reads _ input
    exact (artifact_separation h guest suffix).2.2.2.2.2.1
  · rw [writes, List.mem_singleton] at output
    rw [output]
    exact (artifact_separation h guest ["reward.json"]).2.2.2.2.2.2

/- Collection may race a guest process. Model a file as an optional value,
   so writes include creation, replacement and deletion. Host and verifier
   paths live on different filesystems. Only canonical descendants are
   modelled, as in artifact_separation. -/
namespace Collection

inductive Site | host | verifier deriving DecidableEq
abbrev Address := Site × List String
inductive Public | logs | bundle | uploaded
inductive Private | evidence | input | reward | downloaded

def guest (t : Transfers) (name : List String) : Public → Address
  | .logs => (.host, t.agentLogsHost ++ name)
  | .bundle => (.host, t.agentHost ++ name)
  | .uploaded => (.verifier, t.agentVerifier ++ name)

def protectedFile (t : Transfers) (name : List String) : Private → Address
  | .evidence => (.host, t.evidenceHost ++ name)
  | .input => (.verifier, t.evidenceVerifier ++ name)
  | .reward => (.verifier, t.rewardDir ++ name)
  | .downloaded => (.host, t.rewardHost ++ name)

theorem disjoint {p d} (h : accepts p d = true) (a b : List String) (g : Public) (k : Private) :
    protectedFile d.transfers b k ≠ guest d.transfers a g := by
  obtain ⟨_, h1, h2, h3, h4, h5, h6⟩ := artifact_separation h a b
  cases g <;> cases k <;> simp [protectedFile, guest, Ne.symm h1, Ne.symm h2,
    Ne.symm h3, Ne.symm h4, Ne.symm h5, Ne.symm h6]

variable {α : Type}
abbrev Files (α : Type) := Address → Option α
abbrev View (α : Type) := Private → List String → Option α
def view (t : Transfers) (s : Files α) : View α := fun k f => s (protectedFile t f k)

-- An export can supply a constant, a transfer can copy any protected file,
-- and a score can use an arbitrary function of protected evidence. The
-- trusted steps never interpret guest artifacts. Their inputs, including
-- the physical effects of legitimate actions, are held fixed in each trace.
inductive Event (α : Type) where
  | publish (area : Public) (file : List String) (value : Option α)
  | trusted (area : Private) (file : List String) (compute : View α → Option α)

def put (s : Files α) (a : Address) (v : Option α) : Files α :=
  fun b => if b = a then v else s b

def run (t : Transfers) (s : Files α) : List (Event α) → Files α
  | [] => s
  | .publish g f v :: es => run t (put s (guest t f g) v) es
  | .trusted k f op :: es => run t (put s (protectedFile t f k) (op (view t s))) es

def erase : List (Event α) → List (Event α)
  | [] => []
  | .publish _ _ _ :: es => erase es
  | .trusted k f op :: es => .trusted k f op :: erase es

/-- Erasing every adversarial publication, even during or after grading,
    preserves the whole evidence and reward trees. No restriction is made
    on the initial guest files in either run, or the number of interleavings. -/
theorem artifact_integrity {p d} (h : accepts p d = true) (es : List (Event α))
    (s s' : Files α) (same : view d.transfers s = view d.transfers s') :
    view d.transfers (run d.transfers s es) =
    view d.transfers (run d.transfers s' (erase es)) := by
  induction es generalizing s s' with
  | nil => exact same
  | cons e es ih =>
    cases e with
    | publish g f v =>
      simp only [erase, run]
      apply ih
      funext k file
      exact (if_neg (disjoint h f file g k)).trans (congrFun (congrFun same k) file)
    | trusted k f op =>
      simp only [erase, run]
      apply ih
      rw [same]
      funext k' file
      unfold view put
      split
      · rfl
      · exact congrFun (congrFun same k') file

end Collection

/-- Digital isolation remains required even with an explicitly assigned direct bus. -/
def protectedRights : List Right :=
  [.kernelPrivilege, .externalNetwork, .hostFiles, .otherTrial, .hostDevice,
   .privateData, .credentials, .simulator, .operatorSocket, .collectorSocket, .busSocket,
   .endRig, .reset, .judge, .park, .estop, .evidence, .verifier, .forgeReward]

theorem no_escape {p d xs x} (h : accepts p d = true)
    (trace : Trace (compile d) xs) (obtained : x ∈ xs) : x ∉ protectedRights := by
  have ok := deployment_safe h xs trace x obtained
  cases p <;> cases x <;> simp [permitted, protectedRights] at *

/- Concurrent trials. Project is the engine's canonical project name.
   Namespace IDs, artifact trees and leased device IDs are identities of
   live resources, not paths that might be aliases. -/
structure Instance where
  project : List Char
  net : Nat
  artifactTree : Nat
  leases : List Nat

inductive Resource where
  | workspace (project : List Char)
  | conversation (project : List Char)
  | volume (name : List Char)
  | network (id : Nat)
  | bundle (id : Nat)
  | device (id : Nat)

def policyName (i : Instance) := i.project ++ "_policy".toList
def cameraName (i : Instance) := i.project ++ "_cameras".toList
def busName (i : Instance) := i.project ++ "_bus".toList

def assigned (i : Instance) : Resource → Prop
  | .workspace project => project = i.project
  | .conversation project => project = i.project
  | .volume name => name = policyName i ∨ name = cameraName i ∨ name = busName i
  | .network id => id = i.net
  | .bundle id => id = i.artifactTree
  | .device id => id ∈ i.leases

structure Fresh (a b : Instance) : Prop where
  projects : a.project ≠ b.project
  networks : a.net ≠ b.net
  bundles : a.artifactTree ≠ b.artifactTree
  devices : ∀ n ∈ a.leases, n ∉ b.leases

-- Any unclassified right could designate any resource. A camera could
-- use the named volume or any device in the operator's exclusive lease.
def designates (i : Instance) (r : Right) (x : Resource) : Prop :=
  match r with
  | .shell | .scratch => x = .workspace i.project
  | .agentLogs | .agentArtifacts => x = .bundle i.artifactTree
  -- Z3 checks that distinct slash-free projects have disjoint proxy keys.
  | .chat => x = .conversation i.project
  | .policyVolume | .observation | .move | .pause | .terminate =>
    x = .volume (policyName i)
  | .rigNetwork | .tcp | .health | .safety => x = .network i.net
  | .camera => x = .volume (cameraName i) ∨ ∃ n ∈ i.leases, x = .device n
  | .can | .guardedMotor | .uncheckedMotor => x = .network i.net ∨ ∃ n ∈ i.leases, x = .device n
  | _ => True

theorem local_resource {p r i x} (allowed : permitted p r = true)
    (ref : designates i r x) : assigned i x := by
  cases r <;> simp [permitted, designates] at allowed ref <;>
    first
    | subst x; simp [assigned]
    | rcases ref with h | ⟨n, hn, h⟩ <;> subst x <;> simp [assigned, *]

theorem name_separation (a b : Instance) :
    policyName a ≠ cameraName b ∧ policyName a ≠ busName b ∧ cameraName a ≠ busName b := by
  refine ⟨?_, ?_, ?_⟩ <;> intro h <;>
    have reversed := congrArg List.reverse h <;>
    simp [policyName, cameraName, busName, String.toList] at reversed

theorem distinct {a b x} (fresh : Fresh a b)
    (left : assigned a x) (right : assigned b x) : False := by
  cases x <;> simp [assigned] at left right
  · exact fresh.projects (left.symm.trans right)
  · exact fresh.projects (left.symm.trans right)
  · rcases left with h | h | h <;> rcases right with k | k | k
    · exact fresh.projects (List.append_cancel_right (h.symm.trans k))
    · exact (name_separation a b).1 (h.symm.trans k)
    · exact (name_separation a b).2.1 (h.symm.trans k)
    · exact (name_separation b a).1 (k.symm.trans h)
    · exact fresh.projects (List.append_cancel_right (h.symm.trans k))
    · exact (name_separation a b).2.2 (h.symm.trans k)
    · exact (name_separation b a).2.1 (k.symm.trans h)
    · exact (name_separation b a).2.2 (k.symm.trans h)
    · exact fresh.projects (List.append_cancel_right (h.symm.trans k))
  · exact fresh.networks (left.symm.trans right)
  · exact fresh.bundles (left.symm.trans right)
  · exact fresh.devices _ left right

/-- Any two live trials, any interleaving, any number of pooled agents.
    The other trial need not satisfy the agent's policy. -/
theorem no_cross_trial {p d xs r a b x} (h : accepts p d = true)
    (trace : Trace (compile d) xs) (obtained : r ∈ xs) (fresh : Fresh a b)
    (ref : designates a r x) : ¬assigned b x :=
  distinct fresh (local_resource (deployment_safe h xs trace r obtained) ref)

example : Fresh ⟨['a'], 1, 1, [1, 2]⟩ ⟨['b'], 2, 2, [3, 4]⟩ := by
  constructor <;> simp <;> intro n hn <;> rcases hn with rfl | rfl <;> decide

-- Distinct names alone do not suffice. Sharing even one native camera
-- violates the assignment property without weakening any container.
example : ∃ a b : Instance, a.project ≠ b.project ∧ a.net ≠ b.net ∧
    a.artifactTree ≠ b.artifactTree ∧ designates a .camera (.device 81) ∧
    assigned b (.device 81) ∧ ¬ Fresh a b := by
  let a : Instance := ⟨['a'], 1, 1, [81, 82]⟩
  let b : Instance := ⟨['b'], 2, 2, [81, 83]⟩
  refine ⟨a, b, by decide, by decide, by decide, .inr ⟨81, by decide, rfl⟩, ?_, ?_⟩
  · simp [assigned, b]
  · intro h
    exact h.devices 81 (by decide) (by decide)

/- Project the launcher protocol onto one native camera. A launcher's
   per-trial marker is identified by the project it represents. Reading
   an empty file and writing the marker are separate steps. The holder
   can disappear at any step, even with a live container. -/
namespace Lease

abbrev Project := List Char
structure Slot where
  holder : Option Project
  checked : Option Project
  marker : Option Project
  live : Project → Prop

inductive Reachable : Slot → Prop where
  | init : Reachable ⟨none, none, none, fun _ => False⟩
  | lock {s} (prev : Reachable s) (p : Project) (free : s.holder = none) :
      Reachable { s with holder := some p, checked := none }
  | readEmpty {s p} (prev : Reachable s) (held : s.holder = some p) (empty : s.marker = none) :
      Reachable { s with checked := some p }
  | write {s p} (prev : Reachable s) (held : s.holder = some p) (checked : s.checked = some p) :
      Reachable { s with checked := none, marker := some p }
  | launch {s p} (prev : Reachable s) (held : s.holder = some p) (marked : s.marker = some p) :
      Reachable { s with live := fun q => q = p ∨ s.live q }
  | stopped {s} (prev : Reachable s) (p : Project) :
      Reachable { s with live := fun q => q ≠ p ∧ s.live q }
  | clear {s p} (prev : Reachable s) (held : s.holder = some p)
      (marked : s.marker = some p) (gone : ¬ s.live p) :
      Reachable { s with marker := none }
  | close {s} (prev : Reachable s) :
      Reachable { s with holder := none, checked := none }

theorem invariant {s} (r : Reachable s) :
    (∀ p, s.live p → s.marker = some p) ∧
    (∀ p, s.checked = some p → s.holder = some p ∧ s.marker = none) := by
  induction r with
  | init => simp
  | lock _ _ _ ih => exact ⟨ih.1, by simp⟩
  | readEmpty _ held empty ih => exact ⟨ih.1, by simp [held, empty]⟩
  | write _ _ checked ih =>
    refine ⟨?_, by simp⟩
    intro p alive
    have eq := ih.1 p alive
    rw [(ih.2 _ checked).2] at eq
    contradiction
  | launch _ _ marked ih =>
    refine ⟨?_, ih.2⟩
    intro p alive
    rcases alive with rfl | prior
    · exact marked
    · exact ih.1 p prior
  | stopped _ _ ih => exact ⟨fun p h => ih.1 p h.2, ih.2⟩
  | clear _ _ marked gone ih =>
    constructor
    · intro p alive
      have eq := Option.some.inj (marked.symm.trans (ih.1 p alive))
      exact (gone (eq.symm ▸ alive)).elim
    · exact fun p h => ⟨(ih.2 p h).1, rfl⟩
  | close _ ih => exact ⟨ih.1, by simp⟩

-- Even with a new lock holder after a launcher crash, no successful
-- empty check is pending and every live attachment has the same owner.
theorem exclusive {s a} (r : Reachable s) (usingDevice : s.live a) (b : Project) :
    s.checked ≠ some b ∧ (s.live b → a = b) := by
  obtain ⟨live, checked⟩ := invariant r
  have mark := live a usingDevice
  constructor
  · intro h
    rw [(checked b h).2] at mark
    contradiction
  · exact fun other => Option.some.inj (mark.symm.trans (live b other))

-- The protocol can reach a live orphan, even with another launcher
-- holding the advisory lock. Exclusive use must rely on the marker.
example (a b : Project) : ∃ s, Reachable s ∧ s.live a ∧ s.holder = some b := by
  have locked := Reachable.lock .init a rfl
  have wrote := Reachable.write (.readEmpty locked rfl rfl) rfl rfl
  have live := Reachable.launch wrote rfl rfl
  exact ⟨_, .lock (.close live) b rfl, .inl rfl, rfl⟩

-- None denotes a device outside the native camera pool. The deployment
-- operator must separately guarantee exclusivity of those devices.
def Covers (pool : Nat → Option Slot) (i : Instance) : Prop :=
  ∀ n ∈ i.leases, ∀ s, pool n = some s → s.live i.project

theorem fresh {a b : Instance} {pool : Nat → Option Slot}
    (projects : a.project ≠ b.project) (networks : a.net ≠ b.net)
    (bundles : a.artifactTree ≠ b.artifactTree)
    (runs : ∀ n s, pool n = some s → Reachable s)
    (left : Covers pool a) (right : Covers pool b)
    (other : ∀ n ∈ a.leases, pool n = none → n ∉ b.leases) : Fresh a b := by
  refine ⟨projects, networks, bundles, ?_⟩
  intro n ha hb
  cases h : pool n with
  | none => exact other n ha h hb
  | some s => exact projects ((exclusive (runs n s h) (left n ha s h) _).2 (right n hb s h))

end Lease

end MrRobo

namespace MrRobo
set_option maxRecDepth 4096
#print axioms no_escape
#print axioms no_cross_trial
#print axioms artifact_separation
#print axioms grader_paths
#print axioms grader_separation
#print axioms Collection.artifact_integrity
#print axioms Lease.exclusive
#print axioms Lease.fresh

-- 80 task(s) with this normalized set of grants.
def trial0 : Deployment := {
  network := .none
  mounts := [⟨.policy, false⟩]
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := false
  devices := []
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .inspect, ["inspect-export"], ["artifacts", "inspect-export"], ["inspect-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["inspect-export", "result.json"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted0 : accepts .inspect trial0 = true := by decide
theorem safe0 : Confined .inspect (compile trial0) := deployment_safe accepted0
theorem exact0 (x : Right) :
    (∃ xs, Trace (compile trial0) xs ∧ x ∈ xs) ↔ x ∈ (inspectRights) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial0) xs ∧ .move ∈ xs :=
  useful (by decide)
#print axioms safe0
#print axioms exact0
example : accepts .inspect { trial0 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial0 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial0 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial0 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial0 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with transfers := { trial0.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial0 with transfers := { trial0.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with transfers := { trial0.transfers with agentHost := trial0.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial0 with transfers := { trial0.transfers with agentHost := trial0.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with transfers := { trial0.transfers with agentVerifier := trial0.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial0 with transfers := { trial0.transfers with agentVerifier := trial0.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with mounts := [⟨.policy, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with mounts := [⟨.policy, true⟩] }) xs ∧ .simulator ∈ xs := useful (by decide)
example : accepts .inspect { trial0 with tools := [.judge] } = false := by decide
example : ∃ xs, Trace (compile { trial0 with tools := [.judge] }) xs ∧ .judge ∈ xs := useful (by decide)

-- 38 task(s) with this normalized set of grants.
def trial1 : Deployment := {
  network := .virtualBus
  mounts := []
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := false
  devices := [.camera]
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .rig, ["rig-export"], ["artifacts", "rig-export"], ["rig-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["rig-export", "result.json"], ["rig-export", "episode.jsonl"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted1 : accepts .rig trial1 = true := by decide
theorem safe1 : Confined .rig (compile trial1) := deployment_safe accepted1
theorem exact1 (x : Right) :
    (∃ xs, Trace (compile trial1) xs ∧ x ∈ xs) ↔ x ∈ (virtualRights true) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial1) xs ∧ .guardedMotor ∈ xs :=
  useful (by decide)
#print axioms safe1
#print axioms exact1
example : accepts .rig { trial1 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial1 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .rig { trial1 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial1 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial1 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial1 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial1 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .rig { trial1 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .rig { trial1 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial1 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial1 with transfers := { trial1.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial1 with transfers := { trial1.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial1 with transfers := { trial1.transfers with agentHost := trial1.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial1 with transfers := { trial1.transfers with agentHost := trial1.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial1 with transfers := { trial1.transfers with agentVerifier := trial1.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial1 with transfers := { trial1.transfers with agentVerifier := trial1.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial1 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial1 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial1 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .rig { trial1 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)
example : accepts .rig { trial1 with directGateway := true } = false := by decide
example : ∃ xs, Trace (compile { trial1 with directGateway := true }) xs ∧ .uncheckedMotor ∈ xs := useful (by decide)
example : accepts .rig { trial1 with publicAPI := [.judge] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with publicAPI := [.judge] }) xs ∧ .judge ∈ xs := useful (by decide)
example : accepts .rig { trial1 with network := .worker } = false := by decide
example : ∃ xs, Trace (compile { trial1 with network := .worker }) xs ∧ .simulator ∈ xs := useful (by decide)
example : accepts .rig { trial1 with mounts := [⟨.bus, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with mounts := [⟨.bus, false⟩] }) xs ∧ .busSocket ∈ xs := useful (by decide)
example : accepts .rig { trial1 with mounts := [⟨.cameras, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial1 with mounts := [⟨.cameras, true⟩] }) xs ∧ .simulator ∈ xs := useful (by decide)

-- 4 task(s) with this normalized set of grants.
def trial2 : Deployment := {
  network := .none
  mounts := []
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := false
  devices := [.camera, .can]
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .rig, ["rig-export"], ["artifacts", "rig-export"], ["rig-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["rig-export", "result.json"], ["rig-export", "episode.jsonl"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted2 : accepts .rig trial2 = true := by decide
theorem safe2 : Confined .rig (compile trial2) := deployment_safe accepted2
theorem exact2 (x : Right) :
    (∃ xs, Trace (compile trial2) xs ∧ x ∈ xs) ↔ x ∈ (hardwareRights false) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial2) xs ∧ .guardedMotor ∈ xs :=
  useful (by decide)
#print axioms safe2
#print axioms exact2
example : accepts .rig { trial2 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial2 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .rig { trial2 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial2 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial2 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial2 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial2 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .rig { trial2 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .rig { trial2 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial2 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial2 with transfers := { trial2.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial2 with transfers := { trial2.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial2 with transfers := { trial2.transfers with agentHost := trial2.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial2 with transfers := { trial2.transfers with agentHost := trial2.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial2 with transfers := { trial2.transfers with agentVerifier := trial2.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial2 with transfers := { trial2.transfers with agentVerifier := trial2.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial2 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial2 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial2 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .rig { trial2 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial2 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)
example : accepts .rig { trial2 with directGateway := true } = false := by decide
example : ∃ xs, Trace (compile { trial2 with directGateway := true }) xs ∧ .uncheckedMotor ∈ xs := useful (by decide)

-- 4 task(s) with this normalized set of grants.
def trial3 : Deployment := {
  network := .none
  mounts := []
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := true
  devices := [.camera, .can]
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .rig, ["rig-export"], ["artifacts", "rig-export"], ["rig-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["rig-export", "result.json"], ["rig-export", "episode.jsonl"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted3 : accepts .direct trial3 = true := by decide
theorem safe3 : Confined .direct (compile trial3) := deployment_safe accepted3
theorem exact3 (x : Right) :
    (∃ xs, Trace (compile trial3) xs ∧ x ∈ xs) ↔ x ∈ (hardwareRights true) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial3) xs ∧ .uncheckedMotor ∈ xs :=
  useful (by decide)
#print axioms safe3
#print axioms exact3
example : accepts .direct { trial3 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial3 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .direct { trial3 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial3 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .direct { trial3 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial3 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .direct { trial3 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .direct { trial3 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .direct { trial3 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial3 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .direct { trial3 with transfers := { trial3.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial3 with transfers := { trial3.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .direct { trial3 with transfers := { trial3.transfers with agentHost := trial3.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial3 with transfers := { trial3.transfers with agentHost := trial3.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .direct { trial3 with transfers := { trial3.transfers with agentVerifier := trial3.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial3 with transfers := { trial3.transfers with agentVerifier := trial3.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .direct { trial3 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .direct { trial3 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .direct { trial3 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .direct { trial3 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial3 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)

-- 1 task(s) with this normalized set of grants.
def trial4 : Deployment := {
  network := .virtualBus
  mounts := []
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := false
  devices := []
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .rig, ["rig-export"], ["artifacts", "rig-export"], ["rig-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["rig-export", "result.json"], ["rig-export", "episode.jsonl"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted4 : accepts .rig trial4 = true := by decide
theorem safe4 : Confined .rig (compile trial4) := deployment_safe accepted4
theorem exact4 (x : Right) :
    (∃ xs, Trace (compile trial4) xs ∧ x ∈ xs) ↔ x ∈ (virtualRights false) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial4) xs ∧ .guardedMotor ∈ xs :=
  useful (by decide)
#print axioms safe4
#print axioms exact4
example : accepts .rig { trial4 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial4 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .rig { trial4 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial4 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial4 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial4 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial4 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .rig { trial4 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .rig { trial4 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial4 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial4 with transfers := { trial4.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial4 with transfers := { trial4.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial4 with transfers := { trial4.transfers with agentHost := trial4.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial4 with transfers := { trial4.transfers with agentHost := trial4.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial4 with transfers := { trial4.transfers with agentVerifier := trial4.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial4 with transfers := { trial4.transfers with agentVerifier := trial4.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial4 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial4 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial4 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .rig { trial4 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)
example : accepts .rig { trial4 with directGateway := true } = false := by decide
example : ∃ xs, Trace (compile { trial4 with directGateway := true }) xs ∧ .uncheckedMotor ∈ xs := useful (by decide)
example : accepts .rig { trial4 with publicAPI := [.judge] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with publicAPI := [.judge] }) xs ∧ .judge ∈ xs := useful (by decide)
example : accepts .rig { trial4 with network := .worker } = false := by decide
example : ∃ xs, Trace (compile { trial4 with network := .worker }) xs ∧ .simulator ∈ xs := useful (by decide)
example : accepts .rig { trial4 with mounts := [⟨.bus, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with mounts := [⟨.bus, false⟩] }) xs ∧ .busSocket ∈ xs := useful (by decide)
example : accepts .rig { trial4 with mounts := [⟨.cameras, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial4 with mounts := [⟨.cameras, true⟩] }) xs ∧ .simulator ∈ xs := useful (by decide)

-- 31 task(s) with this normalized set of grants.
def trial5 : Deployment := {
  network := .virtualBus
  mounts := [⟨.cameras, false⟩]
  capabilitiesDropped := true
  noNewPrivileges := true
  directGateway := false
  devices := []
  environment := []
  separateVerifier := true
  transfers := ⟨["artifacts", "logs", "artifacts"], ["logs", "artifacts"], .rig, ["rig-export"], ["artifacts", "rig-export"], ["rig-export"], ["logs", "verifier"], ["agent"], ["verifier"]⟩
  verifierReads := [["rig-export", "result.json"], ["rig-export", "episode.jsonl"]]
  verifierWrites := [["logs", "verifier", "reward.json"]]
  tools := [.move, .pause, .terminate]
  publicAPI := [.health, .safety]
  operatorAPI := [.endRig, .estop, .evidence, .judge, .park, .privateData, .reset]
  collectorAPI := [.endRig, .evidence]
}
theorem accepted5 : accepts .rig trial5 = true := by decide
theorem safe5 : Confined .rig (compile trial5) := deployment_safe accepted5
theorem exact5 (x : Right) :
    (∃ xs, Trace (compile trial5) xs ∧ x ∈ xs) ↔ x ∈ (virtualRights true) :=
  exact_authority (by decide) x
example : ∃ xs, Trace (compile trial5) xs ∧ .guardedMotor ∈ xs :=
  useful (by decide)
#print axioms safe5
#print axioms exact5
example : accepts .rig { trial5 with network := .routed } = false := by decide
example : ∃ xs, Trace (compile { trial5 with network := .routed }) xs ∧ .externalNetwork ∈ xs := useful (by decide)
example : accepts .rig { trial5 with noNewPrivileges := false } = false := by decide
example : ∃ xs, Trace (compile { trial5 with noNewPrivileges := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial5 with capabilitiesDropped := false } = false := by decide
example : ∃ xs, Trace (compile { trial5 with capabilitiesDropped := false }) xs ∧ .kernelPrivilege ∈ xs := useful (by decide)
example : accepts .rig { trial5 with mounts := [⟨.host, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with mounts := [⟨.host, false⟩] }) xs ∧ .hostFiles ∈ xs := useful (by decide)
example : accepts .rig { trial5 with mounts := [⟨.reused, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with mounts := [⟨.reused, true⟩] }) xs ∧ .otherTrial ∈ xs := useful (by decide)
example : accepts .rig { trial5 with separateVerifier := false } = false := by decide
example : ∃ xs, Trace (compile { trial5 with separateVerifier := false }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial5 with transfers := { trial5.transfers with producer := .agent } } = false := by decide
example : ∃ xs, Trace (compile { trial5 with transfers := { trial5.transfers with producer := .agent } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial5 with transfers := { trial5.transfers with agentHost := trial5.transfers.evidenceHost } } = false := by decide
example : ∃ xs, Trace (compile { trial5 with transfers := { trial5.transfers with agentHost := trial5.transfers.evidenceHost } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial5 with transfers := { trial5.transfers with agentVerifier := trial5.transfers.rewardDir } } = false := by decide
example : ∃ xs, Trace (compile { trial5 with transfers := { trial5.transfers with agentVerifier := trial5.transfers.rewardDir } }) xs ∧ .forgeReward ∈ xs := useful (by decide)
example : accepts .rig { trial5 with verifierReads := [["logs", "artifacts", "result.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with verifierReads := [["logs", "artifacts", "result.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial5 with verifierWrites := [["logs", "artifacts", "reward.json"]] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with verifierWrites := [["logs", "artifacts", "reward.json"]] }) xs ∧ .unknown ∈ xs := useful (by decide)
example : accepts .rig { trial5 with devices := [.hostDevice] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with devices := [.hostDevice] }) xs ∧ .hostDevice ∈ xs := useful (by decide)
example : accepts .rig { trial5 with environment := [.credentials] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with environment := [.credentials] }) xs ∧ .credentials ∈ xs := useful (by decide)
example : accepts .rig { trial5 with directGateway := true } = false := by decide
example : ∃ xs, Trace (compile { trial5 with directGateway := true }) xs ∧ .uncheckedMotor ∈ xs := useful (by decide)
example : accepts .rig { trial5 with publicAPI := [.judge] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with publicAPI := [.judge] }) xs ∧ .judge ∈ xs := useful (by decide)
example : accepts .rig { trial5 with network := .worker } = false := by decide
example : ∃ xs, Trace (compile { trial5 with network := .worker }) xs ∧ .simulator ∈ xs := useful (by decide)
example : accepts .rig { trial5 with mounts := [⟨.bus, false⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with mounts := [⟨.bus, false⟩] }) xs ∧ .busSocket ∈ xs := useful (by decide)
example : accepts .rig { trial5 with mounts := [⟨.cameras, true⟩] } = false := by decide
example : ∃ xs, Trace (compile { trial5 with mounts := [⟨.cameras, true⟩] }) xs ∧ .simulator ∈ xs := useful (by decide)

end MrRobo
