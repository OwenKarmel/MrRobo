"""Reward handling for training rollouts, evaluation and Harbor.

EHSBench supplies its own cumulative score and component progress. Inspect reads the
last snapshot and training can apply the configured policy penalties or reward mode.
The subtask weights and progress formulas below apply to DROID.

Scoring happens in two stages so every consumer sees the same numbers:

1. Inside ``inspect_robots.eval`` the scorers in :func:`episode_scorers` read the recorded
   trajectory: success and the latched Arena subtask flags the embodiment writes into
   ``StepResult.info["subtasks"]``, plus how many action chunks came from the model.
2. :func:`outcomes_from_eval_log` reads those scores from the EvalLog, adds the LLM call
   count the agent policy records in the trial metadata, and :func:`episode_reward` turns
   one outcome into the training reward.

A malformed call is an LLM call that produced no executed action: no tool call, invalid
arguments, an unknown tool or dimension. The agent re-prompts after each, so
``malformed = llm_calls - model_chunks``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUBTASKS = ("nearby", "grasp", "lift", "transport")
PARTIAL_CREDIT = {"nearby": 0.1, "grasp": 0.05, "lift": 0.1, "transport": 0.2}
"""Reward v1 (``mode='partial'``; v0 was the same before the strict check, with the loose check as
"grasp"). ``nearby`` is the loose check formerly called "grasp" (same 0.1); ``grasp`` is the strict test
(the object between the finger pads; mrrobo.embodiments.predicates), worth 0.05 more, so the
cumulative credit runs nearby 0.1 < grasp 0.15 < lift 0.2-0.25 < transport 0.4 (the cap)."""
PARTIAL_CAP = 0.4
"""Near-miss credit is capped below a success."""

CLOSER_CREDIT = {"reach": 0.1, "nearby": 0.05, "grasp": 0.05, "lift": 0.1, "carry": 0.1, "transport": 0.1}
"""Reward v2, mode ``closer``: ``reach`` and ``carry`` are graded 0-1 (mrrobo.embodiments.progress), the rest
are the subtask flags; 0.5 in all, below a success."""
PROGRESS = ("reach", "carry")

SCORE_EHS = "lb_ehsbench_score"
SCORE_SUCCESS = "lb_success"
SCORE_CHUNKS = "lb_model_chunks"
_SCORE_SUBTASK = {name: f"lb_{name}" for name in (*SUBTASKS, *PROGRESS)}

# Mirrors inspect_robots_agent.policy._MAX_CONSECUTIVE_FAILURES: a trial the policy aborts
# after this many consecutive failed calls errors out and is never scored by inspect-robots.
POLICY_FAILURE_LIMIT = 3
_SYNTHETIC_STOP_MARKERS = ("LLM call budget exhausted",)


@dataclass(frozen=True)
class EpisodeOutcome:
    scene_id: str
    seed: int | None
    success: bool
    grasp: bool
    """The strict grasp test (False in results from before it existed)."""
    lift: bool
    transport: bool
    llm_calls: int
    malformed_calls: int
    status: str
    """'scored', 'policy_error' (the agent gave up after repeated malformed calls) or 'infra_error'."""
    error: str | None = None
    nearby: bool = False
    """The loose check formerly called "grasp": closed with the fingers stopped near the object."""
    reach: float = 0.0
    """How close the gripper was to the object when it last closed, 0-1 (mrrobo.embodiments.progress)."""
    carry: float = 0.0
    """How close the lifted object was to its destination when it was let go, 0-1."""

    ehsbench_score: float | None = None
    ehsbench_progress: dict[str, float] | None = None
    ehsbench_partial: float | None = None

    @property
    def closer_score(self) -> float:
        if self.ehsbench_score is not None:
            return self.ehsbench_score
        return 1.0 if self.success else sum(w * float(getattr(self, k)) for k, w in CLOSER_CREDIT.items())

    @property
    def partial_score(self) -> float:
        if self.ehsbench_score is not None:
            return self.ehsbench_score
        if self.success:
            return 1.0
        return min(PARTIAL_CAP, sum(PARTIAL_CREDIT[s] for s in SUBTASKS if getattr(self, s)))

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> EpisodeOutcome:
        """From :meth:`to_json` output, including results written before the strict grasp test
        existed: their ``grasp`` was the loose check, so it becomes ``nearby``."""
        data = {k: v for k, v in data.items() if k not in ("partial_score", "closer_score")}
        if "nearby" not in data:
            data["nearby"], data["grasp"] = bool(data.get("grasp")), False
        return cls(**data)

    def to_json(self) -> dict[str, Any]:
        closer = self.ehsbench_score if self.ehsbench_score is not None else round(self.closer_score, 4)
        return {**asdict(self), "partial_score": self.partial_score, "closer_score": closer}


def episode_reward(outcome: EpisodeOutcome, mode: str = "partial", malformed_penalty: float = 0.05,
                   tiebreak_weight: float = 0.1) -> float:
    """Training reward: 1.0 on success, else partial subtask credit (``mode='partial'``), that plus graded
    credit for getting closer (``mode='closer'``, ``CLOSER_CREDIT``), a small
    share of it (``mode='success_tiebreak'``, ``tiebreak_weight``) or 0, minus ``malformed_penalty``
    per malformed tool call."""
    assert mode in ("partial", "closer", "binary", "success_tiebreak"), mode
    assert outcome.status != "infra_error", "infra errors are retried, never rewarded"
    if outcome.success:
        base = 1.0
    elif mode == "partial":
        base = outcome.partial_score
    elif mode == "closer":
        base = outcome.closer_score
    elif mode == "success_tiebreak":
        base = tiebreak_weight * outcome.partial_score
    else:
        base = 0.0
    return base - malformed_penalty * outcome.malformed_calls


# --------------------------------------------------------------------------- scorers


def _latched_subtasks(record: Any) -> dict[str, bool]:
    flags = dict.fromkeys(SUBTASKS, False)
    for step in record.steps:
        subtasks = step.result.info.get("subtasks") if step.result.info else None
        if not subtasks:
            continue
        for name in SUBTASKS:
            flags[name] = flags[name] or bool(subtasks.get(name, False))
    return flags


def _last_progress(record: Any, name: str) -> float:
    for step in reversed(record.steps):
        progress = (step.result.info or {}).get("progress")
        if progress:
            return float(progress.get(name, 0.))
    return 0.0


def _record_success(record: Any) -> bool:
    last = record.steps[-1] if record.steps else None
    if last is None:
        return False
    if last.result.terminated and last.result.termination_reason == "success":
        return True
    return bool(last.result.info.get("success", False)) if last.result.info else False


def _model_chunks(record: Any) -> int:
    chunks = len(record.chunks)
    detail = record.termination_detail or ""
    if chunks and any(marker in detail for marker in _SYNTHETIC_STOP_MARKERS):
        chunks -= 1
    return chunks


@dataclass(frozen=True)
class _FnScorer:
    name: str
    fn: Any

    def __call__(self, record: Any, target: Any) -> Any:
        from inspect_robots.scorer import Score

        return Score(value=self.fn(record))


def _ehs_result(record: Any) -> dict:
    # Never sum cumulative snapshots or take the best step: reversing a turn can lose credit.
    if not record.steps:
        return {"total": 0., "partial": 0., "progress": {}}
    return record.steps[-1].result.info["ehsbench"]


def episode_scorers(ehsbench_task: str | None = None) -> list[Any]:
    """The inspect-robots scorers every mrrobo task attaches."""
    scorers = [_FnScorer(SCORE_SUCCESS, _record_success), _FnScorer(SCORE_CHUNKS, _model_chunks)]
    if ehsbench_task is not None:
        from ehsbench.scoring import WEIGHTS
        from ehsbench.tasks import TASKS

        scorers.append(_FnScorer(SCORE_EHS, lambda r: _ehs_result(r)["total"]))
        scorers.append(_FnScorer("lb_ehsbench_partial", lambda r: _ehs_result(r)["partial"]))
        for name in WEIGHTS[TASKS[ehsbench_task].capability]:
            scorers.append(_FnScorer(f"lb_{name}", lambda r, n=name: _ehs_result(r)["progress"].get(n, 0.)))
        return scorers
    for name in SUBTASKS:
        scorers.append(_FnScorer(_SCORE_SUBTASK[name], lambda r, n=name: _latched_subtasks(r)[n]))
    for name in PROGRESS:
        scorers.append(_FnScorer(_SCORE_SUBTASK[name], lambda r, n=name: _last_progress(r, n)))
    return scorers


# --------------------------------------------------------------------------- EvalLog → outcomes


def _is_policy_error(error: str | None) -> bool:
    text = error or ""
    return "LLM tool calls kept failing" in text or "produced no tool call" in text


def outcomes_from_scene_result(sample: Any) -> list[EpisodeOutcome]:
    """One outcome per epoch of an inspect-robots ``SceneResult`` (object or JSON dict)."""
    get = (lambda k, d=None: sample.get(k, d)) if isinstance(sample, Mapping) else (
        lambda k, d=None: getattr(sample, k, d)
    )
    scene_id = get("scene_id")
    metadata = get("scene_metadata") or {}
    seed = metadata.get("seed")
    epochs: Sequence[Mapping[str, Any]] = get("epochs") or ()
    trial_meta: Sequence[Mapping[str, Any]] = get("trial_metadata") or ()
    status = get("status")
    outcomes = []
    n = max(len(epochs), len(trial_meta), 1)
    for i in range(n):
        scores = epochs[i] if i < len(epochs) else {}
        meta = trial_meta[i] if i < len(trial_meta) else {}
        llm_calls = int((meta.get("llm_usage") or {}).get("llm_calls", 0))
        if scores and scores.get(SCORE_SUCCESS) is not None:
            chunks = int(scores.get(SCORE_CHUNKS) or 0)
            ehs = scores.get(SCORE_EHS)
            progress = None
            if ehs is not None:
                progress = {name[3:]: float(value) for name, value in scores.items()
                            if name.startswith("lb_") and value is not None
                            and name not in (SCORE_SUCCESS, SCORE_CHUNKS, SCORE_EHS, "lb_ehsbench_partial")}
            legacy = _SCORE_SUBTASK["nearby"] not in scores  # before the strict test: lb_grasp was the loose check
            outcomes.append(
                EpisodeOutcome(
                    scene_id=scene_id,
                    seed=seed,
                    success=bool(scores[SCORE_SUCCESS]),
                    nearby=bool(scores.get(_SCORE_SUBTASK["grasp" if legacy else "nearby"])),
                    grasp=False if legacy else bool(scores.get(_SCORE_SUBTASK["grasp"])),
                    lift=(progress.get("lift", 0.) >= 1 if progress is not None
                          else bool(scores.get(_SCORE_SUBTASK["lift"]))),
                    ehsbench_score=float(ehs) if ehs is not None else None,
                    ehsbench_progress=progress,
                    ehsbench_partial=float(scores["lb_ehsbench_partial"]) if ehs is not None else None,
                    transport=bool(scores.get(_SCORE_SUBTASK["transport"])),
                    reach=float(scores.get(_SCORE_SUBTASK["reach"]) or 0.0),
                    carry=float(scores.get(_SCORE_SUBTASK["carry"]) or 0.0),
                    llm_calls=llm_calls,
                    malformed_calls=max(0, llm_calls - chunks),
                    status="scored",
                )
            )
            continue
        error = get("error")
        kind = "policy_error" if status == "error" and _is_policy_error(error) else "infra_error"
        outcomes.append(
            EpisodeOutcome(
                scene_id=scene_id,
                seed=seed,
                success=False,
                grasp=False,
                lift=False,
                transport=False,
                llm_calls=llm_calls,
                malformed_calls=POLICY_FAILURE_LIMIT if kind == "policy_error" else 0,
                status=kind,
                error=error,
            )
        )
    return outcomes


def outcomes_from_eval_log(log: Any) -> list[EpisodeOutcome]:
    """Outcomes for every trial in an EvalLog object, a JSON dict, or a path to the log file."""
    if isinstance(log, (str, Path)):
        log = json.loads(Path(log).read_text())
    samples = log["samples"] if isinstance(log, Mapping) else log.samples
    outcomes: list[EpisodeOutcome] = []
    for sample in samples:
        outcomes.extend(outcomes_from_scene_result(sample))
    return outcomes
