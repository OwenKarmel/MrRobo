"""Exercise the installed EHSBench scorer through the embodiment, Inspect scorers and outcome codec."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("ehsbench")
pytest.importorskip("inspect_robots")

from ehsbench.scoring import EpisodeScorer
from ehsbench.tasks import TASKS
from mrrobo.embodiments.ehsbench import EHSBenchEmbodiment, scene_spec
from mrrobo.reward import EpisodeOutcome, episode_reward, outcomes_from_eval_log
from mrrobo.tasks.inspect_task import build_task
from tests.test_ehsbench_oracle import KinematicEnv


@pytest.mark.parametrize("task", TASKS)
def test_shared_reward_survives_eval_and_worker_json(task):
    spec = scene_spec(task)
    env = KinematicEnv(task)
    adapter = EHSBenchEmbodiment(spec, env=env, cameras=False)
    adapter.reset(NS(metadata={"seed": 0}, instruction=spec.instruction))
    state = env.state()
    source = EpisodeScorer(task, env.layout, state)
    target = "cap" if env.spec.capability == "open" else "vessel"
    record = NS(steps=[], chunks=[], termination_detail="")
    action = NS(data=np.zeros(12))
    def step(_):
        return NS(state=state, success=won, terminated=won, truncated=not won and i == 9)
    env.step = step
    for i in range(10):
        won = False
        arm = state.arms["right"]
        arm.contacts[target] = (1., 1.)
        arm.pinch_pos = state.objects[target].pos.copy()
        if env.spec.capability == "lift":
            state.objects["vessel"].pos[2] = env.layout.vessel_pos[2] + .075
        gold = source.update(state)
        result = adapter.step(action)
        assert result.info["ehsbench"] == gold.as_dict()
        record.steps.append(NS(result=result))
    assert result.truncated and 0 < gold.total <= .5
    assert sum(s.result.reward for s in record.steps) == pytest.approx(gold.total)
    scorers = build_task(spec, [0]).scorer
    def outcome():
        scores = {fn.name: fn(record, None).value for fn in scorers}
        sample = dict(scene_id=task, scene_metadata={"seed": 0}, epochs=[scores])
        parsed, = outcomes_from_eval_log({"samples": [sample]})
        return EpisodeOutcome.from_json(json.loads(json.dumps(parsed.to_json())))
    o = outcome()
    assert o.ehsbench_progress == gold.progress
    assert o.ehsbench_partial == gold.partial
    assert episode_reward(o) == o.partial_score == o.closer_score == gold.total
    assert episode_reward(o, "binary") == 0
    assert episode_reward(o, "success_tiebreak") == pytest.approx(.1 * gold.total)
    won = True
    result = adapter.step(action)
    record.steps.append(NS(result=result))
    assert episode_reward(outcome()) == 1.
    assert result.reward == pytest.approx(1. - gold.total)


def test_training_worker_routes_and_reuses_bench():
    from mrrobo.train.worker import worker_embodiment
    spec = scene_spec("lift_tube")
    first = worker_embodiment(None, spec)
    assert isinstance(first, EHSBenchEmbodiment)
    assert worker_embodiment(first, spec) is first
    second = worker_embodiment(first, scene_spec("open_bottle"))
    assert second.task_id == "open_bottle"
