import threading

import pytest

from mrrobo.train.lockstep import Lockstep


def test_group_retires_lanes_and_renders_without_advancing_time():
    main_thread = threading.get_ident()
    calls = []
    rpc = Lockstep()

    class Sim:
        def reset(self, requests):
            assert threading.get_ident() == main_thread
            assert requests == {0: 1, 1: 1, 2: 1}
            return requests

        def image(self, i):
            assert threading.get_ident() == main_thread
            return (i, len(calls))

        def step(self, actions):
            assert threading.get_ident() == main_thread
            calls.append(actions)
            return {i: n + 1 for i, n in actions.items()}

    def policy(i):
        if i == 3:
            return None
        n = rpc.call(i, "reset", 1)
        for t in range(i + 1):
            if t == i:
                assert rpc.call(i, "image") == (i, t)
            n = rpc.call(i, "step", n)
        return n

    assert rpc.run(4, policy, Sim()) == [2, 3, 4, None]
    assert calls == [{0: 1, 1: 1, 2: 1}, {1: 2, 2: 2}, {2: 3}]


@pytest.mark.parametrize("op", ["image", "reset", "step"])
def test_simulator_failure_unblocks_policies(op):
    rpc = Lockstep()

    class Sim:
        def image(self, i):
            if op == "image":
                raise ValueError(op)

        def reset(self, data):
            if op == "reset":
                raise ValueError(op)
            return data

        def step(self, data):
            raise ValueError(op)

    def policy(i):
        rpc.call(i, "reset")
        if i == 1:
            rpc.call(i, "image")
        rpc.call(i, "step")

    with pytest.raises(ValueError, match=op):
        rpc.run(4, policy, Sim())
