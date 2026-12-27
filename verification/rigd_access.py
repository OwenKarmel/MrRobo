"""Prove Rigd's exact dispatch relation for arbitrary method, path and token validity.

Run with python -m verification.rigd_access. The runtime uses an immutable
finite map's get operation with default None. Its non-denied graph is exactly
the disjunction of key/value equalities below. This includes arbitrary unknown
strings without enumerating a sample of URLs.
"""

from itertools import product
from types import MappingProxyType

from z3 import (
    And,
    Array,
    Bool,
    DeclareSort,
    Or,
    Solver,
    Strings,
    StringSort,
    StringVal,
    sat,
    unsat,
)

from mrrobo.rigd.access import EVENT_FIELDS, ROUTES, authorize, public_event


def _events():
    fields = ("reason", "phase", "bus", "motor")
    if set(EVENT_FIELDS) != set(fields):
        raise AssertionError("unexpected /safety event projection")
    payloads = Array("event", StringSort(), DeclareSort("EventValue"))

    class Event:
        def __contains__(self, key):
            # Unrecognized keys are present too, with arbitrary private data.
            return key not in fields or key in present

        def __getitem__(self, key):
            return payloads[StringVal(key)]

    for mask in product((False, True), repeat=len(fields)):
        present = {key for key, visible in zip(fields, mask, strict=True) if visible}
        result = public_event(Event())
        if type(result) is not dict or set(result) != present:
            raise AssertionError("unexpected public safety fields")
        solver = Solver()
        solver.add(Or(*[result[k] != payloads[StringVal(k)] for k in present]))
        if solver.check() != unsat:
            raise AssertionError("unexpected public safety value")


def verify():
    if type(ROUTES) is not MappingProxyType or authorize != ROUTES.get:
        raise ValueError("runtime dispatch is no longer an immutable exact lookup")

    listener, method, path, command = Strings("listener method path command")
    authenticated = Bool("authenticated")
    entries = []
    for key, value in ROUTES.items():
        role, verb, target, valid = key
        if type(valid) is not bool or not all(
            type(s) is str and s.isascii() for s in (role, verb, target, value)
        ):
            raise ValueError(f"invalid route {key!r}")
        entries.append(
            And(listener == role, method == verb, path == target, authenticated == valid, command == value)
        )

    # Specify the intended authority independently of the route table. A
    # successful request must also dispatch to exactly its canonical target.
    public = And(listener == "tcp", method == "GET", Or(path == "/health", path == "/safety"))
    collect = Or(And(method == "POST", path == "/end"), And(method == "GET", path == "/result"))
    private = Or(
        collect,
        And(method == "GET", path == "/log"),
        And(method == "POST", Or(path == "/judge", path == "/reset", path == "/park", path == "/estop")),
    )
    contract = And(
        command == path,
        Or(
            public,
            And(listener == "collector", collect),
            And(listener == "operator", authenticated, private),
        ),
    )
    solver = Solver()
    solver.add(Or(*entries) != contract)
    status = solver.check()
    if status != unsat:
        raise AssertionError(f"Rigd dispatch mismatch: {status} {solver.model() if status == sat else ''}")
    _events()
    print("Rigd dispatch and public event counterexamples: UNSAT")


if __name__ == "__main__":
    verify()
