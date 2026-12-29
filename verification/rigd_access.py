"""Prove Rigd's exact dispatch relation for arbitrary method, path and token validity.

Run with python -m verification.rigd_access. The runtime uses an immutable
finite map's get operation with default None. Its non-denied graph is exactly
the disjunction of key/value equalities below. This includes arbitrary unknown
strings without enumerating a sample of URLs.
"""

from types import MappingProxyType

from z3 import And, Bool, Or, Solver, Strings, sat, unsat

from mrrobo.rigd.access import ROUTES, authorize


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
    public = And(listener == "tcp", method == "GET", path == "/health")
    collect = Or(And(method == "POST", path == "/end"), And(method == "GET", path == "/result"))
    private = Or(
        collect,
        And(method == "GET", Or(path == "/log", path == "/safety")),
        And(method == "POST", Or(path == "/judge", path == "/reset", path == "/park", path == "/hold",
                                 path == "/cancel", path == "/release", path == "/estop")),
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
    print("Rigd dispatch counterexamples: UNSAT")


if __name__ == "__main__":
    verify()
