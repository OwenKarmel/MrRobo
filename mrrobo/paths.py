"""Where MrRobo finds what lives outside the repository.

Everything hangs off one root directory, ``$MRROBO_ROOT``, by default the directory that holds the
main checkout::

    <root>/MrRobo            this repository (its worktrees under .claude/worktrees), .venv, .venv-learner
    <root>/MrRobo/.scratch   caches, temporary files and the simulators' home directory
    <root>/IsaacLab-Arena    Arena checkout with its .venv (the simulator workers' Python)
    <root>/python            uv-managed base CPython the three venvs are built on

``scripts/env.sh`` exports the same paths for shell use. Each can still be overridden on its own.
"""

from __future__ import annotations

import os
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent.parent
"""This checkout: the main one or a worktree."""


def repo() -> Path:
    """The main checkout, also from inside a worktree (``<repo>/.claude/worktrees/<name>``)."""
    if CHECKOUT.parent.name == "worktrees" and CHECKOUT.parent.parent.name == ".claude":
        return CHECKOUT.parents[2]
    return CHECKOUT


def root() -> Path:
    return Path(os.environ.get("MRROBO_ROOT") or repo().parent)


def arena_root() -> Path:
    return Path(os.environ.get("ARENA_ROOT") or root() / "IsaacLab-Arena")


def arena_python() -> str:
    """Python of the simulator workers: ``$MRROBO_ARENA_PYTHON``, else Arena's own venv."""
    return os.environ.get("MRROBO_ARENA_PYTHON") or str(arena_root() / ".venv" / "bin" / "python")


def worker_home() -> str | None:
    """``$HOME`` for simulator workers (``$MRROBO_WORKER_HOME``, set by ``scripts/env.sh``), so Isaac
    Sim's user caches stay under the root; unset: the workers inherit the caller's ``$HOME``."""
    return os.environ.get("MRROBO_WORKER_HOME") or None
