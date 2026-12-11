"""Robot backends for :mod:`mrrobo.robotd`; see :func:`make_backend`."""

from __future__ import annotations

from typing import Any

BACKENDS = ("fake", "arena", "rebot")


def make_backend(kind: str, **options: Any) -> Any:
    if kind == "fake":
        from mrrobo.robotd.backends.fake import FakeBackend

        return FakeBackend(**options)
    if kind == "arena":
        from mrrobo.robotd.backends.arena import ArenaBackend

        return ArenaBackend(**options)
    if kind == "rebot":
        from mrrobo.robotd.backends.rebot import ReBotBackend

        return ReBotBackend.from_config(**options)
    raise ValueError(f"unknown backend {kind!r}; one of {BACKENDS}")
