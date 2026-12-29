"""Operator selection and provider routing for the Rigd console."""

import json
import shutil
from dataclasses import asdict

from . import models

NATIVE = "mrrobo.harbor.native_agent:NativeAgent"
TERMINUS = "terminus-2"
CLIENTS = {
    "chatgpt": "codex",
    "openai": "codex",
    "anthropic": "claude",
    "google": "agy",
    "gemini": "gemini",
}
GUIDE = (
    "Operate only through the rig MCP tools. shell executes a fresh command inside "
    "the robot container in /workspace. Use view_image for container images. "
    "Do not use host files or host commands. Follow the robot instructions below.\n\n"
)


def preference():
    path = models.config_file().with_name("harness")
    return (
        TERMINUS if path.exists() and path.read_text().strip() == TERMINUS else NATIVE
    )


def save(value):
    path = models.config_file().with_name("harness")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(value + "\n")


def selected(args):
    return next(
        (args[i + 1] for i, k in enumerate(args) if k in ("-a", "--agent")), NATIVE
    )


def resolve(args, profile):
    if profile is None:
        name = next(
            (args[i + 1] for i, k in enumerate(args) if k in ("-m", "--model")), ""
        )
        provider, sep, model = name.partition("/")
        if not sep:
            model = name
            provider = next(
                (
                    v
                    for k, v in (
                        ("astra", "chatgpt"),
                        ("gpt-6.2-astra", "chatgpt"),
                        ("claude", "anthropic"),
                        ("gemini", "gemini"),
                        ("gpt", "openai"),
                        ("codex", "openai"),
                    )
                    if name.lower().startswith(k)
                ),
                "",
            )
        profile = models.Profile("Manual", provider, model)
    if profile.provider not in CLIENTS:
        raise ValueError(
            "No native agent for this provider. Press H for Terminus 2 or M to change model."
        )
    profile.validate()
    return profile


def prepare(args, profile):
    if any(
        k.partition("=")[0] in ("--ak", "--ae", "--agent-env", "--agent-kwarg")
        for k in args
    ):
        raise ValueError("Native mode does not accept agent overrides")
    p = resolve(args, profile)
    client = CLIENTS[p.provider]
    if not shutil.which(client):
        raise ValueError(f"Install {client} or press H for Terminus 2")
    p.key()
    return json.dumps(asdict(p))
