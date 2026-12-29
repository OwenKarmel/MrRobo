"""Operator profiles. Only the host process resolves provider credentials."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

PROVIDERS = {
    "chatgpt": "ChatGPT · Codex login",
    "google": "Gemini subscription · Google login",
    "openai": "OpenAI · API key",
    "anthropic": "Anthropic · API key",
    "gemini": "Google Gemini · API key",
    "openrouter": "OpenRouter · API key",
    "custom": "Local / custom · OpenAI compatible",
}
ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}
KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
# Use the desktop's Secret Service via system Python even in a minimal venv.
_SECRET = """
import gi, sys
gi.require_version("Secret", "1")
from gi.repository import Secret
schema = Secret.Schema.new("org.mrrobo.Models", Secret.SchemaFlags.NONE,
                           {"profile": Secret.SchemaAttributeType.STRING})
attrs = {"profile": sys.argv[2]}
if sys.argv[1] == "save":
    if not Secret.password_store_sync(schema, attrs, Secret.COLLECTION_DEFAULT,
            "MrRobo model", sys.stdin.read(), None):
        sys.exit(1)
elif sys.argv[1] == "clear":
    Secret.password_clear_sync(schema, attrs, None)
else:
    print(Secret.password_lookup_sync(schema, attrs, None) or "", end="")
"""


def secret(action, identifier, value=""):
    try:
        return subprocess.run(
            ["/usr/bin/python3", "-I", "-c", _SECRET, action, identifier],
            text=True,
            input=value,
            capture_output=True,
            check=True,
            timeout=45,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError(
            "Unlock the desktop keyring or use a provider environment variable"
        ) from None


def codex_catalog():
    """Use the signed-in client's model capabilities without reading credentials."""
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    try:
        rows = json.loads((home / "models_cache.json").read_text())["models"]
        catalog = {}
        for row in rows:
            if row.get("visibility") == "hide":
                continue
            efforts = [v["effort"] for v in row.get("supported_reasoning_levels", [])]
            tiers = set(row.get("additional_speed_tiers", []))
            tiers.update(t["id"] for t in row.get("service_tiers", []))
            if "priority" in tiers:
                tiers.add("fast")
            catalog[row["slug"]] = {
                "Reasoning": [
                    "",
                    *[v for v in efforts if re.fullmatch("[a-z0-9_-]+", v)],
                ],
                "Speed": ["", *[v for v in ("fast", "ultrafast") if v in tiers]],
            }
        return catalog
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


@dataclass(frozen=True)
class Profile:
    name: str
    provider: str
    model: str
    target: str = ""
    credential: str = ""
    effort: str = ""
    speed: str = ""

    @property
    def url(self):
        return ENDPOINTS.get(self.provider, self.target.rstrip("/"))

    @property
    def label(self):
        label = f"{self.name}  ·  {self.provider} / {self.model or 'default'}"
        if self.effort or self.speed:
            label += f"  ·  {self.effort or 'default'} reasoning  ·  {self.speed or 'default'} speed"
        return label

    def check_settings(self):
        if not (self.effort or self.speed):
            return
        options = codex_catalog().get(self.model)
        if (
            self.provider != "chatgpt"
            or not options
            or self.effort not in options["Reasoning"]
            or self.speed not in options["Speed"]
        ):
            raise ValueError(
                "Model settings unavailable. Press E to review reasoning and speed."
            )

    def validate(self, browse=False):
        if (
            self.provider not in PROVIDERS
            or not self.name.strip()
            or not self.name.isprintable()
        ):
            raise ValueError("Choose a provider and a profile name")
        if self.model and not re.fullmatch(r"[\w][\w.:/@+-]{0,199}", self.model):
            raise ValueError("Enter a model ID without spaces")
        if not self.model and not browse and self.provider not in ("google", "chatgpt"):
            raise ValueError("Enter a model ID or browse models")
        if self.provider == "custom":
            u = urlsplit(self.target)
            local = u.hostname in ("localhost", "127.0.0.1", "::1")
            if (
                not u.hostname
                or u.username is not None
                or u.query
                or u.fragment
                or (u.scheme != "https" and not (local and u.scheme == "http"))
            ):
                raise ValueError(
                    "Use HTTPS or loopback HTTP without credentials or query parameters"
                )
            _ = u.port

    def login(self):
        binary = {"chatgpt": "codex", "google": "agy"}.get(self.provider)
        if not binary:
            raise ValueError("This provider uses an API key")
        if not shutil.which(binary):
            raise ValueError(f"Install {binary} first")
        return ["codex", "login"] if binary == "codex" else ["agy", "acp", "--login"]

    def key(self):
        # Keep stale profiles editable, but never silently substitute another tier at launch.
        self.check_settings()
        if self.provider in ("chatgpt", "google"):
            command = self.login()
            from .account_models import account_env, google_session

            if self.provider == "google":
                with google_session():
                    pass
            else:
                result = subprocess.run(
                    command + ["status"],
                    check=False,
                    env=account_env("chatgpt"),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if (
                    result.returncode
                    or "chatgpt" not in (result.stderr + result.stdout).lower()
                ):
                    raise ValueError("Sign in with ChatGPT first using L")
            return ""
        if self.credential:
            key = secret("read", self.credential)
        elif self.provider == "custom":
            return ""
        else:
            key = os.getenv(KEYS[self.provider])
        if not key:
            raise ValueError(
                "Enter a key or set " + KEYS.get(self.provider, "a new key")
            )
        return key

    def catalog(self, key):
        if self.provider == "chatgpt":
            return list(codex_catalog())
        if self.provider == "google":
            from .account_models import google_session

            with google_session() as session:
                return list(session[2])
        url = self.url + "/models"
        headers = {"Authorization": "Bearer " + key} if key else {}
        if self.provider == "anthropic":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        result = httpx.get(url, headers=headers, timeout=15, trust_env=False)
        result.raise_for_status()
        data = result.json()
        return sorted(m["id"] for m in data["data"])


def config_file():
    return (
        Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
        / "mrrobo/models.json"
    )


def load():
    path = config_file()
    if not path.exists():
        return {}, None
    data = json.loads(path.read_text())
    profiles = {}
    for item in data["profiles"]:
        p = Profile(**item)
        p.validate()
        profiles[p.name] = p
    return profiles, profiles.get(data["active"])


def store(profiles, active):
    path = config_file()
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(
            {
                "active": active.name if active else None,
                "profiles": [asdict(p) for p in profiles.values()],
            },
            f,
            indent=2,
        )
    Path(f.name).replace(path)
