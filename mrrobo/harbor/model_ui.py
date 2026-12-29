"""Curses model picker. Available only between trials."""

import curses
import subprocess
import tempfile
from dataclasses import replace
from uuid import uuid4

import httpx

from . import models
from .account_models import account_env
from .model_bridge import probe

MANUAL = object()
ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    subprocess.SubprocessError,
    httpx.HTTPError,
)


def draw(screen, heading, items, index, footer, status=""):
    height, width = screen.getmaxyx()
    screen.erase()

    def line(row, text, bold=False):
        try:
            screen.addnstr(
                row,
                2,
                "".join(c if c.isprintable() else " " for c in text),
                max(1, width - 4),
                curses.A_BOLD if bold else 0,
            )
        except curses.error:
            pass

    line(0, "◆ MrRobo   /   " + heading, True)
    count = max(1, height - 8)
    first = max(0, index - count + 1)
    for row, item in enumerate(items[first : first + count]):
        selected = first + row == index
        line(row + 2, ("▸ " if selected else "  ") + item, selected)
    line(height - 5, status, True)
    for i, hint in enumerate(footer):
        line(height - 3 + i, hint)
    screen.refresh()


def read(screen, keypress):
    key = keypress(screen)
    if key == "paste":
        text = ""
        while True:
            k = keypress(screen)
            if k == "pasted":
                return ("paste", text)
            if isinstance(k, str) and len(k) == 1:
                text += k
    return key


def move(index, key, size):
    if key in (curses.KEY_UP, "k"):
        return max(0, index - 1)
    if key in (curses.KEY_DOWN, "j"):
        return min(size - 1, index + 1)
    return index


def choose(screen, keypress, title, items):
    if not items:
        raise ValueError("No models listed. Enter the model ID manually.")
    index = 0
    query = ""
    while True:
        matches = [s for s in items if query.casefold() in s.casefold()]
        draw(
            screen,
            title,
            matches,
            index,
            ["↑↓ choose   Enter select   Esc cancel"],
            "Filter  " + query + "▏",
        )
        key = read(screen, keypress)
        if key in ("esc", 3):
            return None
        if key == "enter" and matches:
            return matches[index]
        if key in (8, 127, curses.KEY_BACKSPACE):
            query, index = query[:-1], 0
        elif isinstance(key, str) and len(key) == 1:
            query, index = query + key, 0
        elif matches:
            index = move(index, key, len(matches))


def describe(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} · check credentials, quota and model"
    if type(exc) is ValueError:
        return str(exc)
    return f"Connection or profile error · {type(exc).__name__}"


def login(screen, p):
    command = p.login()
    env = account_env(p.provider)
    curses.def_prog_mode()
    curses.endwin()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(command, env=env, cwd=tmp, check=True)
    finally:
        curses.reset_prog_mode()
        curses.flushinp()
        screen.clear()
        screen.refresh()
    p.key()


def edit(screen, keypress, original, profiles, new):
    p = original
    account = p.provider in ("google", "chatgpt")
    fields = {"Name": p.name, "Model ID": p.model}
    catalog = {}
    if p.provider == "chatgpt":
        catalog = models.codex_catalog()
        fields.update(Reasoning=p.effort, Speed=p.speed)
    if p.provider == "custom":
        fields["Base URL"] = p.target
    if not account:
        fields["API key"] = ""
    index = 1
    status = (
        "Leave model blank for the account default"
        if account
        else "Use the provider's model ID"
    )
    while True:
        current = list(fields)[index]
        items = []
        options = catalog.get(
            fields["Model ID"].strip(), {"Reasoning": [""], "Speed": [""]}
        )
        for name, value in fields.items():
            if name == "API key":
                value = (
                    "••••••••"
                    if value
                    else "Saved · blank keeps key"
                    if p.credential
                    else models.KEYS.get(p.provider, "Optional")
                )
            if name in options:
                if value not in options[name]:
                    fields[name] = value = ""
                    status = f"{name} reset to Default for this model"
                value = value.capitalize() or "Default"
                value = f"◀ {value} ▶" if len(options[name]) > 1 else value
            elif name == current:
                value = value[-max(5, screen.getmaxyx()[1] - 25) :] + "▏"
            items.append(f"{name:<12} {value}")
        draw(
            screen,
            models.PROVIDERS[p.provider],
            items,
            index,
            [
                "↑↓ fields   Ctrl+U clear   Ctrl+B browse   Ctrl+S save + select",
                "Esc cancel   "
                + ("Ctrl+L sign in" if account else "Keys saved to desktop keyring")
                + ("   ←→ change model / setting" if p.provider == "chatgpt" else ""),
            ],
            status,
        )
        key = read(screen, keypress)
        if key in ("esc", 3):
            return None
        if key in (curses.KEY_LEFT, curses.KEY_RIGHT) and p.provider == "chatgpt":
            if current == "Name":
                continue
            choices = ["", *catalog] if current == "Model ID" else options[current]
            if len(choices) == 1:
                status = "Choose a listed model with Ctrl+B to see supported settings"
                continue
            value = fields[current]
            pos = choices.index(value) if value in choices else 0
            step = 1 if key == curses.KEY_RIGHT else -1
            fields[current] = choices[(pos + step) % len(choices)]
            status = (
                "Faster speeds may consume more usage"
                if fields["Speed"]
                else "Default uses the Codex client setting"
            )
            continue
        if current in options and key not in (
            curses.KEY_UP,
            curses.KEY_DOWN,
            "enter",
            9,
            21,
            2,
            12,
            19,
        ):
            continue
        if key in (curses.KEY_UP, curses.KEY_DOWN, "enter", 9):
            index = (index + (-1 if key == curses.KEY_UP else 1)) % len(fields)
        elif key in (8, 127, curses.KEY_BACKSPACE):
            fields[current] = fields[current][:-1]
        elif key == 21:
            fields[current] = ""
        elif isinstance(key, tuple):
            fields[current] += key[1]
        elif isinstance(key, str) and len(key) == 1:
            fields[current] += key
        elif key in (2, 12, 19):
            try:
                candidate = replace(
                    p,
                    name=fields["Name"].strip(),
                    model=fields["Model ID"].strip(),
                    effort=fields.get("Reasoning", ""),
                    speed=fields.get("Speed", ""),
                    target=fields.get("Base URL", "").strip().rstrip("/"),
                )
                token = fields.get("API key", "").strip()
                if p.credential and candidate.target != p.target:
                    candidate = replace(candidate, credential="")
                if key == 12:
                    login(screen, candidate)
                    status = "Signed in"
                    continue
                candidate.validate(browse=key == 2)
                if key == 2:
                    available = candidate.catalog(
                        token or ("" if account else candidate.key())
                    )
                    selected = choose(screen, keypress, "MODEL ID", available)
                    if selected:
                        fields["Model ID"] = selected
                    continue
                candidate.check_settings()
                if candidate.name in profiles and (
                    new or candidate.name != original.name
                ):
                    raise ValueError("Profile name already used")
                if token:
                    candidate = replace(candidate, credential=uuid4().hex)
                    models.secret("save", candidate.credential, token)
                updated = dict(profiles)
                if not new:
                    del updated[original.name]
                updated[candidate.name] = candidate
                models.store(updated, candidate)
                if p.credential and candidate.credential != p.credential:
                    models.secret("clear", p.credential)
                return candidate
            except ERRORS as exc:
                status = describe(exc)


def pick(screen, keypress, active, inspect):
    profiles, _ = models.load()
    defaults = [
        models.Profile("ChatGPT", "chatgpt", ""),
        models.Profile("Gemini", "google", ""),
    ]
    entries = list(profiles.values()) + [p for p in defaults if p.name not in profiles]
    index = entries.index(active) if active in entries else 0
    status = "T sends text and a generated square to the provider. Usage may be billed."
    while True:
        p = entries[index]
        labels = [("* " if item == active else "  ") + item.label for item in entries]
        draw(
            screen,
            "MODELS   /   Rigd + Inspect Robots",
            labels,
            index,
            [
                "Enter select   L login   T test   A add   E edit / browse   Esc back",
                "D delete   0 restore defaults"
                + ("" if inspect else "   I manual Harbor model ID"),
            ],
            status,
        )
        key = read(screen, keypress)
        if isinstance(key, str):
            key = key.lower()
        previous = index
        index = move(index, key, len(entries))
        if previous != index:
            status = "T sends a synthetic test to the provider. Usage may be billed."
        try:
            if key in ("esc", 3):
                return active
            if key in ("0", "i") and (key != "i" or not inspect):
                models.store(profiles, None)
                return MANUAL if key == "i" else None
            if key == "l":
                login(screen, p)
                status = "Signed in · T to test"
            if key == "t":
                draw(
                    screen,
                    "TEST CONNECTION",
                    [p.label],
                    0,
                    [],
                    "Checking text, vision and tool calls…",
                )
                status = probe(p)
            if key == "enter":
                models.store({**profiles, p.name: p}, p)
                return p
            if key == "d" and p.name in profiles:
                draw(
                    screen,
                    "DELETE PROFILE",
                    [p.label],
                    0,
                    ["Y confirm   Any other key cancels"],
                )
                k = -1
                while k == -1:
                    k = read(screen, keypress)
                if k in ("y", "Y"):
                    if p.credential:
                        models.secret("clear", p.credential)
                    del profiles[p.name]
                    if active == p:
                        active = None
                    models.store(profiles, active)
                    return active
            if key in ("a", "e"):
                if key == "a":
                    names = {v: k for k, v in models.PROVIDERS.items()}
                    choice = choose(screen, keypress, "PROVIDER", list(names))
                    if not choice:
                        continue
                    provider = names[choice]
                    p = models.Profile(
                        provider,
                        provider,
                        "",
                        "http://127.0.0.1:8000/v1" if provider == "custom" else "",
                    )
                result = edit(
                    screen, keypress, p, profiles, key == "a" or p.name not in profiles
                )
                if result:
                    return result
        except ERRORS as exc:
            status = describe(exc)
