"""Versioned, host-side prompt for guarded physical Rigd tasks."""

import re
from pathlib import Path

VERSION = "1.1"
TEMPLATE = Path(__file__).with_name("rig") / f"physical-v{VERSION}.txt"


def _parts():
    # These are the stable guest names, independent of the host CAN assignments.
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("[the left arm can channel]", "can0")
    text = text.replace("[the right arm can channel]", "can1")
    text = re.sub(r"\[(/dev/video[0-9]+)\]", r"\1", text)
    before, after = text.split("[task text goes here]")
    return before, after


def render(task):
    if not task.strip():
        raise ValueError("Enter task instructions first")
    before, after = _parts()
    return before + task + after


def task_text(prompt):
    """Accept changes only inside the task slot, including multiline text."""
    before, after = _parts()
    if not prompt.startswith(before) or not prompt.endswith(after):
        raise ValueError(f"Physical prompt does not match version {VERSION}")
    task = prompt[len(before) : -len(after)]
    if not task.strip() or render(task) != prompt:
        raise ValueError("Invalid physical task")
    return task
