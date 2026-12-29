"""Host-only editing of the operator-authored part of a guarded task."""

import curses
import tempfile
from pathlib import Path

from mrrobo.rigd.scene import valid_task_name

from . import physical_prompt
from .agentic_tasks import generate
from .recipes import verify_sources


def save(root, source, original, name, prompt):
    if not prompt.strip():
        raise ValueError("Enter task instructions first")
    if verify_sources(source) != "rig-real":
        raise ValueError("Choose a guarded hardware task")
    path = source / "instruction.md"
    if path.read_text() != original:
        raise ValueError("Task changed on disk. Cancel and reopen it.")
    prompt = prompt.rstrip()
    if not prompt:
        raise ValueError("Enter task instructions first")
    if name is None:
        # Preserve the task identity, generated verifier and all other files.
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            draft = Path(tmp) / "instruction.md"
            draft.write_text(physical_prompt.render(prompt), encoding="utf-8")
            draft.replace(path)
        return source
    if not valid_task_name(name):
        raise ValueError(
            "Use 1–64 letters, digits, underscores or hyphens. Start with a letter or digit."
        )
    target = root / name
    if target.exists() or target.is_symlink():
        raise ValueError("Name already used. Choose another.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        draft = Path(tmp) / "task"
        generate(draft, "rig-real", name, instruction=prompt)
        verify_sources(draft)
        draft.rename(target)
    return target


def edit(screen, root, source, create, read_key):
    original = (source / "instruction.md").read_text()
    name = "" if create else None
    prompt = "" if create else physical_prompt.task_text(original)
    naming = create
    pos = 0 if create else len(prompt)
    error = ""
    paste = False
    while True:
        height, width = screen.getmaxyx()
        cols = max(1, width - 6)
        screen.erase()

        def draw(y, text, bold=False, width=width):
            try:
                screen.addnstr(
                    y, 2, text, max(1, width - 4), curses.A_BOLD if bold else 0
                )
            except curses.error:
                pass

        draw(
            0,
            "NEW PHYSICAL TASK" if create else "EDIT TASK  /  " + source.name,
            True,
        )
        field = name if naming else prompt
        marked = field[:pos] + "▏" + field[pos:]
        draw(2, "Name   " + (marked if naming else name or source.name), naming)
        draw(4, "Task text", not naming)
        rows = []
        cursor = 0
        for line in (prompt if naming else marked).split("\n"):
            for i in range(0, max(len(line), 1), cols):
                part = line[i : i + cols]
                if "▏" in part:
                    cursor = len(rows)
                rows.append(part)
        count = max(1, height - 10)
        start = max(0, cursor - count + 1)
        for i, line in enumerate(rows[start : start + count]):
            draw(5 + i, line)
        draw(
            height - 4,
            error or "Shared by Rigd and Inspect Robots on physical hardware.",
            True,
        )
        draw(height - 3, "Ctrl+S save and review    Esc cancel    Ctrl+U clear field")
        draw(
            height - 2,
            "Enter next field / newline    ← → move"
            + ("    Tab switch field" if create else ""),
        )
        screen.refresh()
        key = read_key(screen)
        if key in ("paste", "pasted"):
            paste = key == "paste"
            continue
        if not paste and key in ("esc", 3):
            return None
        if not paste and key == 19:
            try:
                return save(root, source, original, name, prompt)
            except (ValueError, OSError) as exc:
                error = str(exc)
            continue
        if not paste and create and (key == 9 or (naming and key == "enter")):
            naming = not naming
            pos = len(name if naming else prompt)
            continue
        if key == curses.KEY_LEFT:
            pos = max(0, pos - 1)
        elif key == curses.KEY_RIGHT:
            pos = min(len(field), pos + 1)
        elif key == curses.KEY_HOME:
            pos = 0
        elif key == curses.KEY_END:
            pos = len(field)
        elif key in (8, 127, curses.KEY_BACKSPACE) and pos:
            field = field[: pos - 1] + field[pos:]
            pos -= 1
        elif key == curses.KEY_DC:
            field = field[:pos] + field[pos + 1 :]
        elif not paste and key == 21:
            field, pos = "", 0
        elif key == "enter" and not naming or isinstance(key, str) and len(key) == 1:
            field = field[:pos] + ("\n" if key == "enter" else key) + field[pos:]
            pos += 1
        else:
            continue
        error = ""
        if naming:
            name = field
        else:
            prompt = field
