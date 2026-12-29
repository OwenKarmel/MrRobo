"""Public assistant transcript for the operator console."""

import json
from pathlib import Path


def record_turn(path: Path, steps: list, reply: bytes) -> None:
    """Mirror public assistant output to the host console, never the worker."""
    try:
        message = json.loads(reply)["choices"][0]["message"]
        calls = [call["function"] for call in message.get("tool_calls") or []]
        steps.append(
            {
                "source": "agent",
                "message": message.get("content"),
                "tool_calls": [
                    {"function_name": call["name"], "arguments": call["arguments"]}
                    for call in calls
                ],
            }
        )
        del steps[:-300]
        draft = path.with_suffix(".tmp")
        draft.write_text(json.dumps({"steps": steps}))
        draft.replace(path)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        # A missing view must not alter the policy reply or the trial outcome.
        return
