"""Parse Qwen3.5's XML tool-call format into OpenAI ``tool_calls``.

Qwen3.5 emits::

    <tool_call>
    <function=move_to>
    <parameter=targets>
    {"x": 0.5}
    </parameter>
    </function>
    </tool_call>
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


@dataclass(frozen=True)
class ParsedCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ParsedOutput:
    content: str | None
    calls: tuple[ParsedCall, ...]
    well_formed: bool
    """One parseable call to an offered tool with its required parameters and nothing after it."""
    problems: tuple[str, ...] = field(default=())


def _param_types(tools: list[dict[str, Any]] | None) -> dict[str, tuple[dict[str, str], list[str]]]:
    out: dict[str, tuple[dict[str, str], list[str]]] = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        types = {k: str(v.get("type", "")) for k, v in props.items()}
        out[fn["name"]] = (types, list(params.get("required") or []))
    return out


def _coerce(raw: str, declared: str) -> Any:
    if declared == "string":
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_tool_calls(text: str, tools: list[dict[str, Any]] | None = None) -> ParsedOutput:
    schema = _param_types(tools)
    problems: list[str] = []
    calls: list[ParsedCall] = []
    first = text.find("<tool_call>")
    content = (text if first < 0 else text[:first]).strip() or None
    last_end = -1
    for match in _CALL.finditer(text):
        name, body = match.group(1), match.group(2)
        types, required = schema.get(name, ({}, []))
        args = {k: _coerce(v, types.get(k, "")) for k, v in _PARAM.findall(body)}
        if tools is not None and name not in schema:
            problems.append(f"unknown tool {name!r}")
        missing = [r for r in required if r not in args]
        if missing:
            problems.append(f"{name}: missing {missing}")
        calls.append(ParsedCall(name, args))
        last_end = match.end()
    if first >= 0 and not calls:
        problems.append("unparseable <tool_call>")
    if not calls and first < 0:
        problems.append("no tool call")
    if len(calls) > 1:
        problems.append("more than one tool call")
    if calls and text[last_end:].strip():
        problems.append("text after the tool call")
    return ParsedOutput(content=content, calls=tuple(calls), well_formed=not problems, problems=tuple(problems))
