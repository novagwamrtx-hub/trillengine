"""Streaming incremental state-machine parsers for Qwen4, Muse Glimmer 1.5, and Mistral 5 Nano.

Handles arbitrary chunk boundaries (including 1-byte/mid-tag splits) across:
- Qwen4 (`qwen4`): `<think>...</think>` + XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>`
- Muse Glimmer 1.5 (`muse`): reasoning effort mapping (`low/medium/high/xhigh` -> `8/32/256/512`),
  channel extraction (`<|start|>assistant to=self<|message|>...<|eom|>` / `commentary` / `user`),
  and ATEM XML `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`
- Mistral 5 Nano (`mistral5`): `[THINK]...[/THINK]` (or `<think>...</think>`) reasoning blocks,
  `[TOOL_CALLS]` JSON array / `[ARGS]` tool calls, and reasoning effort (`low/high/max`).
"""
from __future__ import annotations

import html
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

MUSE_REASONING_EFFORT_MAP: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}
QWEN4_REASONING_EFFORTS: tuple[str, ...] = ("off", "low", "high", "xhigh")
MISTRAL5_REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")


def map_reasoning_effort(arch: str, effort: str | None) -> int | str | None:
    """Validate and map model-specific reasoning_effort values.

    - Muse Glimmer 1.5: returns integer strength (`low: 8, medium: 32, high: 256, xhigh: 512`).
    - Qwen4: returns validated effort string (`off, low, high, xhigh`, default `high`).
    - Mistral 5 Nano: returns validated effort string (`low, high, max`, default `high`).
    """
    norm = _normalize_arch(arch)
    if norm == "muse":
        key = (effort or "xhigh").strip().lower()
        if key not in MUSE_REASONING_EFFORT_MAP:
            raise ValueError(
                f"Unsupported Muse reasoning_effort={effort!r}. "
                f"Expected one of {tuple(MUSE_REASONING_EFFORT_MAP)}."
            )
        return MUSE_REASONING_EFFORT_MAP[key]
    if norm == "qwen4":
        key = (effort or "high").strip().lower()
        if key not in QWEN4_REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported Qwen4 reasoning_effort={effort!r}. "
                f"Expected one of {QWEN4_REASONING_EFFORTS}."
            )
        return key
    if norm == "mistral5":
        key = (effort or "high").strip().lower()
        if key not in MISTRAL5_REASONING_EFFORTS:
            raise ValueError(
                f"Unsupported Mistral 5 reasoning_effort={effort!r}. "
                f"Expected one of {MISTRAL5_REASONING_EFFORTS}."
            )
        return key
    return effort


def _normalize_arch(arch: str) -> str:
    a = (arch or "").strip().lower()
    if "qwen" in a:
        return "qwen4"
    if "muse" in a or "glimmer" in a:
        return "muse"
    if "mistral" in a or "nemochonk" in a:
        return "mistral5"
    return a


def _longest_marker_prefix_len(text: str, markers: Sequence[str]) -> int:
    """Return length of longest suffix of `text` that is a proper prefix of any marker."""
    if not text:
        return 0
    best = 0
    max_check = min(len(text), max((len(m) for m in markers), default=0) - 1)
    if max_check <= 0:
        return 0
    for marker in markers:
        limit = min(len(marker) - 1, max_check)
        for k in range(limit, best, -1):
            if text.endswith(marker[:k]):
                best = k
                break
    return best


def _find_earliest_marker(text: str, markers: Sequence[str]) -> tuple[int, str | None]:
    best_idx = -1
    best_marker: str | None = None
    for marker in markers:
        idx = text.find(marker)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_marker = marker
    return best_idx, best_marker


def _begins_with(text: str, starts: Sequence[str]) -> bool | None:
    """Does `text` begin with one of `starts`, after any space? None if it is still too short to tell."""
    body = text.lstrip()
    if body.startswith(tuple(starts)):
        return True
    return None if any(s.startswith(body) for s in starts) else False


def _new_call_id(prefix: str = "call") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _coerce_param_value(raw: str) -> Any:
    """Convert XML parameter text to structured JSON values when clearly typed."""
    s = raw
    stripped = raw.strip()
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if stripped == "null":
        return None
    if stripped and (
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
    ):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return s
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", stripped):
        try:
            return int(stripped)
        except ValueError:
            return s
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)\.[0-9]+(?:[eE][+-]?[0-9]+)?", stripped):
        try:
            return float(stripped)
        except ValueError:
            return s
    return s


def _allowed_types(schema: Any) -> set[str]:
    """The JSON types a parameter may have. Empty if its schema does not say."""
    if not isinstance(schema, dict):
        return set()
    kind = schema.get("type")
    found = {kind} if isinstance(kind, str) else set(kind or ())
    for branch in (*(schema.get("anyOf") or ()), *(schema.get("oneOf") or ())):
        found |= _allowed_types(branch)
    return found


def _typed_value(raw: str, schema: Any) -> Any:
    """The value of an XML parameter, which does not show whether `42` or `{"a": 1}` is meant as text.

    The tool's schema does. Without it, a JSON file the model wants to write would reach the tool as an object.
    """
    value, allowed = _coerce_param_value(raw), _allowed_types(schema)
    kinds = {bool: "boolean", int: "integer", float: "number", dict: "object", list: "array", type(None): "null", str: "string"}
    kind = kinds[type(value)]
    fits = kind in allowed or (kind == "integer" and "number" in allowed)
    return raw if "string" in allowed and not fits else value


def _parameters(tools: Sequence[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Parameter schemas by tool name, from `{"type": "function", "function": {...}}` definitions."""
    functions = [t.get("function") or {} for t in tools or ()]
    return {str(f.get("name")): (f.get("parameters") or {}).get("properties") or {} for f in functions}


def _strip_single_boundary_newlines(value: str) -> str:
    """Strip at most one leading and one trailing newline added by Qwen4 XML template."""
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


@dataclass
class ParsedToolCall:
    """Model-agnostic structured tool call extracted by a streaming parser."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=_new_call_id)
    raw_arguments: str | None = None

    @property
    def arguments_json(self) -> str:
        if self.raw_arguments is not None and not self.arguments:
            return self.raw_arguments
        return json.dumps(self.arguments, ensure_ascii=False)

    def to_openai_dict(self, *, index: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }
        if index is not None:
            payload["index"] = index
        return payload

    def to_anthropic_dict(self) -> dict[str, Any]:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": self.arguments,
        }


@dataclass
class ParseEvent:
    """Incremental event emitted from a StreamParser."""

    kind: Literal["content", "reasoning", "tool_call"]
    text: str = ""
    tool_call: ParsedToolCall | None = None
    channel: str | None = None


class StreamParser:
    """Base interface for incremental streaming output parsers.

    A reply may talk about the tags of its own format. So thinking can only open a reply, before anything else was
    said, and a call tag only counts if a call follows. Everything else is text.
    """

    arch: str = "generic"
    _buf: str = ""
    _replied: bool = False  # has the reply said anything yet, thoughts included?

    def _say(self, events: list["ParseEvent"], n: int, channel: str | None = None) -> None:
        """Pass the first `n` characters of the buffer on as text."""
        text, self._buf = self._buf[:n], self._buf[n:]
        if text:
            events.append(ParseEvent(kind="content", text=text, channel=channel))
            self._replied = self._replied or not text.isspace()

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        return [ParseEvent(kind="content", text=chunk)]

    def finish(self) -> list[ParseEvent]:
        return []

    def reset(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Qwen4 Parser (<think>...</think> + XML <tool_call><function=...>)
# ---------------------------------------------------------------------------

_QWEN4_FUNC_RE = re.compile(
    r"<function\s*=\s*([^>\s/]+)\s*>(.*?)</function>",
    re.DOTALL,
)
_QWEN4_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([^>]+?)\s*>(.*?)</parameter>",
    re.DOTALL,
)
_QWEN4_FUNC_START = re.compile(r"\s*<function=([^>\n]+)>\r?\n")
_QWEN4_PARAM_START = re.compile(r"<parameter=([^>\n]+)>\r?\n")
_QWEN4_PARAM_END = re.compile(r"\r?\n</parameter>\r?\n(?=<parameter=[^>\n]+>\r?\n|\Z)")


def _exact_qwen4_call(body: str) -> tuple[str, list[tuple[str, str]]] | None:
    """`(name, [(key, text)])` of a call in the exact format of Qwen's `encoding_qwen4.py`, else None.

    There each parameter starts and ends on a line of its own, so values may mention the tags of the format.
    """
    start, end = _QWEN4_FUNC_START.match(body), body.rfind("</function>")
    if start is None or end < start.end() or body[end + len("</function>") :].strip():
        return None
    pairs, at = [], start.end()
    while at < end:
        key = _QWEN4_PARAM_START.match(body, at, end)
        close = _QWEN4_PARAM_END.search(body, key.end() - 1, end) if key else None
        if key is None or close is None:
            return None
        pairs.append((key.group(1), body[key.end() : close.start()]))
        at = close.end()
    return start.group(1), pairs


def parse_qwen4_tool_block(body: str, parameters: dict[str, dict[str, Any]] | None = None) -> list[ParsedToolCall]:
    """Parse inner body of a Qwen4 `<tool_call>...</tool_call>` block."""
    exact = _exact_qwen4_call(body)
    if exact is not None:
        name, pairs = exact
        types = (parameters or {}).get(name, {})
        return [ParsedToolCall(name=name, arguments={k: _typed_value(v, types.get(k)) for k, v in pairs})]
    # The model strayed from the format. Take what can be understood.
    calls: list[ParsedToolCall] = []
    for fn_match in _QWEN4_FUNC_RE.finditer(body):
        fn_name = fn_match.group(1).strip()
        fn_body = fn_match.group(2)
        types = (parameters or {}).get(fn_name, {})
        args: dict[str, Any] = {}
        for p_match in _QWEN4_PARAM_RE.finditer(fn_body):
            key = p_match.group(1).strip().strip('"').strip("'")
            args[key] = _typed_value(_strip_single_boundary_newlines(p_match.group(2)), types.get(key))
        calls.append(ParsedToolCall(name=fn_name, arguments=args))
    if not calls:
        # Tolerant fallback if JSON tool call is emitted inside <tool_call>
        stripped = body.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                name = str(obj.get("name", "")).strip()
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {}
                if name:
                    calls.append(
                        ParsedToolCall(
                            name=name,
                            arguments=raw_args if isinstance(raw_args, dict) else {},
                        )
                    )
            except json.JSONDecodeError:
                pass
    return calls


class Qwen4StreamParser(StreamParser):
    """Incremental parser for Qwen4 `<think>` reasoning and XML `<tool_call>` blocks."""

    arch = "qwen4"
    _OPEN_THINK = "<think>"
    _CLOSE_THINK = "</think>"
    _OPEN_TOOL = "<tool_call>"
    _CLOSE_TOOL = "</tool_call>"

    def __init__(self, tools: Sequence[dict[str, Any]] | None = None) -> None:
        self._parameters = _parameters(tools)
        self.reset()

    def reset(self) -> None:
        self._state: Literal["content", "reasoning", "tool_call"] = "content"
        self._buf = ""
        self._at_start = False  # of a reasoning block
        self._replied = False

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        self._buf += chunk
        events: list[ParseEvent] = []
        while self._buf:
            if self._state == "content":
                markers = (self._OPEN_TOOL,) if self._replied else (self._OPEN_THINK, self._OPEN_TOOL)
                idx, marker = _find_earliest_marker(self._buf, markers)
                if marker is None:
                    self._say(events, len(self._buf) - _longest_marker_prefix_len(self._buf, markers))
                    break
                self._say(events, idx)
                if marker == self._OPEN_THINK:
                    if not self._replied:
                        self._buf = self._buf[len(marker) :]
                        self._state, self._at_start, self._replied = "reasoning", True, True
                    continue
                is_call = _begins_with(self._buf[len(marker) :], ("<function", "{"))
                if is_call is None:
                    break
                if is_call:
                    self._buf = self._buf[len(marker) :]
                    self._state, self._replied = "tool_call", True
                else:
                    self._say(events, len(marker))
                continue

            if self._state == "reasoning":
                if self._at_start:  # the prompt ends in `<think>`; drop the tag if the model writes it again
                    if self._buf.startswith(self._OPEN_THINK):
                        self._buf = self._buf[len(self._OPEN_THINK) :]
                    elif self._OPEN_THINK.startswith(self._buf):
                        break
                    self._at_start = False
                    continue
                idx = self._buf.find(self._CLOSE_THINK)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        events.append(ParseEvent(kind="reasoning", text=before))
                    self._buf = self._buf[idx + len(self._CLOSE_THINK) :]
                    self._state = "content"
                    continue
                hold = _longest_marker_prefix_len(self._buf, (self._CLOSE_THINK,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            # tool_call state: wait for closing </tool_call>
            idx = self._buf.find(self._CLOSE_TOOL)
            if idx != -1:
                body = self._buf[:idx]
                self._buf = self._buf[idx + len(self._CLOSE_TOOL) :]
                self._state = "content"
                calls = parse_qwen4_tool_block(body, self._parameters)
                if calls:
                    for tc in calls:
                        events.append(ParseEvent(kind="tool_call", tool_call=tc))
                else:
                    raw = f"{self._OPEN_TOOL}{body}{self._CLOSE_TOOL}"
                    events.append(ParseEvent(kind="content", text=raw))
                continue
            break
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        if not self._buf:
            return events
        rem = self._buf
        self._buf = ""
        if self._state == "reasoning":
            events.append(ParseEvent(kind="reasoning", text=rem))
        elif self._state == "tool_call":
            calls = parse_qwen4_tool_block(rem, self._parameters)
            if calls:
                for tc in calls:
                    events.append(ParseEvent(kind="tool_call", tool_call=tc))
            else:
                events.append(ParseEvent(kind="content", text=f"{self._OPEN_TOOL}{rem}"))
        else:
            events.append(ParseEvent(kind="content", text=rem))
        self._state = "content"
        return events


# ---------------------------------------------------------------------------
# 2. Muse Glimmer 1.5 Parser (channels + ATEM XML)
# ---------------------------------------------------------------------------

_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]*)"\s*>(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]*)"\s*>(.*?)</atem:parameter>',
    re.DOTALL,
)
_MUSE_HEADER_RE = re.compile(r"(?:assistant\s+)?to=([^\s<]+)")


def parse_atem_tool_block(body: str, parameters: dict[str, dict[str, Any]] | None = None) -> list[ParsedToolCall]:
    """Parse inner body of `<atem:function_calls>...</atem:function_calls>`."""
    calls: list[ParsedToolCall] = []
    for inv in _ATEM_INVOKE_RE.finditer(body):
        fn_name = html.unescape(inv.group(1).strip())
        inv_body = inv.group(2)
        types = (parameters or {}).get(fn_name, {})
        args: dict[str, Any] = {}
        for param in _ATEM_PARAM_RE.finditer(inv_body):
            key = html.unescape(param.group(1))
            # Muse chat template explicitly notes spaces in string values are NOT stripped.
            raw_val = param.group(2)
            # Only strip a single wrapper newline if immediately around XML tags? No:
            # preserve exact whitespace unless it's a JSON scalar/container.
            args[key] = _typed_value(raw_val, types.get(key))
        calls.append(ParsedToolCall(name=fn_name, arguments=args))
    return calls


class MuseStreamParser(StreamParser):
    """Incremental parser for Muse Glimmer 1.5 channels and ATEM XML tool calls.

    Supports:
    - Channel headers: `<|start|>assistant to=self<|message|>...<|eom|>` (reasoning)
      and `to=commentary` / `to=user` (content) and `to=<func>` (tool call)
    - Standalone `<think>...</think>` fallback
    - Standalone or channel-wrapped `<atem:function_calls>...</atem:function_calls>`
    - Reasoning effort validation (`low=8, medium=32, high=256, xhigh=512`)
    """

    arch = "muse"
    _START = "<|start|>"
    _MESSAGE = "<|message|>"
    _EOM = "<|eom|>"
    _EOT = "<|eot|>"
    _OPEN_ATEM = "<atem:function_calls>"
    _CLOSE_ATEM = "</atem:function_calls>"
    _OPEN_THINK = "<think>"
    _CLOSE_THINK = "</think>"

    def __init__(self, reasoning_effort: str | None = "xhigh", tools: Sequence[dict[str, Any]] | None = None) -> None:
        self._parameters = _parameters(tools)
        self.reasoning_effort = reasoning_effort or "xhigh"
        self.reasoning_strength = map_reasoning_effort("muse", self.reasoning_effort)
        self._state: Literal["content", "header", "reasoning", "think", "atem"] = "content"
        self._channel: str | None = None
        self._buf = ""
        self._resume_state: Literal["content", "reasoning"] = "content"

    def reset(self) -> None:
        self._state = "content"
        self._channel = None
        self._buf = ""
        self._resume_state = "content"
        self._replied = False

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        self._buf += chunk
        events: list[ParseEvent] = []
        while self._buf:
            if self._state == "content":
                markers = (self._START, self._OPEN_ATEM, self._EOM, self._EOT)
                if self._channel is None and not self._replied:
                    markers += (self._OPEN_THINK,)
                idx, marker = _find_earliest_marker(self._buf, markers)
                if marker is None:
                    self._say(events, len(self._buf) - _longest_marker_prefix_len(self._buf, markers), self._channel)
                    break
                self._say(events, idx, self._channel)
                if marker == self._OPEN_THINK and self._replied:
                    continue
                if marker == self._OPEN_ATEM:
                    is_call = _begins_with(self._buf[len(marker) :], ("<atem:invoke",))
                    if is_call is None:
                        break
                    if not is_call:
                        self._say(events, len(marker), self._channel)
                        continue
                self._buf = self._buf[len(marker) :]
                if marker == self._START:
                    self._state = "header"
                elif marker == self._OPEN_ATEM:
                    self._resume_state, self._state, self._replied = "content", "atem", True
                elif marker == self._OPEN_THINK:
                    self._state, self._replied = "think", True
                else:
                    # <|eom|> or <|eot|> resets channel back to neutral content
                    self._channel = None
                continue

            if self._state == "header":
                idx = self._buf.find(self._MESSAGE)
                if idx != -1:
                    header_text = self._buf[:idx].strip()
                    self._buf = self._buf[idx + len(self._MESSAGE) :]
                    m = _MUSE_HEADER_RE.search(header_text)
                    channel = m.group(1) if m else header_text
                    self._channel = channel
                    if channel == "self":
                        self._state = "reasoning"
                    else:
                        self._state = "content"
                    continue
                # Guard against an unterminated malformed header running forever
                break

            if self._state == "reasoning":
                # Never trigger structured ATEM tool calls from private `to=self` reasoning (P1.9).
                markers = (self._EOM, self._EOT, self._START)
                idx, marker = _find_earliest_marker(self._buf, markers)
                if idx != -1 and marker is not None:
                    before = self._buf[:idx]
                    if before:
                        events.append(
                            ParseEvent(kind="reasoning", text=before, channel="self")
                        )
                    self._buf = self._buf[idx + len(marker) :]
                    if marker == self._START:
                        self._state = "header"
                    else:
                        self._channel = None
                        self._state = "content"
                    continue
                hold = _longest_marker_prefix_len(self._buf, markers)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(
                        ParseEvent(
                            kind="reasoning",
                            text=self._buf[:emit_len],
                            channel="self",
                        )
                    )
                    self._buf = self._buf[emit_len:]
                break

            if self._state == "think":
                idx = self._buf.find(self._CLOSE_THINK)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        events.append(
                            ParseEvent(kind="reasoning", text=before, channel="self")
                        )
                    self._buf = self._buf[idx + len(self._CLOSE_THINK) :]
                    self._state = "content"
                    continue
                hold = _longest_marker_prefix_len(self._buf, (self._CLOSE_THINK,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(
                        ParseEvent(
                            kind="reasoning",
                            text=self._buf[:emit_len],
                            channel="self",
                        )
                    )
                    self._buf = self._buf[emit_len:]
                break

            # atem state
            idx = self._buf.find(self._CLOSE_ATEM)
            if idx != -1:
                body = self._buf[:idx]
                self._buf = self._buf[idx + len(self._CLOSE_ATEM) :]
                self._state = self._resume_state
                calls = parse_atem_tool_block(body, self._parameters)
                if calls:
                    for tc in calls:
                        events.append(
                            ParseEvent(kind="tool_call", tool_call=tc, channel=self._channel)
                        )
                else:
                    raw = f"{self._OPEN_ATEM}{body}{self._CLOSE_ATEM}"
                    events.append(
                        ParseEvent(kind="content", text=raw, channel=self._channel)
                    )
                continue
            break
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        if not self._buf:
            return events
        rem = self._buf
        self._buf = ""
        if self._state in ("reasoning", "think"):
            events.append(ParseEvent(kind="reasoning", text=rem, channel="self"))
        elif self._state == "atem":
            calls = parse_atem_tool_block(rem, self._parameters)
            if calls:
                for tc in calls:
                    events.append(
                        ParseEvent(kind="tool_call", tool_call=tc, channel=self._channel)
                    )
            else:
                events.append(
                    ParseEvent(kind="content", text=f"{self._OPEN_ATEM}{rem}", channel=self._channel)
                )
        elif self._state == "header":
            events.append(ParseEvent(kind="content", text=f"{self._START}{rem}"))
        else:
            events.append(ParseEvent(kind="content", text=rem, channel=self._channel))
        self._state = "content"
        return events


# ---------------------------------------------------------------------------
# 3. Mistral 5 Nano Parser ([THINK]...[/THINK] + [TOOL_CALLS] JSON / [ARGS])
# ---------------------------------------------------------------------------

def _extract_balanced_json(text: str, start: int) -> tuple[Any, int] | None:
    """Decode one JSON object or array starting at `start` using stdlib JSONDecoder."""
    decoder = json.JSONDecoder()
    try:
        obj, end = decoder.raw_decode(text, start)
        return obj, end
    except json.JSONDecodeError:
        return None


def _try_parse_mistral_tool_calls(buf: str) -> tuple[list[ParsedToolCall], int] | None:
    """Parse Mistral `[TOOL_CALLS]` payload from `buf`.

    Supports:
    - JSON array: `[TOOL_CALLS] [{"name": "fn", "arguments": {...}}, ...]`
    - JSON object: `[TOOL_CALLS] {"name": "fn", "arguments": {...}}`
    - Mistral v11/n4 compact: `[TOOL_CALLS]fn_name[ARGS]{...}`
    Returns `(calls, consumed_len)` if complete, else `None` (wait for more chunks).
    """
    i = 0
    n = len(buf)
    while i < n and buf[i].isspace():
        i += 1
    if i >= n:
        return None

    # JSON array or object form
    if buf[i] in "[{":
        parsed = _extract_balanced_json(buf, i)
        if parsed is None:
            return None
        obj, end = parsed
        items = obj if isinstance(obj, list) else [obj]
        calls: list[ParsedToolCall] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            raw_args = item.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {}
            call_id = str(item.get("id") or _new_call_id())
            if name:
                calls.append(
                    ParsedToolCall(
                        id=call_id,
                        name=name,
                        arguments=raw_args if isinstance(raw_args, dict) else {},
                    )
                )
        return calls, end

    # Compact `name[ARGS]{json}` form (supports optional `[CALL_ID]id`)
    args_marker = "[ARGS]"
    args_idx = buf.find(args_marker, i)
    if args_idx == -1:
        return None
    header = buf[i:args_idx].strip()
    call_id = _new_call_id()
    if "[CALL_ID]" in header:
        name_part, id_part = header.split("[CALL_ID]", 1)
        fn_name = name_part.strip()
        call_id = id_part.strip() or call_id
    else:
        fn_name = header
    j = args_idx + len(args_marker)
    while j < n and buf[j].isspace():
        j += 1
    if j >= n:
        return None
    parsed = _extract_balanced_json(buf, j)
    if parsed is None:
        return None
    obj, end = parsed
    args = obj if isinstance(obj, dict) else {"value": obj}
    return [ParsedToolCall(id=call_id, name=fn_name, arguments=args)], end


def _could_be_mistral_call(buf: str) -> bool:
    """Can the text behind `[TOOL_CALLS]` still become a call: JSON, or a name in front of `[ARGS]`?"""
    body = buf.lstrip()
    return not body or body[0] in "[{" or re.fullmatch(r"[\w.:/-]{1,256}\s*", body.split("[", 1)[0]) is not None


class Mistral5StreamParser(StreamParser):
    """Incremental parser for Mistral 5 Nano reasoning blocks and `[TOOL_CALLS]` JSON."""

    arch = "mistral5"
    _OPEN_THINK_BR = "[THINK]"
    _CLOSE_THINK_BR = "[/THINK]"
    _OPEN_THINK_XML = "<think>"
    _CLOSE_THINK_XML = "</think>"
    _TOOL_CALLS = "[TOOL_CALLS]"

    def __init__(self, reasoning_effort: str | None = "high") -> None:
        self.reasoning_effort = str(map_reasoning_effort("mistral5", reasoning_effort))
        self.reset()

    def reset(self) -> None:
        self._state: Literal["content", "think_br", "think_xml", "tool_calls"] = "content"
        self._buf = ""
        self._replied = False

    def feed(self, chunk: str) -> list[ParseEvent]:
        if not chunk:
            return []
        self._buf += chunk
        events: list[ParseEvent] = []
        while self._buf:
            if self._state == "content":
                markers = (self._TOOL_CALLS,)
                if not self._replied:
                    markers += (self._OPEN_THINK_BR, self._OPEN_THINK_XML)
                idx, marker = _find_earliest_marker(self._buf, markers)
                if marker is None:
                    self._say(events, len(self._buf) - _longest_marker_prefix_len(self._buf, markers))
                    break
                self._say(events, idx)
                if marker != self._TOOL_CALLS and self._replied:
                    continue
                self._buf = self._buf[len(marker) :]
                self._replied = True
                self._state = {self._OPEN_THINK_BR: "think_br", self._OPEN_THINK_XML: "think_xml"}.get(marker, "tool_calls")
                continue

            if self._state in ("think_br", "think_xml"):
                closer = (
                    self._CLOSE_THINK_BR
                    if self._state == "think_br"
                    else self._CLOSE_THINK_XML
                )
                idx = self._buf.find(closer)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        events.append(ParseEvent(kind="reasoning", text=before))
                    self._buf = self._buf[idx + len(closer) :]
                    self._state = "content"
                    continue
                hold = _longest_marker_prefix_len(self._buf, (closer,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ParseEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            # tool_calls state
            parsed = _try_parse_mistral_tool_calls(self._buf)
            if parsed is None:
                if _could_be_mistral_call(self._buf):
                    break
                events.append(ParseEvent(kind="content", text=self._TOOL_CALLS))
                self._state = "content"
                continue
            calls, consumed = parsed
            for tc in calls:
                events.append(ParseEvent(kind="tool_call", tool_call=tc))
            self._buf = self._buf[consumed:]
            self._state = "content"
        return events

    def finish(self) -> list[ParseEvent]:
        events: list[ParseEvent] = []
        if not self._buf:
            return events
        rem = self._buf
        self._buf = ""
        if self._state in ("think_br", "think_xml"):
            events.append(ParseEvent(kind="reasoning", text=rem))
        elif self._state == "tool_calls":
            parsed = _try_parse_mistral_tool_calls(rem)
            if parsed is not None:
                for tc in parsed[0]:
                    events.append(ParseEvent(kind="tool_call", tool_call=tc))
                tail = rem[parsed[1] :]
                if tail:
                    events.append(ParseEvent(kind="content", text=tail))
            else:
                events.append(ParseEvent(kind="content", text=f"{self._TOOL_CALLS}{rem}"))
        else:
            events.append(ParseEvent(kind="content", text=rem))
        self._state = "content"
        return events


def make_parser(
    arch: str, *, reasoning_effort: str | None = None, tools: Sequence[dict[str, Any]] | None = None
) -> StreamParser:
    """Instantiate the appropriate streaming parser for `arch`. `tools` are the definitions the model was given."""
    norm = _normalize_arch(arch)
    if norm == "qwen4":
        return Qwen4StreamParser(tools)
    if norm == "muse":
        return MuseStreamParser(reasoning_effort=reasoning_effort, tools=tools)
    if norm == "mistral5":
        return Mistral5StreamParser(reasoning_effort=reasoning_effort)
    return StreamParser()
