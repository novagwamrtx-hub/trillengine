"""From a chat request to the exact tokens the model was trained on.

1. `from_openai`, `from_anthropic` and `from_responses` bring the three request formats into one: OpenAI chat
   messages whose tool-call arguments are objects. Whatever an agent sends back must survive this step: tool
   results as well as the model's own earlier calls and reasoning.
2. The model's template renders them. Qwen4 and Mistral define their format in code, which `_qwen4` and
   `_mistral_v15` follow; other models ship a Jinja template.
3. The control tokens written by the template become their ids. Everything a user, a file or a tool wrote stays
   plain text. A web page containing `<|im_end|>` or `[/INST]` can therefore neither end a turn nor fake a system
   message, and an agent sees such text exactly as it is.
"""
from __future__ import annotations

import datetime
import json
import re
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

Message = dict[str, Any]
Tools = Optional[list[dict[str, Any]]]

# Two noncharacters, which occur in no real text.
_GUARD = "\ufdd0"  # splits control tokens inside user text
_CUT = "\ufdd1"    # encode what is before and after separately, although no control token divides them
_TEXT_PARTS = ("text", "input_text", "output_text", "summary_text", "reasoning_text")
_EFFORTS = ("off", "low", "medium", "high", "xhigh", "max")
_SUPPORTED_EFFORTS = {
    "qwen4": ("off", "low", "high", "xhigh"),
    "muse_glimmer": ("low", "medium", "high", "xhigh"),
    "mistral5": ("low", "high", "max"),
}


class ChatFormatError(ValueError):
    """The request cannot be expressed in the model's chat format."""


@dataclass(frozen=True)
class ChatPrompt:
    text: str                  # readable form
    ids: Optional[list[int]]   # None if the engine's tokenizer cannot tell control tokens from text
    opening: str               # what the prompt already contains of the reply; the output parser starts with it

    @property
    def payload(self) -> str | list[int]:
        """What to hand to the engine."""
        return self.text if self.ids is None else self.ids


# ---------------------------------------------------------------------------
# Request formats
# ---------------------------------------------------------------------------

def _text(content: Any, joiner: str = "") -> str:
    """The text of a message, whether given as a string or as a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return json.dumps(content, ensure_ascii=False)
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
            continue
        kind = part.get("type") or "text"
        if kind in _TEXT_PARTS:
            out.append(str(part.get("text") or ""))
        elif kind == "refusal":
            out.append(str(part.get("refusal") or ""))
        elif kind == "document" and (part.get("source") or {}).get("type") == "text":
            out.append(str(part["source"].get("data") or ""))
        elif kind not in ("thinking", "redacted_thinking", "tool_use", "tool_result"):
            # The served models are text-only here. Say that something is missing instead of dropping it silently.
            out.append(f"[{kind.removeprefix('input_').removesuffix('_url')}]")
    return joiner.join(out)


def _call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            pass  # a malformed call of the model, sent back by the client
    if not isinstance(arguments, dict):
        arguments = {"arguments": arguments} if arguments is not None else {}
    return {"id": str(call_id or ""), "type": "function", "function": {"name": str(name or ""), "arguments": arguments}}


def from_openai(messages: Iterable[Mapping[str, Any]]) -> list[Message]:
    """Messages of `/v1/chat/completions`."""
    out: list[Message] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        new: Message = {"role": "tool" if role == "function" else role, "content": _text(msg.get("content"))}
        if role == "assistant":
            parts = msg["content"] if isinstance(msg.get("content"), list) else []
            thinking = msg.get("reasoning_content") or msg.get("reasoning") or [
                {"text": p.get("thinking")} for p in parts if isinstance(p, dict) and p.get("type") == "thinking"
            ]
            if _text(thinking):
                new["reasoning_content"] = _text(thinking)
            calls = [(c.get("id"), c.get("function") or {}) for c in msg.get("tool_calls") or []]
            if msg.get("function_call"):
                calls.append(("", msg["function_call"]))
            if calls:
                new["tool_calls"] = [_call(i, fn.get("name"), fn.get("arguments")) for i, fn in calls]
        elif new["role"] == "tool":
            new.update({k: str(msg[k]) for k in ("tool_call_id", "name") if msg.get(k)})
        out.append(new)
    return out


def from_anthropic(system: Any, messages: Iterable[Mapping[str, Any]]) -> list[Message]:
    """`system` and `messages` of `/v1/messages`."""
    blocks = [system] if isinstance(system, str) else [_text([b]) for b in system or []]
    # Claude Code starts with a line holding a checksum that differs in every request. The model has no use for it,
    # and it would make each prompt unique from its first tokens on, so that nothing could ever be reused.
    blocks = [b for b in blocks if b and not b.startswith("x-anthropic-billing-header")]
    out: list[Message] = [{"role": "system", "content": "\n".join(blocks)}] if blocks else []
    for msg in messages:
        role, content = str(msg.get("role") or "user"), msg.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        if role == "assistant":
            new: Message = {"role": role, "content": _text(parts)}
            thinking = "".join(p.get("thinking") or "" for p in parts if p.get("type") == "thinking")
            if thinking:
                new["reasoning_content"] = thinking
            calls = [_call(p.get("id"), p.get("name"), p.get("input")) for p in parts if p.get("type") == "tool_use"]
            if calls:
                new["tool_calls"] = calls
            out.append(new)
            continue
        pending: list[Any] = []
        for part in [*parts, None]:
            is_result = part is not None and part.get("type") == "tool_result"
            if (part is None or is_result) and pending:
                out.append({"role": role, "content": _text(pending, "\n")})
                pending = []
            if is_result:
                out.append({"role": "tool", "tool_call_id": str(part.get("tool_use_id") or ""), "content": _text(part.get("content"), "\n")})
            elif part is not None:
                pending.append(part)
    return out


def from_responses(
    items: str | Iterable[Any], *, earlier: Sequence[Message] = (), lookup: Callable[[str], Optional[dict[str, Any]]] = lambda _: None
) -> list[Message]:
    """`input` of `/v1/responses`, where one assistant turn is spread over several items, behind `earlier` messages.

    `lookup` finds an output item of an earlier response by its id, for clients that refer to it instead of repeating it.
    """
    out = list(earlier)
    if isinstance(items, str):
        return [*out, {"role": "user", "content": items}]

    def turn(*unless: str) -> Message:
        """The assistant message being assembled, or a new one if that already has one of the fields `unless`."""
        if not out or out[-1]["role"] != "assistant" or any(out[-1].get(field) for field in unless):
            out.append({"role": "assistant", "content": ""})
        else:
            out[-1] = dict(out[-1])  # `earlier` belongs to the caller
        return out[-1]

    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type") or ("item_reference" if set(item) == {"id"} else "message")
        if kind == "item_reference":
            found = lookup(str(item.get("id")))
            if found is None:
                raise ChatFormatError(f"Item {item.get('id')!r} is not stored. Send the item itself, or keep responses with store=true.")
            item, kind = found, found["type"]
        if kind == "message":
            role, text = str(item.get("role") or "user"), _text(item.get("content", item.get("text")))
            if role == "assistant":
                turn("tool_calls")["content"] += text
            else:
                out.append({"role": role, "content": text})
        elif kind == "reasoning":
            text = _text(item.get("content")) or _text(item.get("summary"), "\n")
            if text:
                message = turn("content", "tool_calls")
                message["reasoning_content"] = message.get("reasoning_content", "") + text
        elif kind == "function_call":
            message = turn()
            name = f"{item['namespace']}.{item.get('name')}" if item.get("namespace") else item.get("name")
            message["tool_calls"] = [*message.get("tool_calls", ()), _call(item.get("call_id"), name, item.get("arguments"))]
        elif kind == "function_call_output":
            out.append({"role": "tool", "tool_call_id": str(item.get("call_id") or ""), "content": _text(item.get("output"), "\n")})
    return out


def assistant_message(content: str, reasoning: str = "", calls: Iterable[tuple[str, str, Any]] = ()) -> Message:
    """A reply of the model as a message, `calls` being `(id, name, arguments)`."""
    message: Message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    tool_calls = [_call(*call) for call in calls]
    return {**message, "tool_calls": tool_calls} if tool_calls else message


def to_tools(tools: Optional[Iterable[Mapping[str, Any]]]) -> Tools:
    """Tool definitions of all three APIs as `{"type": "function", "function": {...}}`.

    The functions of a namespace stay together in `{"type": "namespace", "name", "description", "tools": [...]}`; calls
    name them `namespace.function`. Tools without a schema run on the vendor's servers (web search, code interpreter)
    and are left out.
    """
    out: list[dict[str, Any]] = []
    for tool in tools or ():
        if isinstance(tool.get("function"), dict):
            out.append(dict(tool))
        elif tool.get("type") == "namespace":
            members = to_tools(tool.get("tools"))
            if members:
                out.append({"type": "namespace", "name": tool.get("name"), "description": tool.get("description") or "", "tools": members})
        elif "input_schema" in tool or tool.get("type") == "function":
            schema = tool.get("input_schema") or tool.get("parameters") or {"type": "object", "properties": {}}
            out.append({"type": "function", "function": {"name": tool.get("name"), "description": tool.get("description") or "", "parameters": schema}})
    return out or None


def flat_tools(tools: Tools) -> list[dict[str, Any]]:
    """All functions, those of namespaces under their full names."""
    out: list[dict[str, Any]] = []
    for tool in tools or ():
        if tool.get("type") != "namespace":
            out.append(tool)
            continue
        for member in tool["tools"]:
            out.append({"type": "function", "function": {**member["function"], "name": f"{tool['name']}.{member['function'].get('name')}"}})
    return out


def to_schema(fmt: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The JSON schema a reply must follow, from the format object of any of the three APIs."""
    kind = (fmt or {}).get("type")
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind != "json_schema":
        return None
    schema = fmt.get("schema") or (fmt.get("json_schema") or {}).get("schema")
    if not isinstance(schema, dict):
        raise ChatFormatError("A json_schema format needs a schema.")
    return schema


def nearest_effort(arch: str, effort: Optional[str]) -> Optional[str]:
    """The model's closest reasoning effort. Clients use one scale for all models, each model knows a part of it."""
    supported = _SUPPORTED_EFFORTS.get(canonical_arch(arch))
    if effort is None or supported is None:
        return effort
    name = {"none": "off", "minimal": "low"}.get(str(effort).strip().lower(), str(effort).strip().lower())
    if name not in _EFFORTS:
        raise ChatFormatError(f"Unsupported reasoning_effort={effort!r}. Expected one of {supported}.")
    rank = _EFFORTS.index(name)
    return min(supported, key=lambda e: (abs(_EFFORTS.index(e) - rank), -_EFFORTS.index(e)))


def canonical_arch(arch: str) -> str:
    low = (arch or "").strip().lower()
    for name, marks in (("qwen4", ("qwen",)), ("muse_glimmer", ("muse", "glimmer")), ("mistral5", ("mistral", "nemochonk"))):
        if any(m in low for m in marks):
            return name
    return low


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _jinja(source: str, bos: str) -> Callable[..., str]:
    """Compile a Hugging Face chat template, with the additions `transformers` makes to Jinja."""
    try:
        import jinja2.ext
        import jinja2.sandbox
    except ImportError as exc:
        raise RuntimeError("Chat templates need jinja2: pip install 'trill-engine[server]'") from exc

    class Generation(jinja2.ext.Extension):
        """`{% generation %}` marks what the assistant wrote. That matters for training only."""

        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    def fail(message: str) -> None:
        raise ChatFormatError(message)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )
    env.globals["raise_exception"] = fail
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    template = env.from_string(source)

    def render(messages: list[Message], tools: Tools, effort: Optional[str], schema: Optional[dict[str, Any]]) -> str:
        options: dict[str, Any] = {} if effort is None else {"reasoning_effort": effort}
        if schema is not None:
            options["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        try:
            return template.render(messages=messages, tools=tools, add_generation_prompt=True, bos_token=bos, **options)
        except jinja2.TemplateError as exc:
            raise ChatFormatError(str(exc)) from exc

    return render


def _in_call_order(messages: list[Message]) -> list[Message]:
    """Sort each run of tool results like the calls they answer. They arrive in the order in which they finished."""
    out: list[Message] = []
    order: dict[str, int] = {}
    run: list[Message] = []
    for msg in [*messages, None]:
        if msg is not None and msg["role"] == "tool":
            run.append(msg)
            continue
        if all(m.get("tool_call_id") in order for m in run):
            run.sort(key=lambda m: order[m["tool_call_id"]])
        out += run
        run = []
        if msg is not None:
            if msg["role"] == "assistant":
                order = {}
                for i, call in enumerate(msg.get("tool_calls") or ()):
                    order.setdefault(call["id"], i)
            out.append(msg)
    return out


_QWEN4_TOOLS = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{_CUT}%s</tools>\n\n"
    f"If you choose to call a function, use exactly this format:\n<tool_call>\n{_CUT}<function={{function-name}}>\n"
    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
)


def _with_schema(messages: list[Message], schema: Optional[dict[str, Any]]) -> list[Message]:
    """For models without a format of their own for this: ask for the schema in the words Muse was trained with."""
    if schema is None:
        return messages
    first = next((i for i, m in enumerate(messages) if m["role"] not in ("system", "developer")), len(messages))
    wish = f"In your final response to the user's latest message the output must adhere to the following json schema: {_json(schema)}"
    return [*messages[:first], {"role": "system", "content": wish}, *messages[first:]]


def _qwen4(messages: list[Message], tools: Tools, effort: Optional[str], schema: Optional[dict[str, Any]]) -> str:
    """Qwen's reference encoder (`encoding_qwen4.py`). It encodes each piece of data by itself, hence the cuts."""
    out = [f"<|im_start|>system\n{_CUT}Reasoning effort is set to {effort or 'high'}."]
    if tools:
        out.append(f"{_CUT}\n\n{_CUT}" + _QWEN4_TOOLS % "".join(f"{_json(t)}{_CUT}\n{_CUT}" for t in tools))
    out.append("<|im_end|>\n")
    for msg in _in_call_order(_with_schema(messages, schema)):
        role = "system" if msg["role"] == "developer" else msg["role"]
        if role != "assistant":
            out.append(f"<|im_start|>{role}\n{_CUT}{msg['content']}{_CUT}" + ("\n" if role == "tool" else "") + "<|im_end|>\n")
            continue
        out.append(f"<|im_start|>assistant\n<think>{msg.get('reasoning_content', '').strip()}</think>{msg['content'].strip()}")
        for call in msg.get("tool_calls") or ():
            out.append(f"<tool_call>\n{_CUT}<function={call['function']['name']}>\n")
            for key, value in call["function"]["arguments"].items():
                out.append(f"<parameter={key}>\n{value if isinstance(value, str) else _json(value)}\n</parameter>\n")
            out.append("</function>\n</tool_call>")
        out.append("<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
    return "".join(out)


def _mistral_v15(messages: list[Message], tools: Tools, effort: Optional[str], schema: Optional[dict[str, Any]]) -> str:
    """What mistral-common produces for tokenizer version v15 (Mistral 5 Nano)."""
    first = next((i for i, m in enumerate(messages) if m["role"] not in ("system", "developer")), len(messages))
    out = ["<s>", *(f"[SYSTEM_PROMPT]{m['content']}[/SYSTEM_PROMPT]" for m in messages[:first])]
    if tools:
        fields = lambda f: {"name": f.get("name"), "description": f.get("description") or "", "parameters": f.get("parameters") or {}}  # noqa: E731
        out.append(f"[AVAILABLE_TOOLS]{_json([{'type': 'function', 'function': fields(t['function'])} for t in tools])}[/AVAILABLE_TOOLS]")
    settings = {**({"json_schema": schema} if schema is not None else {}), "reasoning_effort": effort or "high"}
    out.append(f"[MODEL_SETTINGS]{_json(settings)}[/MODEL_SETTINGS]")
    previous = ""
    for msg in _in_call_order(messages[first:]):
        role, content = msg["role"], msg["content"]
        if role == "tool":
            out.append(f"[TOOL_RESULTS]{content}[/TOOL_RESULTS]")
        elif role == "user" and previous == "user":
            out[-1] = f"{out[-1].removesuffix('[/INST]')}\n\n{content}[/INST]"
        elif role == "user":
            out.append(f"[INST]{content}[/INST]")
        elif role == "assistant":
            thinking = msg.get("reasoning_content")
            out.append(f"[THINK]{thinking}[/THINK]{content}" if thinking else content.rstrip(" "))
            out += [f"[TOOL_CALLS]{c['function']['name']}[ARGS]{_json(c['function']['arguments'])}" for c in msg.get("tool_calls") or ()]
            out.append("</s>")
        else:
            out.append(f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]")
        previous = role
    return "".join(out)


def _plain(messages: list[Message], tools: Tools, effort: Optional[str], schema: Optional[dict[str, Any]]) -> str:
    """For models nothing is known about."""
    head = ([f"[reasoning_effort={effort}]"] if effort else []) + ([f"[tools={_json(tools)}]"] if tools else [])
    return "\n".join([*head, *(f"{m['role']}: {m['content']}" for m in _with_schema(messages, schema)), "assistant:"])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_BRACKETED = r"<\|[^<>|\s]+\|>"
_REMEMBERED_TOKENS = 2_000_000  # 8 MB


class ChatFormat:
    """The chat format of one model."""

    def __init__(self, arch: str, *, tokenizer: Any = None, model_dir: Optional[Path] = None) -> None:
        self.arch = canonical_arch(arch)
        control = getattr(tokenizer, "control", None)
        self._tokenizer = tokenizer if control and hasattr(tokenizer, "encode_plain") else None
        if self._tokenizer is not None:
            self._tokenizer.encode_plain("warm-up")  # some prepare a second vocabulary on first use, which takes a second
        self._control: Mapping[str, int] = control or {}
        # Thousands of reserved tokens look like `<|name|>`. Matching the shape and looking the name up is far
        # quicker than trying each of them at every `<` of a long prompt.
        special = [t for t in self._control if not re.fullmatch(_BRACKETED, t) and not t.startswith("<SPECIAL_")]
        names = "|".join([_BRACKETED, *(re.escape(t) for t in sorted(special, key=len, reverse=True))])
        self._tokens = re.compile(f"{_CUT}|{names}")
        # Muse's template defuses user text by rewriting every `<|`, which would alter code. Guarded text needs no
        # defusing, and the guard also keeps the template from recognising it.
        self._risky = re.compile(rf"{names}|<\||<image>|<video>")
        self._render = self._template(model_dir)
        # Agents send the whole conversation again with every request, so remember the tokens of each piece.
        self._pieces: dict[str, array] = {}  # least recently used first
        self._remembered = 0

    def _template(self, model_dir: Optional[Path]) -> Callable[..., str]:
        if self.arch in ("qwen4", "mistral5"):
            return _qwen4 if self.arch == "qwen4" else _mistral_v15
        places = [Path(model_dir) / name for name in ("chat_template.jinja", "tokenizer-compat/chat_template.jinja")] if model_dir else []
        for path in [*places, Path(__file__).with_name("templates") / f"{self.arch}.jinja"]:
            if path.is_file():
                return _jinja(path.read_text(encoding="utf-8"), "<|begin_of_text|>" if self.arch == "muse_glimmer" else "")
        return _plain

    def _guard(self, value: Any) -> Any:
        """Split everything in caller-supplied text that would read as a control token."""
        if isinstance(value, str):
            clean = value.replace(_GUARD, "").replace(_CUT, "")
            return self._risky.sub(lambda m: m.group()[0] + _GUARD + m.group()[1:], clean)
        if isinstance(value, dict):
            return {self._guard(k): self._guard(v) for k, v in value.items()}
        return [self._guard(v) for v in value] if isinstance(value, list) else value

    def render(
        self,
        messages: list[Message],
        tools: Tools = None,
        effort: Optional[str] = None,
        schema: Optional[dict[str, Any]] = None,
        *,
        continue_last: bool = False,
    ) -> ChatPrompt:
        """The prompt for the next reply. `continue_last`: a last message of the assistant is the beginning of that reply."""
        begun = messages[-1] if continue_last and messages and messages[-1]["role"] == "assistant" and messages[-1]["content"] else None
        if begun is not None and not begun.get("tool_calls"):
            messages = messages[:-1]
        else:
            begun = None
        if self.arch != "muse_glimmer":
            tools = flat_tools(tools) or None
        rendered = self._render(self._guard(messages), self._guard(tools), nearest_effort(self.arch, effort), self._guard(schema))
        opening = {"muse_glimmer": "<|start|>assistant", "qwen4": rendered.rpartition("<|im_start|>assistant\n")[2]}.get(self.arch, "")
        if begun is not None:
            if self.arch == "qwen4":  # what is already said comes behind the thoughts, so there are none
                rendered, opening = rendered.removesuffix(opening) + "<think></think>", "<think></think>"
            elif self.arch == "muse_glimmer":
                rendered, opening = f"{rendered} to=user<|message|>", f"{opening} to=user<|message|>"
            rendered += self._guard(begun["content"])
        text = rendered.replace(_GUARD, "").replace(_CUT, "")
        return ChatPrompt(text, self._encode(rendered) if self._tokenizer is not None else None, opening)

    def _encode(self, rendered: str) -> list[int]:
        ids: list[int] = []
        start = 0
        for match in self._tokens.finditer(rendered):
            token = self._control.get(match.group())
            if token is None and match.group() != _CUT:
                continue  # looks like a control token, but this model has none of that name
            ids += self._encode_text(rendered[start : match.start()])
            if token is not None:
                ids.append(token)
            start = match.end()
        ids += self._encode_text(rendered[start:])
        return ids

    def _encode_text(self, text: str) -> Sequence[int]:
        if not text:
            return ()
        ids = self._pieces.pop(text, None)
        if ids is None:
            # Without a guard there is nothing to misread, and the regular tokenizer is the faster one.
            ids = array("i", self._tokenizer.encode_plain(text.replace(_GUARD, ""), safe=_GUARD not in text))
            self._remembered += len(ids)
        self._pieces[text] = ids
        while self._remembered > _REMEMBERED_TOKENS:
            self._remembered -= len(self._pieces.pop(next(iter(self._pieces))))
        return ids


__all__ = [
    "ChatFormat",
    "ChatFormatError",
    "ChatPrompt",
    "assistant_message",
    "canonical_arch",
    "flat_tools",
    "from_anthropic",
    "from_openai",
    "from_responses",
    "nearest_effort",
    "to_schema",
    "to_tools",
]
