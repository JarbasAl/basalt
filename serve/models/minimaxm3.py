"""The MiniMax M3.1 dialect: the model's Jinja chat template (`]~b]` turns closed by `[e~[`), adaptive thinking between
`<mm:think>` and `</mm:think>`, and calls written as XML in which every tag follows the namespace token:

    ]<]minimax[>[<tool_call>
    ]<]minimax[>[<invoke name="f">]<]minimax[>[<p>value]<]minimax[>[</p>]<]minimax[>[</invoke>
    ]<]minimax[>[</tool_call>

An object is a child element a key, an array a child `item` an entry."""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

NS = "]<]minimax[>["
CALL, CALL_END = NS + "<tool_call>", NS + "</tool_call>"
INVOKE_END = NS + "</invoke>"
THINK, THINK_END = "<mm:think>", "</mm:think>"
END = "[e~["
TAG = re.compile(re.escape(NS) + r"<(/?)([^>]*)>")
INVOKE = re.compile(re.escape(NS) + r'<invoke name="([^"]*)">')
HOLD = (CALL, THINK, THINK_END, END)


def _branches(root: dict, schema, depth: int = 0) -> list[dict]:
    """The schemas that describe one value: a schema or the one its local `$ref` names, and the parts of its unions and
    of its `allOf`, flattened."""
    schema = frontend._deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return []
    out = [{k: v for k, v in schema.items() if k not in ("anyOf", "oneOf", "allOf")}]
    for k in ("anyOf", "oneOf", "allOf"):
        for part in schema.get(k) or []:
            out += _branches(root, part, depth + 1)
    return [b for b in out if b]


def _value(children: list, text: str, schema, root: dict):
    """A parameter's XML as its value. The template writes an empty array and an empty object alike, as no text."""
    branches = _branches(root, schema)
    types = set()
    for b in branches:
        t = b.get("type")
        types.update(t if isinstance(t, list) else [t] if t else [])
    if not children:
        if not text and "string" not in types:
            if "array" in types:
                return []
            if "object" in types:
                return {}
        if len(branches) > 1 and any(frontend._text_kinds(b)[0] for b in branches) and not types & {"integer", "number",
                                                                                                    "boolean"}:
            return None if "null" in types and text.strip() == "null" else text
        return frontend._decode_param(text, branches[0] if len(branches) == 1 else {})
    if all(name == "item" for name, _, _ in children) and "object" not in types:
        items = next((b["items"] for b in branches if isinstance(b.get("items"), dict)), {})
        return [_value(c, t, items, root) for _, c, t in children]
    props, rest = {}, {}                              # a property's schemas in every branch: one may only refine another
    for b in branches:
        for name, prop in (b["properties"] if isinstance(b.get("properties"), dict) else {}).items():
            props.setdefault(name, []).append(prop)
        rest = b["additionalProperties"] if isinstance(b.get("additionalProperties"), dict) else rest
    return {name: _value(c, t, {"anyOf": props[name]} if name in props else rest, root) for name, c, t in children}


def arguments(body: str, props: dict, root: dict) -> dict:
    """The arguments between a call's `invoke` tags, typed by `props`, the parameter schemas of a tool, whose `$ref`s
    start at `root`."""
    stack: list = [["", [], ""]]                      # name, children, text
    at = 0
    for tag in TAG.finditer(body):
        stack[-1][2] += body[at:tag.start()]
        at = tag.end()
        if not tag[1]:
            stack.append([tag[2], [], ""])
        elif len(stack) > 1 and stack[-1][0] == tag[2]:
            name, children, text = stack.pop()
            stack[-1][1].append((name, children, text))
        else:
            stack[-1][2] += tag[0]                    # a close of nothing open is part of the value
    return {name: _value(children, text, props.get(name) or {}, root) for name, children, text in stack[0][1]}


class MiniMaxParser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call"; a tail that may still be the
    start of a marker is held back. A call is reported when its `invoke` closes."""

    def __init__(self, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"                        # the model opens its own thinking block
        self.buf = ""
        self.raw = ""                                 # the current call block's text so far
        self.stream_tools = stream_tools
        self.props = {t.get("name"): frontend._tool_properties(t) for t in tools or []}
        self.roots = {t.get("name"): t.get("parameters") or {} for t in tools or []}
        self.lead = True                              # nothing of the answer written yet: newlines are format
        self.calls_seen = False
        self.forced_name = ""

    def set_forced_opening(self, opening: str) -> None:
        found = INVOKE.search(opening)
        self.forced_name = found[1] if found else ""
        self.state, self.buf = "call", opening.removeprefix(CALL)

    def _say(self, out: list, upto: int) -> None:
        text, self.buf = self.buf[:upto], self.buf[upto:]
        if self.state == "content" and self.lead:
            text = text.lstrip("\n")
            self.lead = not text
        if text:
            out.append(Event(self.state, text))

    def _text(self, out: list) -> bool:
        """Advance reasoning or the answer; True when a marker changed the state."""
        marks = [THINK_END] if self.state == "reasoning" else [THINK, THINK_END] + ([CALL] if self.props else [])
        found = min(((self.buf.find(m), m) for m in marks if m in self.buf), default=None)
        if found is None:
            self._say(out, len(self.buf) - frontend.hold_back(self.buf, HOLD))
            return False
        at, mark = found
        self._say(out, at)
        self.buf = self.buf[len(mark):]
        if mark == THINK:
            self.state = "reasoning"
        elif mark == THINK_END:
            self.state = "content"
        else:
            self.state, self.calls_seen = "call", True
        return True

    def _call(self, out: list) -> bool:
        end, block_end = self.buf.find(INVOKE_END), self.buf.find(CALL_END)
        if block_end >= 0 and (end < 0 or block_end < end):
            self.buf = self.buf[block_end + len(CALL_END):]
            self.state, self.lead = "content", True
            return True
        if end < 0:
            return False
        body, self.buf = self.buf[:end], self.buf[end + len(INVOKE_END):]
        found = INVOKE.search(body)
        if not found or (self.forced_name and found[1] != self.forced_name):
            return True
        call = ToolCall(found[1], arguments(body[found.end():], self.props.get(found[1]) or {},
                                             self.roots.get(found[1]) or {}))
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call))
        out.append(Event("tool_call", call=call))
        return True

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self._call(out) if self.state == "call" else self._text(out):
            pass
        return out

    def finish(self) -> list:
        """End of generation: flush what is held. A call cut off mid-way is dropped."""
        out: list = []
        if self.state == "call":
            self.state, self.buf = "content", ""
        self._say(out, len(self.buf))
        return out


class _Renderer:
    """The model's template; with thinking off the reply's prompt ends in `</mm:think>`, as the template writes a turn
    without thinking."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        off = kwargs.pop("enable_thinking", None) is False
        if tools:
            tools = [{"type": "function", "function": t} for t in tools]
        text = self.inner.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        return text + THINK_END if off and add_generation_prompt else text


class MiniMaxM3(Dialect):
    name = "minimax-m3"
    stop_texts = (END,)
    tool_grammar = False
    reasoning_close = THINK_END
    call_newlines = 0
    image_pad = "]<]image[>["
    image_start = ""
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)          # the template keeps every turn's thinking
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MiniMaxParser(tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + "\n" + NS + ('<invoke name="%s">' % name if name else "<invoke name=\"")
