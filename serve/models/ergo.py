"""The Amazon Ergo dialect (architecture gqamoe, GGUF `ergo`): the model's Jinja chat template, `Label<ctrl0>...<ctrl100>`
turns, a reasoning block `<ctrl1>...<ctrl2>` in every reply, and calls `<ctrl3>{"name":..,"arguments":..}<ctrl4>`.

The control tokens are read by id (marked_controls), so the same characters written as text are text."""
from __future__ import annotations

import json

from serve.models import Dialect
from serve.models.qwen import _Renderer
from serve import frontend
from serve.frontend import Event, ToolCall

THINK, THINK_END, CALL, CALL_END, TURN_END = "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"
_MARKS = {THINK_END: "\udc02", CALL: "\udc03", CALL_END: "\udc04"}
_TEXT = str.maketrans({mark: tag for tag, mark in _MARKS.items()})


class ErgoParser:
    """Incremental parser of a reply. `state` is "reasoning", "content" or "call". Each marker is one character (the
    Detokenizer's mark of its control token), so nothing is held back."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.tools_offered = {t["name"] for t in tools or [] if t.get("name")}
        self.stream_tools = stream_tools

    def _emit(self, out: list, kind: str, text: str) -> None:
        if text:
            out.append(Event(kind, text.translate(_TEXT)))

    def _end_call(self, out: list) -> None:
        try:
            body = json.loads(self.buf)
        except ValueError:
            body = None
        name, args = (body.get("name"), body.get("arguments")) if isinstance(body, dict) else (None, None)
        if name in self.tools_offered and isinstance(args, dict):
            call = ToolCall(name, args)
            if self.stream_tools:
                out.append(Event("tool_start", call=ToolCall(name, {}, call.id)))
                out.append(Event("tool_args", json.dumps(args, ensure_ascii=False, separators=(",", ":")), call=call))
            out.append(Event("tool_call", call=call))
        else:                                 # not a call of a tool on offer: the text as the model wrote it
            self._emit(out, "content", CALL + self.buf + CALL_END)

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self.buf:
            end = _MARKS[{"reasoning": THINK_END, "content": CALL, "call": CALL_END}[self.state]]
            at = self.buf.find(end)
            if self.state == "call":
                if at < 0:
                    break
                rest, self.buf = self.buf[at + 1:], self.buf[:at]
                self._end_call(out)
                self.buf, self.state = rest, "content"
                continue
            self._emit(out, self.state, self.buf if at < 0 else self.buf[:at])
            if at < 0:
                self.buf = ""
            else:
                self.buf = self.buf[at + 1:]
                self.state = "content" if self.state == "reasoning" else "call"
        return out

    def finish(self, capped: bool = False) -> list:
        """End of generation. A call that is still open is dropped when the token cap ended it, else sent as text."""
        out = self.feed("")
        if self.state == "call" and not capped:
            self._emit(out, "content", CALL + self.buf)
        self.buf, self.state = "", "content"
        return out


class Ergo(Dialect):
    name = "ergo"
    marked_controls = (THINK_END, CALL, CALL_END)
    stop_texts = (TURN_END, "<eos>")
    reasoning_close = THINK_END
    call_newlines = 0
    capped_finish = True
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    # chat_template.jinja: tools and several calls per turn, system turns, every assistant turn's reasoning kept, a
    # thinking switch and no effort levels
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs: dict) -> dict:
        """The template reads `enable_thinking` alone; the other thinking switches are not its own."""
        return {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "preserve_reasoning")}

    def template(self, source):
        return _Renderer(source)

    def control_mark(self, tag):
        return _MARKS[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return ErgoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + ('{"name":%s,"arguments":' % json.dumps(name) if name else '{"name":"')
