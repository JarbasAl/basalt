"""The Xing4.1 Flash dialect (the `mladsa` adapter): the release's Jinja chat template, <think> reasoning, and GLM's
call form with its own parameter markers:

    <_bot><think>
    REASONING
    </think>ANSWER<tool_call>NAME<param_key>PARAM</param_key><param_value>VALUE</param_value></tool_call><_end>

A reply ends at `<_end>`, or at the role token that would open the next turn. The template's `enable_thinking` closes
the think block the generation prompt opens; it has no reasoning levels and writes no earlier turn's reasoning.
"""
from __future__ import annotations

from serve import frontend
from serve.models.glm5next import CALL, CALL_END, THINK, THINK_END, Glm5Next, GlmParser

KEY, KEY_END = "<param_key>", "</param_key>"
VALUE, VALUE_END = "<param_value>", "</param_value>"
STOPS = ("<_end>", "<_user>", "<_observation>")


class MlaDsaParser(GlmParser):
    KEY, KEY_END, VALUE, VALUE_END = KEY, KEY_END, VALUE, VALUE_END
    HOLD = (CALL, CALL_END, KEY, KEY_END, VALUE, VALUE_END, THINK, THINK_END) + STOPS


class MlaDsa(Glm5Next):
    name = "mladsa"
    parser_class = MlaDsaParser
    stop_texts = STOPS
    image_pad = image_start = video_pad = video_marker = ""
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        """Every level thinks, `none` is the thinking switch's."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        out.pop("reasoning_effort", None)
        out.pop("preserve_reasoning", None)
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)
