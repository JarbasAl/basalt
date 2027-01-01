"""The Ling 3.3 Flash dialect (the `glm5next` adapter, GGUF architecture `bailingmoe3`): the release's Jinja chat
template, <think> reasoning, and GLM's call form with a newline between its parts, which GLM's parser reads:

    <role>ASSISTANT</role>
    <think>REASONING</think>ANSWER
    <tool_call>NAME
    <arg_key>PARAM</arg_key>
    <arg_value>VALUE</arg_value>
    </tool_call><|role_end|>

The template's own `enable_thinking` switches the thinking off; it has no reasoning levels.
"""
from __future__ import annotations

from serve import frontend
from serve.models.glm5next import CALL, CALL_END, KEY, KEY_END, THINK, THINK_END, VALUE, VALUE_END, Glm5Next, GlmParser

STOPS = ("<|role_end|>", "<|endoftext|>")


class LingParser(GlmParser):
    HOLD = (CALL, CALL_END, KEY, KEY_END, VALUE, VALUE_END, THINK, THINK_END) + STOPS


class Ling(Glm5Next):
    name = "ling"
    parser_class = LingParser
    stop_texts = STOPS
    image_pad = image_start = video_pad = video_marker = ""
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """Every level thinks, `none` is the thinking switch's."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return level

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        out.pop("reasoning_effort", None)
        if "preserve_reasoning" in out:
            out["preserve_thinking"] = out.pop("preserve_reasoning")
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)
