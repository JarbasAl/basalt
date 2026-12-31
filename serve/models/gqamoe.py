"""The Step 3.7 Flash dialect (architecture gqamoe): the model's Jinja chat template, `<|im_start|>` turns closed by
`<|im_end|>`, a reasoning block the model always opens, and the `<tool_call><function=...>` calls the Qwen family writes."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END

BOS = "<｜begin▁of▁sentence｜>"        # the template writes `{{bos_token}}` first and the tokenizer adds none


class GqaMoe(Qwen):
    name = "gqamoe"
    stop_texts = (IM_END,)
    effort_turn = ""                    # the effort is a line of the system turn the template writes
    video_pad = ""
    video_marker = ""
    none_effort = True                  # thinking cannot be disabled: off renders as low, and the block still opens
    # chat_template.jinja: tools and several calls per turn, a leading system turn, `reasoning_effort`; it drops earlier
    # turns' thinking and has no switch to keep it
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": False}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "xhigh": "high", "max": "high"}.get(level, level)

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.setdefault("reasoning_effort", "medium")   # a request that names none still states a level
        out["bos_token"] = BOS
        return out
