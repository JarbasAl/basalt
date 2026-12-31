"""The Ling 3.3 Flash dialect: the release's chat template and GLM's parser with a newline between the call's parts.
Text only."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.ling import Ling

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "ling33_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}}}]
REPLY = ("Sum it.</think>Here.\n<tool_call>add\n<arg_key>a</arg_key>\n<arg_value>2</arg_value>\n"
         "<arg_key>b</arg_key>\n<arg_value>x < y</arg_value>\n</tool_call>")


class LingDialect(unittest.TestCase):
    def test_the_gguf_architecture_selects_it(self):
        self.assertIsInstance(dialect_for("bailingmoe3"), Ling)

    def test_a_reply_fed_one_character_at_a_time(self):
        parser = Ling().parser(True, TOOLS)
        events = [e for c in REPLY for e in parser.feed(c)] + parser.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Sum it.")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Here.")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("add", {"a": 2, "b": "x < y"})])

    def test_the_prompt_opens_or_closes_the_thinking(self):
        dialect = Ling()
        template = dialect.template(TEMPLATE)
        messages = [{"role": "user", "content": "hi"}]
        on = template.render(messages, add_generation_prompt=True, **dialect.template_kwargs({"reasoning_effort": "high"}))
        off = template.render(messages, add_generation_prompt=True, **dialect.template_kwargs({"enable_thinking": False}))
        head = "<role>SYSTEM</role>detailed thinking {}<|role_end|><role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role>\n<think>"
        self.assertEqual(on, head.format("on"))
        self.assertEqual(off, head.format("off") + "</think>")


if __name__ == "__main__":
    unittest.main()
