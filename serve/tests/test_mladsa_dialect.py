"""The mladsa (Xing4.1) dialect: the release's chat template and its parameter markers through GLM's parser. Text only."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.mladsa import MlaDsa

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "xing41_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}}}]
REPLY = ("Sum it.</think>Here.<tool_call>add<param_key>a</param_key><param_value>2</param_value>"
         "<param_key>b</param_key><param_value>x < y</param_value></tool_call>")


class MlaDsaDialect(unittest.TestCase):
    def test_the_pack_and_gguf_architectures_select_it(self):
        for arch in ("mladsa", "deepseek32"):
            self.assertIsInstance(dialect_for(arch), MlaDsa)

    def test_a_reply_fed_one_character_at_a_time(self):
        parser = MlaDsa().parser(True, TOOLS)
        events = [e for c in REPLY for e in parser.feed(c)] + parser.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Sum it.")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Here.")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("add", {"a": 2, "b": "x < y"})])

    def test_the_prompt_opens_or_closes_the_thinking(self):
        dialect = MlaDsa()
        template = dialect.template(TEMPLATE)
        messages = [{"role": "user", "content": "hi"}]
        on = template.render(messages, add_generation_prompt=True, **dialect.template_kwargs({"reasoning_effort": "high"}))
        off = template.render(messages, add_generation_prompt=True, **dialect.template_kwargs({"enable_thinking": False}))
        self.assertEqual(on, "<_system><_user>hi<_bot><think>\n")
        self.assertEqual(off, "<_system><_user>hi<_bot></think>")


if __name__ == "__main__":
    unittest.main()
