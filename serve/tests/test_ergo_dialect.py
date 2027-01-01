"""The Amazon Ergo dialect: the release's chat template rendered with the server's Jinja settings, and the reply parsed
by the control tokens' marks into reasoning, answer and calls. Text only: no engine, no pack."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.ergo import Ergo

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "ergo_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}]


def render(messages, tools=None, **kwargs):
    d = Ergo()
    return d.template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **d.template_kwargs(kwargs))


def marked(text):
    d = Ergo()
    for tag in d.marked_controls:
        text = text.replace(tag, d.control_mark(tag))
    return text


class Template(unittest.TestCase):
    def test_the_prompt_opens_a_reasoning_block_and_off_closes_it(self):
        head = "System<ctrl0>Be brief.<ctrl100>\nUser<ctrl0>Weather in Paris?<ctrl100>\nAssistant<ctrl0><ctrl1>"
        self.assertEqual(render(MESSAGES, reasoning_effort="high"), head)
        self.assertEqual(render(MESSAGES, enable_thinking=False), head + "<ctrl2>")

    def test_tools_end_the_system_turn(self):
        prompt = render(MESSAGES, tools=TOOLS)
        self.assertIn('Be brief.\nThe tool definition is:\n\n```json\n[{"type":"function","function":{"name":"get_weather"',
                      prompt)

    def test_the_architecture_selects_it(self):
        self.assertIsInstance(dialect_for("ergo"), Ergo)


class Parser(unittest.TestCase):
    def test_a_reply_splits_into_reasoning_answer_and_call(self):
        p = Ergo().parser(thinking=True, tools=TOOLS)
        reply = marked('think<ctrl2>Looking.<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>')
        events = [e for c in reply for e in p.feed(c)] + p.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "think")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Looking.")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("get_weather", {"city": "Paris"})])

    def test_the_tags_written_as_text_stay_text(self):
        p = Ergo().parser(thinking=False, tools=TOOLS)
        events = p.feed('say <ctrl3> like that') + p.finish()
        self.assertEqual("".join(e.text for e in events), "say <ctrl3> like that")


if __name__ == "__main__":
    unittest.main()
