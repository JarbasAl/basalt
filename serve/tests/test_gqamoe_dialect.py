"""The Step 3.7 Flash dialect: the release's chat template rendered with the server's Jinja settings, its effort mapped
from the frontend's, and the reply parsed into reasoning, answer and calls. Text only: no engine, no pack."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.gqamoe import BOS, GqaMoe

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "gqamoe_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}]


def render(messages, tools=None, **kwargs):
    d = GqaMoe()
    return d.template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **d.template_kwargs(kwargs))


class Registry(unittest.TestCase):
    def test_both_architecture_names_select_it(self):
        for arch in ("gqamoe", "step35"):
            self.assertIsInstance(dialect_for(arch), GqaMoe)


class Template(unittest.TestCase):
    def test_the_prompt_opens_with_bos_and_an_open_reasoning_block(self):
        self.assertEqual(render(MESSAGES), BOS + "<|im_start|>system\nReasoning: medium\n\nBe brief.<|im_end|>\n"
                         "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n")

    def test_effort_is_a_line_of_the_system_turn_and_off_is_low(self):
        head = BOS + "<|im_start|>system\nReasoning: {}\n\nBe brief.<|im_end|>\n"
        self.assertTrue(render(MESSAGES, reasoning_effort="high").startswith(head.format("high")))
        off = render(MESSAGES, enable_thinking=False)
        self.assertTrue(off.startswith(head.format("low")))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think>\n"))

    def test_the_frontends_levels_map_to_the_templates(self):
        self.assertEqual([GqaMoe().effort_level(v) for v in ("minimal", "low", "medium", "high", "max")],
                         ["low", "low", "medium", "high", "high"])

    def test_tools_are_listed_in_the_system_turn(self):
        prompt = render(MESSAGES, tools=TOOLS)
        self.assertIn('"name": "get_weather"', prompt)
        self.assertIn("<function=example_function_name>", prompt)


class Parser(unittest.TestCase):
    def test_a_reply_splits_into_reasoning_answer_and_call(self):
        p = GqaMoe().parser(thinking=True, tools=[t["function"] for t in TOOLS])
        events = p.feed("think\n</think>\n\nLooking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                        "</parameter>\n</function>\n</tool_call>") + p.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning").strip(), "think")
        self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), "Looking.")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("get_weather", {"city": "Paris"})])


if __name__ == "__main__":
    unittest.main()
