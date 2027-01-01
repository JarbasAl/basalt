"""The MiniMax M3.1 dialect: thinking, XML calls with nested arguments, markers split across deltas."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.models import chat_protocol, dialect_for
from serve.models.minimaxm3 import NS, MiniMaxM3
from serve.service_load import ServiceLoad
from serve.service_prompt import ServicePrompt

TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"},
    "where": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}}}}}}]

CALL = (f'{NS}<tool_call>\n{NS}<invoke name="f">{NS}<city>Porto{NS}</city>{NS}<days>3{NS}</days>'
        f'{NS}<where>{NS}<ids>{NS}<item>1{NS}</item>{NS}<item>2{NS}</item>{NS}</ids>{NS}</where>{NS}</invoke>\n'
        f'{NS}</tool_call>')


def run(text, step, tools=TOOLS):
    parser = MiniMaxM3().parser(True, tools)
    events = []
    for i in range(0, len(text), step):
        events += parser.feed(text[i:i + step])
    return events + parser.finish()


def joined(events, kind):
    return "".join(e.text for e in events if e.kind == kind)


class MiniMaxDialectTest(unittest.TestCase):
    def test_template_reads_tools_wrapped(self):
        """The model's template writes each tool from `tool.function`."""
        template = MiniMaxM3().template("{% for tool in tools %}{{ tool.function | tojson }}{% endfor %}")
        self.assertEqual('{"name": "now", "parameters": {}}',
                         template.render([], tools=[{"name": "now", "parameters": {}}]))

    def test_tools_ask_for_no_grammar(self):
        """The engine has no tool-call grammar for this model and refuses a request that asks for one."""
        svc = SimpleNamespace(grammar_engine=True, grammar=True, dialect=MiniMaxM3())
        tools = [{"name": "now", "parameters": {}}]
        self.assertIsNone(ServiceLoad.grammar_for(svc, tools, None, tools, None))
        self.assertEqual({"kind": "json_object"},
                         ServiceLoad.grammar_for(svc, None, None, None, {"type": "json_object"}))

    def test_pick(self):
        self.assertEqual(chat_protocol({"tokenizer.ggml.pre": "minimax-m2"}), "minimax-m3")
        self.assertIsInstance(dialect_for("gqamoe", protocol="minimax-m3"), MiniMaxM3)
        self.assertNotIsInstance(dialect_for("gqamoe"), MiniMaxM3)

    def test_thinking_answer_and_call(self):
        for step in (1, 7, 1000):
            events = run(f"<mm:think>plan</mm:think>Sure.{CALL}", step)
            self.assertEqual((joined(events, "reasoning"), joined(events, "content")), ("plan", "Sure."), step)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("f", {"city": "Porto", "days": 3, "where": {"ids": [1, 2]}})], step)

    def test_no_thinking(self):
        events = run("</mm:think>Hello", 3)
        self.assertEqual((joined(events, "reasoning"), joined(events, "content")), ("", "Hello"))

    def test_cut_call_is_dropped(self):
        events = run(CALL[:60], 5)
        self.assertEqual([e for e in events if e.kind == "tool_call"], [])
        self.assertEqual(joined(events, "content"), "")

    def test_arguments_written_by_the_released_template_come_back(self):
        """Every value the model's own template writes for a call is read back as it was."""
        props = {"empty_list": {"type": "array", "items": {"type": "string"}}, "empty_object": {"type": "object"},
                 "item_object": {"type": "object", "properties": {"item": {"type": "integer"}}},
                 "maybe": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]},
                 "blank": {"type": "string"}, "flag": {"type": "boolean"}}
        args = {"empty_list": [], "empty_object": {}, "item_object": {"item": 4}, "maybe": [5], "blank": "",
                "flag": True, "untyped_list": [1, 2], "untyped_text": "plain text"}
        source = (Path(__file__).parent / "fixtures" / "minimaxm3_chat_template.jinja").read_text()
        text = MiniMaxM3().template(source).render(
            [{"role": "user", "content": "go"},
             {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": args}}]}],
            add_generation_prompt=False)
        call = text[text.rindex(f"{NS}<tool_call>"):]
        events = run(call, 1000, [{"name": "f", "parameters": {"type": "object", "properties": props}}])
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [args])

    def test_declared_strings_stay_text_in_every_schema_form(self):
        """Maps, references and `allOf` declare a string as well as `properties` does."""
        params = {"type": "object", "$defs": {
            "User": {"type": "object", "properties": {"id": {"type": "string"}, "age": {"type": "integer"},
                                                      "boss": {"anyOf": [{"$ref": "#/$defs/User"}, {"type": "null"}]}}},
            "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, {"type": "string"}]}},
            "properties": {"headers": {"type": "object", "additionalProperties": {"type": "string"}},
                           "counts": {"type": "object", "additionalProperties": {"type": "integer"}},
                           "users": {"type": "array", "items": {"$ref": "#/$defs/User"}},
                           "code": {"allOf": [{"type": "string"}, {"minLength": 1}]},
                           "nested": {"type": "object", "properties": {"code": {"allOf": [{"type": "string"}]}}},
                           "refined": {"type": "object", "properties": {"v": {"type": "string"}},
                                       "allOf": [{"properties": {"v": {"minLength": 1}}}]},
                           "loop": {"$ref": "#/$defs/Loop"}, "lost": {"$ref": "#/$defs/None"}}}
        args = {"headers": {"a": "1e3", "b": "true"}, "counts": {"a": 2}, "code": "5", "nested": {"code": "7"}, "refined": {"v": "5"},
                "users": [{"id": "null", "age": 3, "boss": {"id": "12", "age": 4, "boss": None}}], "loop": "1",
                "lost": "text"}

        def xml(value):
            if isinstance(value, dict):
                return "".join(f"{NS}<{k}>{xml(v)}{NS}</{k}>" for k, v in value.items())
            if isinstance(value, list):
                return "".join(f"{NS}<item>{xml(v)}{NS}</item>" for v in value)
            return "null" if value is None else str(value)

        call = f'{NS}<tool_call>\n{NS}<invoke name="f">{xml(args)}{NS}</invoke>\n{NS}</tool_call>'
        events = run(call, 1000, [{"name": "f", "parameters": params}])
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [args])

    def test_thinking_off_closes_the_block_in_the_prompt(self):
        template = MiniMaxM3().template("P")
        self.assertEqual(("P</mm:think>", "P", "P"),
                         (template.render([], enable_thinking=False), template.render([], enable_thinking=True),
                          template.render([], add_generation_prompt=False, enable_thinking=False)))

    def test_newlines_before_the_answer_are_format(self):
        events = run("<mm:think>a</mm:think>\n\nHello\n\nthere", 1)
        self.assertEqual(joined(events, "content"), "Hello\n\nthere")

    def test_a_forced_call_of_another_tool_is_dropped(self):
        tools = TOOLS + [{"name": "g", "parameters": {"type": "object", "properties": {}}}]
        parser = MiniMaxM3().parser(True, tools)
        parser.set_forced_opening(MiniMaxM3().forced_opening("f"))
        events = parser.feed(f'{NS}</invoke>\n{NS}<invoke name="g">{NS}</invoke>\n{NS}</tool_call>') + parser.finish()
        self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["f"])

    def test_a_named_tool_without_a_grammar_takes_the_unguarded_opening(self):
        class Dialect(MiniMaxM3):
            def unguarded_opening(self, name, tools):
                return "unguarded " + name

        svc = SimpleNamespace(grammar_engine=True, grammar=True, dialect=Dialect())
        choice = {"type": "function", "function": {"name": "f"}}
        self.assertEqual("unguarded f", ServicePrompt.chat_tools(svc, choice, TOOLS)[2])


if __name__ == "__main__":
    unittest.main()
