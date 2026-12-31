"""The MiniMax M3.1 dialect: thinking, XML calls with nested arguments, markers split across deltas."""
import unittest
from types import SimpleNamespace

from serve.models import chat_protocol, dialect_for
from serve.models.minimaxm3 import NS, MiniMaxM3
from serve.service_load import ServiceLoad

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


if __name__ == "__main__":
    unittest.main()
