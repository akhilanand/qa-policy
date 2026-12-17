"""The agent loop and scoring, with a scripted model and a stub graph behind the real MCP server."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp import Client

from policy_qa.agent import AgentError, Answer, PolicyAgent, parse_answer
from policy_qa.evals import Question, mentions, score
from policy_qa.server import build_server


class StubGraph:
    def search(self, query, limit):
        return [{"section_id": "AC-01.3", "text": "Quarterly.", "limit": limit}]

    def policy(self, policy_id):
        return None

    def systems(self):
        return [{"system_id": "payroll", "name": "Payroll"}]

    def system(self, system):
        return {"system_id": "payroll"} if system == "payroll" else None


class ScriptedModel:
    """Stands in for AsyncAnthropic: replays responses and records the requests."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []
        self.messages = self

    async def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self._responses.pop(0)


def reply(stop_reason, *content):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    return SimpleNamespace(stop_reason=stop_reason, content=list(content), usage=usage)


def tool_use(id, name, **arguments):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=arguments)


def final(answer="Every quarter.", answerable=True, citations=("AC-01.3",)):
    body = {"answer": answer, "answerable": answerable, "citations": list(citations)}
    return reply("end_turn", SimpleNamespace(type="text", text=json.dumps(body)))


def ask(model, **options):
    async def run():
        async with Client(build_server(StubGraph())) as mcp:
            return await PolicyAgent(mcp, model, **options).ask("How often?")

    return asyncio.run(run())


def test_server_offers_three_documented_tools():
    async def tools():
        async with Client(build_server(StubGraph())) as mcp:
            return (await mcp.list_tools()).tools

    listed = asyncio.run(tools())
    assert [t.name for t in listed] == ["search_policies", "get_policy", "get_system"]
    assert all(len(t.description) > 200 for t in listed)


def test_parallel_calls_go_back_in_one_message():
    model = ScriptedModel(
        reply(
            "tool_use",
            tool_use("a", "search_policies", query="reviews", limit=99),
            tool_use("b", "get_system", system="payroll"),
        ),
        final(citations=["AC-01.3", "payroll"]),
    )
    result = ask(model)
    assert result.answer == "Every quarter."
    assert result.unsupported_citations == []
    assert [c.name for c in result.tool_calls] == ["search_policies", "get_system"]
    assert (result.input_tokens, result.output_tokens) == (20, 10)

    sent = model.requests[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert [r["tool_use_id"] for r in sent[2]["content"]] == ["a", "b"]
    assert json.loads(sent[2]["content"][0]["content"])["matches"][0]["limit"] == 10


def test_tool_error_reaches_the_model_and_the_run_continues():
    model = ScriptedModel(reply("tool_use", tool_use("a", "get_system", system="hr")), final())
    result = ask(model)
    sent = model.requests[1]["messages"][2]["content"][0]
    assert sent["is_error"] is True
    assert "Known systems: payroll (Payroll)" in sent["content"]
    assert result.tool_calls[0].is_error


def test_citation_no_tool_returned_is_flagged():
    assert ask(ScriptedModel(final(citations=["IR-04.1"]))).unsupported_citations == ["IR-04.1"]


def test_last_turn_switches_tools_off():
    search = reply("tool_use", tool_use("a", "search_policies", query="x"))
    model = ScriptedModel(search, final())
    ask(model, max_turns=2)
    assert [r["tool_choice"]["type"] for r in model.requests] == ["auto", "none"]


def test_local_mode_asks_again_when_the_json_is_bad():
    chatty = reply("end_turn", SimpleNamespace(type="text", text="It is quarterly."))
    model = ScriptedModel(chatty, final())
    assert ask(model, local=True, max_turns=2).answer == "Every quarter."
    first, last = model.requests
    assert "output_config" not in first and "tool_choice" not in first
    assert "tools" in first and "tools" not in last


def test_parse_answer():
    good = {"answerable": True, "answer": "Yes.", "citations": ["AC-01.1"]}
    assert parse_answer(f"Here:\n```json\n{json.dumps(good)}\n```") == good
    assert parse_answer('{"answer": "Yes."}') is None
    assert parse_answer("{oops}") is None
    assert parse_answer("") is None


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_early_stop_is_an_error(reason):
    async def run():
        async with Client(build_server(StubGraph())) as mcp:
            # Caught in here because leaving the client wraps errors in an ExceptionGroup.
            with pytest.raises(AgentError, match=reason):
                await PolicyAgent(mcp, ScriptedModel(reply(reason))).ask("How often?")

    asyncio.run(run())


def test_mentions_matches_whole_words():
    assert mentions("within 5 days.", "5 days")
    assert not mentions("within 15 days", "5 days")
    assert mentions("You can\u2019t.", "can't")


def test_scoring():
    q = Question("q", "lookup", "?", must_include=[["4 hours"]], cite=[["AC-01.4"]])
    assert score(q, Answer("Within 4 hours.", True, ["AC-01.4"])) == []
    assert len(score(q, Answer("Within a day.", True, ["AC-01.1"]))) == 2
    assert score(q, Answer("Not covered.", False, [])) == ["answerable was False, expected True"]

    none = Question("q", "unanswerable", "?", answerable=False)
    assert score(none, Answer("The policies don't say.", False, [])) == []
    assert score(none, Answer("16 weeks.", True, [])) != []
    invented = Answer("Within 4 hours.", True, ["AC-01.4"], unsupported_citations=["AC-01.4"])
    assert score(q, invented) != []
