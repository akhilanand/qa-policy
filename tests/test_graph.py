"""Against a real Neo4j. These replace the PolicyQA nodes in whatever NEO4J_URI points at."""

import asyncio
import os

import pytest
from mcp import Client
from neo4j.exceptions import ClientError

from policy_qa.agent import stdio_server
from policy_qa.corpus import load_corpus
from policy_qa.graph import PolicyGraph

pytestmark = [
    pytest.mark.neo4j,
    pytest.mark.skipif(not os.environ.get("NEO4J_TEST"), reason="set NEO4J_TEST=1 to run"),
]


@pytest.fixture(scope="module")
def graph():
    with PolicyGraph.from_env() as g:
        g.load(load_corpus())
        yield g


def test_reload_replaces_our_nodes_and_leaves_others(graph):
    graph._driver.execute_query("MERGE (:Unrelated {id: 'keep me'})")
    try:
        counts = graph.load(load_corpus())
        kept = graph._read("MATCH (n:Unrelated) RETURN count(n) AS n")[0]["n"]
    finally:
        graph._driver.execute_query("MATCH (n:Unrelated {id: 'keep me'}) DELETE n")
    assert counts == {"DataClass": 3, "Policy": 7, "Section": 33, "System": 8, "Team": 10}
    assert kept == 1


def test_policies_reach_a_system_by_name_and_by_data_class(graph):
    policies = {p["policy_id"]: p["because"] for p in graph.system("payroll")["policies"]}
    assert sorted(policies) == ["AC-01", "CM-06", "DP-02", "IR-04", "RT-03", "VM-05"]
    assert policies["VM-05"] == "the policy names this system"
    assert policies["AC-01"] == "the system holds Restricted data"


def test_system_lookup_by_name(graph):
    relay = graph.system("relay integration bus")
    assert [(s["system_id"], s["owner"]) for s in relay["dependents"]] == [
        ("beacon", "Sales Ops"),
        ("harbor", "Data Platform"),
        ("ledger", "Finance"),
    ]
    assert [s["system_id"] for s in relay["depends_on"]] == ["keystone"]
    assert graph.system("nope") is None


def test_get_policy(graph):
    policy = graph.policy("ac-01")
    assert policy["effective_date"] == "2026-02-01"
    assert policy["references"] == ["DP-02", "IR-04"]
    assert [s["section_id"] for s in policy["sections"]] == [f"AC-01.{n}" for n in range(1, 6)]


def test_search(graph):
    assert graph.search("legal hold", 1)[0]["section_id"] == "RT-03.3"
    assert len(graph.search("data", 3)) == 3
    assert graph.search('") OR *:* ~', 5) == graph.search("or", 5)
    assert graph.search("???") == []


def test_reads_cannot_write(graph):
    with pytest.raises(ClientError):
        graph._read("CREATE (n:PolicyQA) RETURN n")


def test_server_over_stdio(graph):
    async def lookup():
        async with Client(stdio_server()) as mcp:
            return await mcp.call_tool("get_system", {"system": "Payroll"})

    result = asyncio.run(lookup())
    assert not result.is_error
    assert "People Ops" in result.content[0].text
