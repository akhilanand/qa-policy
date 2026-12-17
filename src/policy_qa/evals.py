"""Run the 20-question eval set.

`tools` mode needs Neo4j but no model. It checks that the tools can supply the evidence: for text
questions, that the expected sections are in the top search results for the raw question; for graph
questions, that get_system returns the expected facts.

`agent` mode runs the whole agent and scores its answers, citations and refusals.
"""

import asyncio
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from mcp import Client

from .agent import Answer, PolicyAgent

QUESTIONS = Path(__file__).parents[2] / "evals" / "questions.yaml"
SEARCH_LIMIT = 5


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    answerable: bool = True
    must_include: list[list[str]] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    cite: list[list[str]] = field(default_factory=list)
    graph: dict[str, Any] | None = None


@dataclass
class Result:
    id: str
    type: str
    question: str
    failures: list[str]
    skipped: bool = False
    detail: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return not self.failures and not self.skipped


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    return [Question(**q) for q in yaml.safe_load(path.read_text())]


def mentions(text: str, phrase: str) -> bool:
    """Whole-word match, so "5 days" is not found inside "15 days"."""
    text = text.replace("\u2019", "'")
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


def score(question: Question, answer: Answer) -> list[str]:
    """Return what is wrong with the answer. An empty list is a pass."""
    failures = []
    if answer.unsupported_citations:
        failures.append(f"cited ids no tool returned: {answer.unsupported_citations}")
    if answer.answerable != question.answerable:
        failures.append(f"answerable was {answer.answerable}, expected {question.answerable}")
        return failures
    for group in question.must_include:
        if not any(mentions(answer.answer, phrase) for phrase in group):
            failures.append(f"answer mentions none of {group}")
    for phrase in question.must_not_include:
        if mentions(answer.answer, phrase):
            failures.append(f"answer should not mention {phrase!r}")
    for group in question.cite:
        if not set(group) & set(answer.citations):
            failures.append(f"cites none of {group}")
    return failures


async def _call(mcp: Client, tool: str, **arguments: Any) -> dict:
    result = await mcp.call_tool(tool, arguments)
    text = "\n".join(c.text for c in result.content if c.type == "text")
    if result.is_error:
        raise RuntimeError(f"{tool} failed: {text}")
    return json.loads(text)


async def _check_graph(mcp: Client, expected: dict[str, Any]) -> list[str]:
    actual: dict[str, Any] = {}
    if "system" in expected:
        found = await _call(mcp, "get_system", system=expected["system"])
        actual = {
            "system": found["system_id"],
            "owner": found["owner"],
            "data_class": found["data_class"],
            "policies": [p["policy_id"] for p in found["policies"]],
            "dependents": [s["system_id"] for s in found["dependents"]],
        }
    if "data_class_systems" in expected:
        systems = (await _call(mcp, "get_system"))["systems"]
        actual["data_class_systems"] = {
            name: [s["system_id"] for s in systems if s["data_class"] == name]
            for name in expected["data_class_systems"]
        }
    return [
        f"{key}: expected {want}, got {actual.get(key)}"
        for key, want in expected.items()
        if actual.get(key) != want
    ]


async def run_tools(mcp: Client, questions: list[Question]) -> list[Result]:
    results = []
    for q in questions:
        result = Result(q.id, q.type, q.question, [])
        if q.graph:
            result.failures = await _check_graph(mcp, q.graph)
        elif q.cite:
            found = await _call(mcp, "search_policies", query=q.question, limit=SEARCH_LIMIT)
            ids = [m["section_id"] for m in found["matches"]]
            result.detail = {"retrieved": ids}
            result.failures = [
                f"none of {group} in top {SEARCH_LIMIT}: {ids}"
                for group in q.cite
                if not set(group) & set(ids)
            ]
        else:
            result.skipped = True  # only a model can decline to answer
        results.append(result)
    return results


async def run_agent(
    agent: PolicyAgent, questions: list[Question], concurrency: int = 4
) -> list[Result]:
    gate = asyncio.Semaphore(concurrency)

    async def one(q: Question) -> Result:
        async with gate:
            try:
                answer = await agent.ask(q.question)
            except Exception as exc:  # one broken run should not lose the other nineteen
                return Result(q.id, q.type, q.question, [f"{type(exc).__name__}: {exc}"])
        return Result(q.id, q.type, q.question, score(q, answer), detail=asdict(answer))

    return list(await asyncio.gather(*(one(q) for q in questions)))


def report(results: list[Result]) -> str:
    lines = []
    for r in results:
        mark = "skip" if r.skipped else "pass" if r.passed else "FAIL"
        lines.append(f"{mark}  {r.id}  {r.type:<12}  {r.question}")
        lines += [f"        - {failure}" for failure in r.failures]
    scored = [r for r in results if not r.skipped]
    total, passed = Counter(r.type for r in scored), Counter(r.type for r in scored if r.passed)
    lines.append("")
    lines += [f"{kind:<12}  {passed[kind]}/{n}" for kind, n in total.items()]
    lines.append(f"{'total':<12}  {passed.total()}/{total.total()}")
    if len(scored) < len(results):
        lines.append(f"{len(results) - len(scored)} skipped: they need the agent")
    return "\n".join(lines)


def save(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**asdict(r), "passed": r.passed} for r in results]
    path.write_text(json.dumps(rows, indent=2) + "\n")
