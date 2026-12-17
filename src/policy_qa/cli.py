"""Command line: load, serve, ask, eval."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from anthropic import AsyncAnthropic
from mcp import Client

from . import evals, server
from .agent import AgentError, PolicyAgent, stdio_server
from .corpus import load_corpus
from .graph import PolicyGraph


def _need_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first. `policy-qa eval --mode tools` runs without one.")


def load() -> None:
    with PolicyGraph.from_env() as graph:
        counts = graph.load(load_corpus())
    print("Loaded " + ", ".join(f"{n} {label}" for label, n in counts.items()))


async def ask(question: str, model: str | None) -> None:
    _need_api_key()
    async with Client(stdio_server()) as mcp, AsyncAnthropic() as llm:
        try:
            result = await PolicyAgent(mcp, llm, model).ask(question)
        except AgentError as exc:
            result, error = None, exc
    if result is None:
        sys.exit(f"No answer: {error}")
    for call in result.tool_calls:
        print(f"[{call.name} {call.arguments}]{' error' if call.is_error else ''}", file=sys.stderr)
    print(result.answer)
    if result.citations:
        print("Sources: " + ", ".join(result.citations))
    if result.unsupported_citations:
        print("Warning: no tool returned " + ", ".join(result.unsupported_citations))


async def run_eval(mode: str, model: str | None, out: Path | None, min_pass: int | None) -> int:
    if mode == "agent":
        _need_api_key()
    questions = evals.load_questions()
    async with Client(stdio_server()) as mcp:
        if mode == "tools":
            results = await evals.run_tools(mcp, questions)
        else:
            async with AsyncAnthropic() as llm:
                results = await evals.run_agent(PolicyAgent(mcp, llm, model), questions)
    print(evals.report(results))
    if out:
        evals.save(results, out)
    needed = min_pass if min_pass is not None else sum(not r.skipped for r in results)
    return 0 if sum(r.passed for r in results) >= needed else 1


def main() -> None:
    parser = argparse.ArgumentParser(prog="policy-qa")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load", help="build the Neo4j graph from data/")
    commands.add_parser("serve", help="run the MCP server on stdio")

    ask_parser = commands.add_parser("ask", help="ask one question")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--model")

    eval_parser = commands.add_parser("eval", help="run the 20-question eval set")
    eval_parser.add_argument("--mode", choices=["agent", "tools"], default="agent")
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--out", type=Path, help="also write results as JSON")
    eval_parser.add_argument(
        "--min-pass", type=int, help="exit 0 at this many passes (default: every scored question)"
    )

    args = parser.parse_args()
    if args.command == "load":
        load()
    elif args.command == "serve":
        server.main()
    elif args.command == "ask":
        asyncio.run(ask(args.question, args.model))
    else:
        sys.exit(asyncio.run(run_eval(args.mode, args.model, args.out, args.min_pass)))


if __name__ == "__main__":
    main()
