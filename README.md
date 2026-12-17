# Policy Q&A agent

Ask a question about company policy and get a short answer with the sections that back it up, or a
plain "the policies don't cover this".

```
question ──> agent loop (Claude) ──MCP over stdio──> 3 read-only tools ──Cypher──> Neo4j
                     │
                     └──> { answer, answerable, citations }
```

The company (Larkfield), its 7 policies and its 8 systems are made up.

## Why a graph

Ask which policies apply to Payroll and text search misses AC-01, DP-02 and IR-04, which never
mention it. They apply because Payroll holds Restricted data. The graph stores both routes:

```
(Policy)-[:GOVERNS]->(System)                              the policy names the system
(Policy)-[:APPLIES_TO]->(DataClass)<-[:HOLDS]-(System)     the system holds data it covers
(System)-[:DEPENDS_ON]->(System)
(Policy)-[:HAS_SECTION]->(Section), (Policy)-[:REFERENCES]->(Policy)
(Team)-[:OWNS]->(Policy | System)
```

## Tools

| Tool | What it returns |
|---|---|
| `search_policies(query, limit)` | Best matching sections, from a Neo4j full-text index |
| `get_policy(policy_id)` | One whole policy and the policies it references |
| `get_system(system?)` | Owner, data class, dependencies, and each policy that applies with the reason. With no argument, lists all systems |

## Run it

You need Docker and [uv](https://docs.astral.sh/uv/), plus either an Anthropic API key (paid) or
[Ollama](https://ollama.com) (free, see below).

```bash
cp .env.example .env          # add your ANTHROPIC_API_KEY
set -a; source .env; set +a   # on Windows, use Git Bash or WSL

docker compose up -d --wait
uv sync
uv run policy-qa load
uv run policy-qa ask "Which policies apply to Payroll?"
```

`policy-qa load` replaces only the nodes this project created (label `PolicyQA`).

### Free, without an API key

Install Ollama, then add `--local`. The default model, `qwen3:8b`, is a download of about 5 GB.

```bash
ollama pull qwen3:8b
uv run policy-qa ask --local "Which policies apply to Payroll?"
uv run policy-qa eval --local
```

Start Ollama with `OLLAMA_CONTEXT_LENGTH=16384`, or long tool results may be cut off.

To use the tools from another MCP client, have it run `uv run policy-qa serve` in this folder with
the `NEO4J_*` variables set.

## Evals

`evals/questions.yaml` has 20 questions: 8 answered by one section, 4 that need more than one rule,
5 that need the graph, and 3 the policies don't cover.

```bash
uv run policy-qa eval --mode tools                       # no model, no API key
uv run policy-qa eval --out results/latest.json          # the full agent
```

- **tools** checks that the evidence is reachable: the expected sections are in the top 5 for the
  raw question, and `get_system` returns the expected facts. It skips the 3 uncovered questions,
  since only a model can decline.
- **agent** scores the final answer. It must contain the key facts, cite the right sections, cite
  nothing that a tool didn't return, and decline exactly when it should.

### Results

One run with `qwen3:8b` on 17 December 2026, through the **Free agent eval** workflow. Claude has not
been scored yet.

| Type | Passed |
|---|---|
| One section | 7/8 |
| More than one rule | 3/4 |
| Needs the graph | 1/5 |
| Not covered | 3/3 |
| **Total** | **14/20** |

Three failures had correct answers with incomplete or wrong citations (q11, q13, q14). The other
three were real mistakes: q07 was answered without looking anything up, q15 never named the team,
and q17 gave the rule for the wrong data class. In q15 and q17 the model searched the text instead
of looking the system up in the graph.

Agent scoring matches words, so it is cheap and repeatable but can fail a correct answer that is
phrased unusually, or pass a wrong one that uses the right words. Read the failures before trusting
the number.

q11 asks two things at once, and a single search on the raw question may miss one of them. It is
left that way on purpose: splitting the question is the agent's job. CI allows for that one miss.

## Tests

```bash
uv run pytest                  # agent loop, scoring and corpus checks; no database
NEO4J_TEST=1 uv run pytest     # also the graph and the stdio server, against Neo4j
```

CI runs all of it against Neo4j 5.26, plus the tool-level eval. It does not call a model.

Two more workflows run the full agent. Start them from the Actions tab; they never run on their own.

- **Free agent eval** uses Ollama on the GitHub runner. No key, about 15 minutes.
- **Agent eval** uses Claude and needs a repository secret named `ANTHROPIC_API_KEY`.

## Design notes

- **Citations are checked in code.** The agent records every id the tools return. A cited id that
  isn't among them is reported, and fails the eval.
- **Reads can't write.** Queries are parameterised and run in read-only transactions, and search
  text is reduced to plain words before it reaches Lucene.
- **The loop always ends.** On the last of 8 turns, tools are switched off and the model has to
  answer with what it has.
- **The MCP server never sees the API key.** It runs as a child process with only the Neo4j
  settings.

Not included: access control on who may read which policy, conversation history, and vector search.
With 33 sections, keyword search is enough; a larger set would want embeddings as well.
