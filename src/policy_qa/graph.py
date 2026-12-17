"""The Neo4j graph: building it, and the read queries behind the MCP tools.

(Team)-[:OWNS]->(Policy)-[:HAS_SECTION]->(Section)
(Policy)-[:REFERENCES]->(Policy)
(Policy)-[:GOVERNS]->(System)                              named in the policy
(Policy)-[:APPLIES_TO]->(DataClass)<-[:HOLDS]-(System)     reached through the data it holds
(System)-[:DEPENDS_ON]->(System), (Team)-[:OWNS]->(System)
"""

import os
import re
from dataclasses import asdict
from typing import Any

from neo4j import GraphDatabase, RoutingControl

from .corpus import Corpus

# Every node also carries this label, so a reload deletes only what this project created.
OWNED = "PolicyQA"

SCHEMA = [
    f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
    f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
    for label, key in [
        ("Policy", "id"),
        ("Section", "id"),
        ("System", "id"),
        ("Team", "name"),
        ("DataClass", "name"),
    ]
] + [
    "CREATE FULLTEXT INDEX section_text IF NOT EXISTS FOR (s:Section) "
    "ON EACH [s.policy_title, s.heading, s.text] "
    "OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}"
]

LOAD_SYSTEMS = f"""
UNWIND $systems AS row
CREATE (s:System:{OWNED} {{id: row.id, name: row.name, description: row.description}})
MERGE (t:Team:{OWNED} {{name: row.owner}})
MERGE (d:DataClass:{OWNED} {{name: row.data_class}})
CREATE (t)-[:OWNS]->(s), (s)-[:HOLDS]->(d)
"""

LOAD_DEPENDENCIES = """
UNWIND $systems AS row
MATCH (s:System {id: row.id})
UNWIND row.depends_on AS target
MATCH (d:System {id: target})
CREATE (s)-[:DEPENDS_ON]->(d)
"""

LOAD_POLICIES = f"""
UNWIND $policies AS row
CREATE (p:Policy:{OWNED} {{id: row.id, title: row.title, version: row.version,
                           effective_date: date(row.effective_date)}})
MERGE (t:Team:{OWNED} {{name: row.owner}})
CREATE (t)-[:OWNS]->(p)
WITH p, row
UNWIND row.sections AS sec
CREATE (p)-[:HAS_SECTION]->(:Section:{OWNED} {{id: sec.id, number: sec.number,
        heading: sec.heading, text: sec.text, policy_title: row.title}})
"""

LOAD_POLICY_LINKS = [
    """
    UNWIND $policies AS row MATCH (p:Policy {id: row.id})
    UNWIND row.governs AS target MATCH (s:System {id: target})
    CREATE (p)-[:GOVERNS]->(s)
    """,
    """
    UNWIND $policies AS row MATCH (p:Policy {id: row.id})
    UNWIND row.applies_to AS target MATCH (d:DataClass {name: target})
    CREATE (p)-[:APPLIES_TO]->(d)
    """,
    """
    UNWIND $policies AS row MATCH (p:Policy {id: row.id})
    UNWIND row.references AS target MATCH (q:Policy {id: target})
    CREATE (p)-[:REFERENCES]->(q)
    """,
]

SEARCH = """
CALL db.index.fulltext.queryNodes('section_text', $terms, {limit: $limit})
YIELD node, score
MATCH (p:Policy)-[:HAS_SECTION]->(node)
RETURN node.id AS section_id, p.title AS policy, node.heading AS heading,
       node.text AS text, round(score, 2) AS score
ORDER BY score DESC
"""

GET_POLICY = """
MATCH (p:Policy {id: $id})<-[:OWNS]-(t:Team)
RETURN p.id AS id, p.title AS title, t.name AS owner, p.version AS version,
       toString(p.effective_date) AS effective_date,
       COLLECT { MATCH (p)-[:REFERENCES]->(q) RETURN q.id ORDER BY q.id } AS references,
       COLLECT { MATCH (p)-[:HAS_SECTION]->(s)
                 RETURN {section_id: s.id, heading: s.heading, text: s.text}
                 ORDER BY s.number } AS sections
"""

LIST_SYSTEMS = """
MATCH (t:Team)-[:OWNS]->(s:System)-[:HOLDS]->(d:DataClass)
RETURN s.id AS system_id, s.name AS name, t.name AS owner, d.name AS data_class
ORDER BY s.id
"""

GET_SYSTEM = """
MATCH (t:Team)-[:OWNS]->(s:System)-[:HOLDS]->(d:DataClass)
WHERE s.id = toLower($system) OR toLower(s.name) = toLower($system)
RETURN s.id AS system_id, s.name AS name, s.description AS description,
       t.name AS owner, d.name AS data_class,
       COLLECT {
         MATCH (p:Policy)
         WHERE (p)-[:GOVERNS]->(s) OR (p)-[:APPLIES_TO]->(d)
         RETURN {policy_id: p.id, title: p.title,
                 because: CASE WHEN (p)-[:GOVERNS]->(s) THEN 'the policy names this system'
                               ELSE 'the system holds ' + d.name + ' data' END}
         ORDER BY p.id
       } AS policies,
       COLLECT { MATCH (s)-[:DEPENDS_ON]->(x)<-[:OWNS]-(o:Team)
                 RETURN {system_id: x.id, name: x.name, owner: o.name} ORDER BY x.id
       } AS depends_on,
       COLLECT { MATCH (s)<-[:DEPENDS_ON]-(x)<-[:OWNS]-(o:Team)
                 RETURN {system_id: x.id, name: x.name, owner: o.name} ORDER BY x.id
       } AS dependents
"""


def lucene_terms(query: str) -> str:
    """Reduce free text to lowercase words, so Lucene operators and syntax in it do nothing."""
    return " ".join(re.findall(r"\w+", query.lower()))


class PolicyGraph:
    def __init__(self, uri: str, user: str, password: str):
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    @classmethod
    def from_env(cls) -> "PolicyGraph":
        return cls(
            os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            os.environ.get("NEO4J_USER", "neo4j"),
            os.environ.get("NEO4J_PASSWORD", "local-dev-only"),
        )

    def __enter__(self) -> "PolicyGraph":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._driver.close()

    def load(self, corpus: Corpus) -> dict[str, int]:
        """Replace the graph with `corpus`, in one transaction, and return node counts."""
        params = {
            "systems": [asdict(s) for s in corpus.systems],
            "policies": [asdict(p) for p in corpus.policies],
        }

        def rebuild(tx: Any) -> None:
            tx.run(f"MATCH (n:{OWNED}) DETACH DELETE n").consume()
            for query in [LOAD_SYSTEMS, LOAD_DEPENDENCIES, LOAD_POLICIES, *LOAD_POLICY_LINKS]:
                tx.run(query, params).consume()

        with self._driver.session() as session:
            for statement in SCHEMA:
                session.run(statement).consume()
            session.run("CALL db.awaitIndexes(60)").consume()
            session.execute_write(rebuild)
        rows = self._read(
            f"MATCH (n:{OWNED}) UNWIND labels(n) AS label WITH label WHERE label <> '{OWNED}' "
            "RETURN label, count(*) AS n ORDER BY label"
        )
        return {row["label"]: row["n"] for row in rows}

    def search(self, query: str, limit: int = 5) -> list[dict]:
        terms = lucene_terms(query)
        return self._read(SEARCH, terms=terms, limit=limit) if terms else []

    def policy(self, policy_id: str) -> dict | None:
        rows = self._read(GET_POLICY, id=policy_id.strip().upper())
        return rows[0] if rows else None

    def systems(self) -> list[dict]:
        return self._read(LIST_SYSTEMS)

    def system(self, system: str) -> dict | None:
        rows = self._read(GET_SYSTEM, system=system.strip())
        return rows[0] if rows else None

    def _read(self, query: str, **params: Any) -> list[dict]:
        # READ access makes Neo4j reject writes, whatever the query says.
        records, _, _ = self._driver.execute_query(query, params, routing_=RoutingControl.READ)
        return [record.data() for record in records]
