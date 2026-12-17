"""Read the policy documents and the system catalogue from disk, and check that they agree."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DATA_DIR = Path(os.environ.get("POLICY_QA_DATA", Path(__file__).parents[2] / "data"))

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
_SECTION = re.compile(r"^## (\d+)\. (.+?)\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)


@dataclass(frozen=True)
class Section:
    id: str  # "AC-01.3": the id that answers cite
    number: int
    heading: str
    text: str


@dataclass(frozen=True)
class Policy:
    id: str
    title: str
    owner: str
    version: str
    effective_date: str
    governs: list[str]  # system ids named by the policy
    applies_to: list[str]  # data classes; reaches every system that holds one
    references: list[str]
    sections: list[Section]


@dataclass(frozen=True)
class System:
    id: str
    name: str
    description: str
    owner: str
    data_class: str
    depends_on: list[str]


@dataclass(frozen=True)
class Corpus:
    policies: list[Policy]
    systems: list[System]


def parse_policy(raw: str) -> Policy:
    match = _FRONT_MATTER.match(raw)
    if not match:
        raise ValueError("policy has no front matter")
    meta = yaml.safe_load(match[1])
    sections = [
        Section(f"{meta['id']}.{number}", int(number), heading.strip(), text.strip())
        for number, heading, text in _SECTION.findall(match[2])
    ]
    if not sections:
        raise ValueError(f"{meta['id']} has no numbered sections")
    meta["effective_date"] = str(meta["effective_date"])
    return Policy(**meta, sections=sections)


def load_corpus(data_dir: Path = DATA_DIR) -> Corpus:
    policies = [parse_policy(p.read_text()) for p in sorted((data_dir / "policies").glob("*.md"))]
    systems = [System(**s) for s in yaml.safe_load((data_dir / "systems.yaml").read_text())]
    if not policies:
        raise ValueError(f"no policies found in {data_dir / 'policies'}")
    corpus = Corpus(policies, systems)
    _check_links(corpus)
    return corpus


def _check_links(corpus: Corpus) -> None:
    """A mistyped id would otherwise vanish silently when the graph is built."""
    policy_ids = {p.id for p in corpus.policies}
    system_ids = {s.id for s in corpus.systems}
    data_classes = {s.data_class for s in corpus.systems}
    problems = []
    for p in corpus.policies:
        problems += [f"{p.id} governs unknown system {x}" for x in set(p.governs) - system_ids]
        problems += [f"{p.id} references unknown {x}" for x in set(p.references) - policy_ids]
        problems += [f"{p.id}: no system holds {x}" for x in set(p.applies_to) - data_classes]
    for s in corpus.systems:
        problems += [f"{s.id} depends on unknown {x}" for x in set(s.depends_on) - system_ids]
    if problems:
        raise ValueError("; ".join(sorted(problems)))
