import shutil

import pytest

from policy_qa.corpus import DATA_DIR, load_corpus
from policy_qa.evals import load_questions
from policy_qa.graph import lucene_terms


def test_sample_corpus_parses():
    corpus = load_corpus()
    assert len(corpus.policies) == 7
    assert len(corpus.systems) == 8
    assert sum(len(p.sections) for p in corpus.policies) == 33
    access = next(p for p in corpus.policies if p.id == "AC-01")
    assert access.sections[2].id == "AC-01.3"
    assert access.sections[2].heading == "Access reviews"
    assert access.sections[2].text.startswith("System owners review")


def test_mistyped_link_is_rejected(tmp_path):
    shutil.copytree(DATA_DIR, tmp_path / "data")
    policy = tmp_path / "data/policies/AI-07-ai-use.md"
    policy.write_text(policy.read_text().replace("governs: [compass]", "governs: [compas]"))
    with pytest.raises(ValueError, match="AI-07 governs unknown system compas"):
        load_corpus(tmp_path / "data")


def test_eval_set_is_consistent_with_the_corpus():
    corpus = load_corpus()
    known = {s.id for p in corpus.policies for s in p.sections} | {s.id for s in corpus.systems}
    questions = load_questions()
    assert len(questions) == len({q.id for q in questions}) == 20
    for q in questions:
        assert {i for group in q.cite for i in group} <= known, q.id
        assert q.answerable == bool(q.must_include and q.cite), q.id


def test_search_text_cannot_carry_lucene_syntax():
    assert lucene_terms('SEV1 AND (text:"x" OR -y)~2 /re/') == "sev1 and text x or y 2 re"
    assert lucene_terms("?!*") == ""
