"""Check the renamed-variant corpus expander preserves scorer validity and separation."""

import pytest
from build_sft_fixtures import build_candidates, serialize_answer
from expand_sft_corpus import ADJECTIVES, NOUNS, _family_token, _rename_row, expand_corpus
from test_sft_fixtures import SOURCE_DIR, load_accepted_sources

from competition.evaluation.shift_dispatch_scorer import score_response


@pytest.fixture(scope="module")
def expanded():
    return expand_corpus(1, 20261211, corpus=build_candidates())


def test_expand_counts_and_ids(expanded):
    assert len(expanded) == 42
    assert len({row["id"] for row in expanded}) == 42
    assert len({row["variant_group_id"] for row in expanded}) == 14


def test_rename_removes_the_family_token_everywhere(expanded):
    renamed = [row for row in expanded if not row["variant_group_id"].endswith(tuple(_known_tokens()))]
    assert renamed
    for row in renamed:
        token = _family_token(row)
        assert "QUAYSIDE" not in row["prompt"] if token != "QUAYSIDE" else True
        assert row["case"]["case_id"] == row["id"]
        verdict = score_response(serialize_answer(row["answer"]), row["case"])
        assert verdict["success"] is True, (row["id"], verdict)
        assert row["case"]["catalogs"]["job_ids"] == [f"WO-{token}"]


def _known_tokens():
    return tuple(ADJECTIVES) + tuple(NOUNS)


def test_rename_preserves_decision_classes(expanded):
    originals = {(row["id"], row["decision_class"]) for row in build_candidates()}
    assert originals <= {(row["id"], row["decision_class"]) for row in expanded}


def test_renamed_row_passes_citation_gate(expanded):
    sources = load_accepted_sources(SOURCE_DIR / "manifest.json")
    for row in expanded:
        assert set(row["source_packet_ids"]) <= sources.keys()
        assert row["case"]["case_id"] == row["id"]


def test_renaming_a_row_is_a_pure_relabel():
    row = build_candidates()[0]
    renamed = _rename_row(row, "IRONGATE")
    assert renamed["answer"]["decision"] == row["answer"]["decision"]
    assert renamed["decision_class"] == row["decision_class"]
    assert renamed["case"]["catalogs"]["job_ids"] == ["WO-IRONGATE"]
    assert "IRONGATE" in renamed["prompt"] and _family_token(row) not in renamed["prompt"]
    assert score_response(serialize_answer(renamed["answer"]), renamed["case"])["success"] is True
