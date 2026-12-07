"""Offline fixtures for reproducible source selection and contamination checks."""

import ast
import hashlib
import json
from collections import Counter

import pytest

from competition.evaluation.general_regression_dev import append_original_dev_probes
from competition.evaluation.general_regression_manifest import (
    CATEGORY_COUNTS,
    MBPP_REVISION,
    SOURCE_IDENTITIES,
    build_manifest,
    main,
    selection_key,
)


def _source(category, split):
    source_id, source_split = SOURCE_IDENTITIES[category]
    return {
        "source_id": source_id,
        "source_split": "train" if split == "dev" else source_split,
        "source_config": "main" if category == "arithmetic" else "default",
        "revision": MBPP_REVISION if category == "basic_coding" else "a" * 40,
        "license": "fixture",
        "sha256": "b" * 64,
    }


def _reading(index, answerable):
    return {
        "id": f"fixture-id-{index}",
        "context": f"Training passage number {index} describes a fictional pottery exhibit.",
        "question": f"Which craft is mentioned in item {index}?",
        "answers": {"text": ["pottery"] if answerable else []},
    }


def _arithmetic(index):
    return {
        "source_index": index,
        "question": f"A fictional shop makes {index} coasters. How many coasters are there?",
        "answer": f"The quantity is given.\n#### {index}",
    }


def _dev_inputs():
    return {
        "reading": [_reading(index, index % 2 == 0) for index in range(60)],
        "arithmetic": [_arithmetic(index) for index in range(55)],
    }


def _build(suite, *, split="dev", comparison=()):
    return build_manifest(
        suite,
        {category: _source(category, split) for category in suite},
        split=split,
        tokenizer_path="/tmp/fixture-tokenizer",
        max_new_tokens=128,
        comparison_rows=comparison,
        runtime={"offline": "fixture"},
    )


def test_hash_rule_uses_exact_bytes_and_stable_tie_order():
    assert selection_key("candidate-id") == (
        hashlib.sha256(b"20261204candidate-id").hexdigest(),
        "candidate-id",
    )


def test_dev_has_fifty_items_in_every_category_and_is_order_independent():
    suite = _dev_inputs()
    manifest = _build(suite)
    assert manifest == _build({category: list(reversed(rows)) for category, rows in suite.items()})
    items = manifest["items"]
    assert Counter(row["category"] for row in items) == dict.fromkeys(CATEGORY_COUNTS, 50)
    assert len({row["stable_id"] for row in items}) == 250
    assert Counter(row["stratum"] for row in items if row["category"] == "reading") == {
        "answerable": 25,
        "unanswerable": 25,
    }
    assert all("ABSTAIN" in row["prompt"] for row in items if row["category"] == "reading")
    assert "FINAL: <signed decimal>" in next(row for row in items if row["category"] == "arithmetic")["prompt"]
    formats = Counter(row["stratum"] for row in items if row["category"] == "structured_extraction")
    assert len(formats) == 10
    assert set(formats.values()) == {5}
    assert manifest["independent_cluster_design"] == dict.fromkeys(CATEGORY_COUNTS, False)
    assert manifest["leakage"]["status"] == "PENDING_COMPARISON"
    assert manifest["runtime"] == {"offline": "fixture"}


def test_original_probes_do_not_render_their_hidden_gold_or_reference_code():
    authored = append_original_dev_probes()
    assert len(authored) == 150
    for row in authored:
        if row["category"] == "basic_coding":
            ast.parse(row["reference_code"])
            assert row["reference_code"] not in row["prompt"]
            for test in row["gold"]["test_list"]:
                assert test not in row["prompt"]
                ast.parse(test)
        elif row["category"] == "instruction_following":
            assert row["prompt"]
            assert len(row["gold"]["instruction_id_list"]) == len(row["gold"]["kwargs"]) == 1
        else:
            assert row["stratum"].startswith("dev-")
            assert "literal JSON null" in row["prompt"]


def test_comparison_excludes_same_reading_context_and_arithmetic_prompt():
    suite = _dev_inputs()
    items = _build(suite)["items"]
    reading = next(row for row in items if row["category"] == "reading")
    arithmetic = next(row for row in items if row["category"] == "arithmetic")
    comparison = [
        {**reading, "stable_id": "other-question"},
        {**arithmetic, "stable_id": "other-problem"},
    ]
    result = _build(suite, comparison=comparison)
    assert reading["context_sha256"] not in {row.get("context_sha256") for row in result["items"]}
    assert arithmetic["prompt"] not in {row["prompt"] for row in result["items"]}
    assert result["leakage"]["comparison_count"] == 2
    assert result["leakage"]["status"] == "REVIEW_REQUIRED"  # Shared short gold text is surfaced for review.
    assert any(flag["kind"] == "EXACT" and flag["left"][1] == "answer" for flag in result["leakage"]["flags"])


def test_comparison_rejects_shared_extraction_format_even_without_matching_ids():
    suite = _dev_inputs()
    extraction = next(row for row in append_original_dev_probes() if row["category"] == "structured_extraction")
    with pytest.raises(ValueError, match="formats disjoint"):
        _build(suite, comparison=[{**extraction, "stable_id": "sealed-format-record"}])


def test_rejects_unpinned_or_wrong_split_sources():
    suite = _dev_inputs()
    sources = {category: _source(category, "dev") for category in suite}
    sources["reading"]["source_split"] = "validation"
    with pytest.raises(ValueError, match="train"):
        build_manifest(suite, sources, split="dev", tokenizer_path="/tmp/fixture", max_new_tokens=5)
    sources["reading"].update(source_split="train", revision="main")
    with pytest.raises(ValueError, match="immutable"):
        build_manifest(suite, sources, split="dev", tokenizer_path="/tmp/fixture", max_new_tokens=5)


def test_final_build_uses_complete_counts_and_one_question_per_context():
    reading = [_reading(index, index % 2 == 0) for index in range(1_004)]
    reading.append({**reading[0], "id": "second-question-same-context", "question": "Other question?"})
    suite = {
        "reading": reading,
        "arithmetic": [_arithmetic(index) for index in range(1_002)],
        "instruction_following": [
            {
                "key": key,
                "prompt": f"Write a sentence with no commas about {key}.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
            for key in range(541)
        ],
        "structured_extraction": [
            {
                "stable_id": f"sealed-extraction-{n}-{k}",
                "cluster_id": f"independent-record-{n}-{k}",
                "stratum": f"sealed-format-{n}",
                "prompt": f"Record {n}/{k}: extract serial.",
                "gold": {"object": {"serial": k}, "date_fields": []},
            }
            for n in range(10)
            for k in range(100)
        ],
        "basic_coding": [
            {
                "task_id": n,
                "prompt": f"Create fictional function number {n}.",
                "code": "def f(): return 0",
                "test_imports": [],
                "test_list": ["assert f() == 0"],
            }
            for n in range(427)
        ],
    }
    manifest = _build(suite, split="final")
    items = manifest["items"]
    assert Counter(row["category"] for row in items) == CATEGORY_COUNTS
    assert len({row["context_sha256"] for row in items if row["category"] == "reading"}) == 1_000
    assert len(items) == 3_968
    assert manifest["leakage"]["status"] == "PENDING_COMPARISON"
    suite["basic_coding"].pop()
    with pytest.raises(ValueError, match="complete 427-item union"):
        _build(suite, split="final")


def test_cli_pins_file_bytes_and_writes_no_unverified_manifest(tmp_path):
    plan = {"sources": {}}
    for category, records in _dev_inputs().items():
        path = tmp_path / f"{category}.jsonl"
        raw = "".join(json.dumps(row) + "\n" for row in records).encode()
        path.write_bytes(raw)
        plan["sources"][category] = {
            **_source(category, "dev"),
            "rows_path": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    plan_path = tmp_path / "inputs.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / "manifest.json"
    args = [
        "--split",
        "dev",
        "--input-plan",
        str(plan_path),
        "--tokenizer-path",
        "/tmp/fixture",
        "--max-new-tokens",
        "128",
        "--output",
        str(out),
    ]
    assert main(args) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["items"]) == 250
    path.write_bytes(b"changed")
    unverified = tmp_path / "unverified.json"
    with pytest.raises(ValueError, match="export digest mismatch"):
        main([*args[:-1], str(unverified)])
    assert not unverified.exists()
