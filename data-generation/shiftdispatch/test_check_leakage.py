"""Check cross-split leakage signals on hand-authored rows."""

from itertools import combinations
from random import Random

import pytest
from check_leakage import find_flags, fingerprint


def test_normalized_exact_hash_ignores_key_order_and_spacing():
    assert fingerprint({"Ｂ": "FOO\r\n Bar", "a": 1}) == fingerprint({"a": 1, "b": "foo bar"})
    with pytest.raises(ValueError, match="keys collide"):
        fingerprint({"Ａ": 1, "a": 2})


@pytest.mark.parametrize(
    ("tail", "near"),
    [("i", True), ("i j", False)],
)
def test_five_gram_inclusive_threshold(tail, near):
    records = [
        {"id": "1", "split": "train", "variant_group_id": "a", "prompt": "a b c d e f g h"},
        {
            "id": "2",
            "split": "general",
            "variant_group_id": "b",
            "prompt": "unrelated",
            "reference_code": f"a b c d e f g h {tail}",
        },
    ]
    flags = find_flags(records)
    assert flags == (
        [{"kind": "NEAR", "left": ["2", "reference_code"], "right": ["1", "prompt"], "intersection": 4, "union": 5}]
        if near
        else []
    )


def test_cross_split_family_flags_even_with_very_different_content():
    records = [
        {"id": "a", "split": "dev", "variant_group_id": "related", "prompt": "first"},
        {"id": "b", "split": "sealed_run1", "variant_group_id": "related", "prompt": "second"},
    ]
    assert find_flags(records) == [{"kind": "CROSS_SPLIT_FAMILY", "id": "related", "splits": ["dev", "sealed_run1"]}]
    assert find_flags([records[0], {**records[1], "split": "dev"}]) == []


def test_cross_split_short_content_has_exact_hash_coverage():
    records = [
        {"id": "a", "split": "dev", "variant_group_id": "a", "prompt": " SHORT "},
        {"id": "b", "split": "train", "variant_group_id": "b", "prompt": "short"},
    ]
    assert find_flags(records) == [{"kind": "EXACT", "left": ["a", "prompt"], "right": ["b", "prompt"]}]


@pytest.mark.parametrize("answer", [0, ""])
def test_falsy_benchmark_answers_are_indexed(answer):
    assert fingerprint(answer)[0]
    rows = [
        {"id": "a", "split": "general", "variant_group_id": "a", "prompt": "one", "answer": answer},
        {"id": "b", "split": "train", "variant_group_id": "b", "prompt": "two", "answer": answer},
    ]
    assert find_flags(rows) == [{"kind": "EXACT", "left": ["a", "answer"], "right": ["b", "answer"]}]


def test_prefix_index_matches_brute_force_for_near_matches():
    rng = Random(428)
    rows = []
    for index in range(120):
        words = list("abcdefghijklmnopqrst")
        for _ in range(rng.randrange(5)):
            words[rng.randrange(len(words))] = rng.choice("uvwxyz")
        rows.append(
            {
                "id": str(index),
                "split": ("dev", "train", "general")[index % 3],
                "variant_group_id": str(index),
                "prompt": " ".join(words[: rng.randrange(13, 21)]),
            }
        )
    expected = []
    for left, right in combinations(sorted(rows, key=lambda row: (row["split"], row["id"])), 2):
        if left["split"] == right["split"]:
            continue
        left_digest, left_grams = fingerprint(left["prompt"])
        right_digest, right_grams = fingerprint(right["prompt"])
        pair = {"left": [left["id"], "prompt"], "right": [right["id"], "prompt"]}
        common, total = len(left_grams & right_grams), len(left_grams | right_grams)
        if left_digest == right_digest:
            expected.append({"kind": "EXACT", **pair})
        elif total and 5 * common >= 4 * total:
            expected.append({"kind": "NEAR", **pair, "intersection": common, "union": total})
    assert {flag["kind"] for flag in expected} == {"EXACT", "NEAR"}
    assert find_flags(rows) == expected
