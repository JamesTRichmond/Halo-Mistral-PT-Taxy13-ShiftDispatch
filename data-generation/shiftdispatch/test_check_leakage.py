"""Check cross-split leakage signals on hand-authored rows."""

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
