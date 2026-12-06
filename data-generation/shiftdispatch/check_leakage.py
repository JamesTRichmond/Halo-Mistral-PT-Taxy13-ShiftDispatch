"""Find exact and five-gram overlaps across ShiftDispatch splits."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

FIELDS = ("prompt", "answer", "reference_code")
SPLITS = {"train", "dev", "sealed_run1", "sealed_run2", "general"}
WORD = re.compile(r"[^\W_]+")


def normalize(value):
    """Normalize text and nested JSON, sorting keys before serialization."""
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFKC", value).lower().split())
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        keys = {normalize(key): item for key, item in value.items()}
        if len(keys) != len(value):
            raise ValueError("JSON keys collide after normalization")
        return {key: normalize(item) for key, item in keys.items()}
    return value


def fingerprint(value):
    """Return the normalized hash and unique token five-grams."""
    normalized = normalize(value)
    if not normalized:
        raise ValueError("comparison field has no normalized content")
    text = (
        normalized
        if isinstance(normalized, str)
        else json.dumps(normalized, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    tokens = WORD.findall(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), {
        tuple(tokens[index : index + 5]) for index in range(len(tokens) - 4)
    }


def find_flags(records):
    """Return cross-split family, exact hash and Jaccard flags by record ID."""
    families = defaultdict(set)
    ids = set()
    items = []
    for row in records:
        item_id, split, family = (row[key] for key in ("id", "split", "variant_group_id"))
        if not all(isinstance(value, str) and value and value == value.strip() for value in (item_id, split, family)):
            raise ValueError("id, split and variant_group_id must be nonempty strings without surrounding whitespace")
        if item_id in ids or split not in SPLITS:
            raise ValueError(f"duplicate ID or invalid split for {item_id}")
        ids.add(item_id)
        families[family].add(split)
        if "prompt" not in row:
            raise ValueError(f"missing prompt for {item_id}")
        for field in FIELDS:
            if field in row and row[field] is not None:
                items.append((split, item_id, field, *fingerprint(row[field])))
            elif field == "prompt":
                raise ValueError(f"missing prompt for {item_id}")
    flags = [
        {"kind": "CROSS_SPLIT_FAMILY", "id": family, "splits": sorted(splits)}
        for family, splits in sorted(families.items())
        if len(splits) > 1
    ]
    for left, right in combinations(sorted(items), 2):
        if left[0] == right[0]:
            continue
        _, left_id, left_field, left_hash, left_grams = left
        _, right_id, right_field, right_hash, right_grams = right
        details = {"left": [left_id, left_field], "right": [right_id, right_field]}
        if left_hash == right_hash:
            flags.append({"kind": "EXACT", **details})
            continue
        common = len(left_grams & right_grams)
        total = len(left_grams) + len(right_grams) - common
        if total and 5 * common >= 4 * total:
            flags.append({"kind": "NEAR", **details, "intersection": common, "union": total})
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+", type=Path)
    args = parser.parse_args()
    records = []
    for path in args.jsonl:
        with path.open(encoding="utf-8") as source:
            records.extend(json.loads(line) for line in source if line.strip())
    if not records:
        parser.error("supply at least one comparison record")
    flags = find_flags(records)
    for flag in flags:
        sys.stdout.write(json.dumps(flag, sort_keys=True) + "\n")
    return int(bool(flags))


if __name__ == "__main__":
    raise SystemExit(main())
