"""Expand the verified ShiftDispatch SFT corpus with renamed surface variants.

The held-out gap (91.67% dev vs 62.36% sealed) is a template-memorization signal, so each counterfactual
family is re-emitted under N invented venue tokens: every catalog ID, case ID, group ID and prose mention of
the family token is renamed together, which changes the surface text and leaves the decision logic untouched.
Each expanded row must still pass the frozen scorer, the citation checks and the leakage gate that
``build_sft_fixtures.verify_candidates`` runs over the whole set, so the output is a drop-in replacement for
``fixtures.jsonl``.

    python data-generation/shiftdispatch/expand_sft_corpus.py \
        --variants 4 --output-dir /tmp/shiftdispatch-expanded
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(Path(__file__).resolve().parent), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from build_sft_fixtures import (  # noqa: E402
    build_conversations,
    build_training_corpus,
    canonical_system_message,
    load_accepted_sources,
    serialize_answer,
    verify_candidates,
)
from check_leakage import find_flags  # noqa: E402

from competition.evaluation.shift_dispatch_scorer import score_response  # noqa: E402

SOURCES_PATH = ROOT / "competition/sources/manifest.json"
DEV_PATH = ROOT / "data-generation/shiftdispatch/dev_manifest.json"

ADJECTIVES = (
    "AMBER",
    "BASALT",
    "CINDER",
    "DUNELAND",
    "EMBERSIDE",
    "FERNHOLLOW",
    "GLACIER",
    "HARVEST",
    "IRONGATE",
    "JUNIPERLAND",
    "KELPROCK",
    "LANTERN",
    "MOSSVALE",
    "NETHERFIELD",
    "OAKRIDGE",
    "PIGEONROOST",
    "QUARRYSIDE",
    "RIDGECLIFF",
    "SLATEHOLLOW",
    "THISTLEDOWN",
    "UMBERMOOR",
    "VOYAGER",
    "WESTHARROW",
    "YARROW",
)
NOUNS = (
    "ANCHOORAGE",
    "BELLFLOWER",
    "COLDSTORE",
    "DRYDOCK",
    "EASTGATE",
    "FOUNDRY",
    "GRANARY",
    "HAVENMILL",
    "ICEHOUSE",
    "JETTYPARK",
    "KILNYARD",
    "LOCKSMITH",
    "MERCANTILE",
    "NORTHPIER",
    "OVERPASS",
    "PORTSIDE",
    "QUAGMIRE",
    "RAILYARD",
    "SALTFIELD",
    "TIDEWATER",
    "UPTOWNBARN",
    "VAULTHALL",
    "WHARFEND",
    "ZENITHYARD",
)
GROUP_PREFIX = "TRAIN-SFT-"


def _venue_tokens(count, rng):
    """Invented venue tokens, deterministic under the seed, never colliding with real families."""
    combos = [f"{adjective}{noun}" for adjective in ADJECTIVES for noun in NOUNS]
    rng.shuffle(combos)
    if len(combos) < count:
        raise ValueError(f"{count} variants requested but only {len(combos)} distinct venue tokens exist")
    return combos[:count]


def _family_token(row):
    group = row["variant_group_id"]
    if not group.startswith(GROUP_PREFIX):
        raise ValueError(f"unexpected group ID {group}")
    return group[len(GROUP_PREFIX) :]


def _rename_row(row, token):
    """Rename the family token in every field, surface and identifier alike, preserving structure."""
    source = _family_token(row)
    pattern = re.compile(rf"(?<!\w){source}(?!\w)")
    raw = json.dumps(row, sort_keys=True, allow_nan=False)
    for spelling in {source, source.capitalize(), source.lower()}:
        raw = re.sub(rf"(?<!\w){re.escape(spelling)}(?!\w)", lambda _m, s=spelling: _spelling(token, s), raw)
    del pattern
    return json.loads(raw)


def _spelling(token, spelling):
    if spelling.isupper():
        return token
    if spelling.islower():
        return token.lower()
    return token.capitalize()


def _reverify(row):
    verdict = score_response(serialize_answer(row["answer"]), row["case"])
    if verdict["success"] is not True:
        raise ValueError(f"scorer rejected renamed {row['id']}: {verdict['stage']} {verdict['errors']}")


def expand_corpus(variants, seed, corpus=None):
    """The verified corpus plus `variants` renamed copies per family group, scorer-checked and unique."""
    rows = list(corpus if corpus is not None else build_training_corpus())
    groups = sorted({row["variant_group_id"] for row in rows})
    rng = random.Random(seed)
    tokens = iter(_venue_tokens(len(groups) * variants, rng))
    seen_ids = {row["id"] for row in rows}
    expanded = list(rows)
    for group in groups:
        members = [row for row in rows if row["variant_group_id"] == group]
        for _ in range(variants):
            token = next(tokens)
            for row in members:
                renamed = _rename_row(row, token)
                if renamed["id"] in seen_ids:
                    raise ValueError(f"renamed row collides with {renamed['id']}")
                seen_ids.add(renamed["id"])
                _reverify(renamed)
                expanded.append(renamed)
    return expanded


def _leakage_free(rows, dev_cases):
    flags = find_flags(
        [
            *[{**row, "answer": row["case"]["accepted_plans"]} for row in rows],
            *[{**case, "answer": case["case"]["accepted_plans"]} for case in dev_cases],
        ]
    )
    return not flags


def export_expanded(output, variants, seed):
    """Verify the expanded corpus through the Stage-1 gates and write fixtures + conversations."""
    dev_cases = json.loads(DEV_PATH.read_bytes())["cases"]
    sources = load_accepted_sources(SOURCES_PATH)
    rows = expand_corpus(variants, seed)
    verified = verify_candidates(rows, sources, dev_cases)
    if not _leakage_free(rows, dev_cases):
        raise ValueError("expanded corpus raised cross-split leakage flags against the dev roster")
    system = canonical_system_message(ROOT)
    conversations = build_conversations(rows, system)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("expanded corpus output must be outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("fixtures.jsonl", rows), ("conversations.jsonl", conversations)):
        with (output / name).open("x", encoding="utf-8") as dest:
            dest.writelines(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
    verified["expanded_rows"] = len(rows)
    verified["variants_per_family"] = variants
    (output / "verification.json").write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, default=4, help="renamed copies per family group")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    verified = export_expanded(args.output_dir, args.variants, args.seed)
    sys.stdout.write(json.dumps(verified, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
