"""Freeze local regression roster inputs without fetching sources or running a model."""

import argparse
import hashlib
import importlib.util
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from competition.evaluation.general_regression_dev import append_original_dev_probes

ROOT = Path(__file__).resolve().parents[2]
SELECTION_SEED = "20261204"
CATEGORY_COUNTS = {
    "reading": 1_000,
    "arithmetic": 1_000,
    "instruction_following": 541,
    "structured_extraction": 1_000,
    "basic_coding": 427,
}
SOURCE_IDENTITIES = {
    "reading": ("rajpurkar/squad_v2", "validation"),
    "arithmetic": ("openai/gsm8k", "test"),
    "instruction_following": ("google-research/instruction_following_eval", "release"),
    "structured_extraction": ("halo/original-extraction", "sealed"),
    "basic_coding": ("google-research-datasets/mbpp", "sanitized-union"),
}
READING_STRATA = ("answerable", "unanswerable")
REVISION = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})")
DIGEST = re.compile(r"[a-f0-9]{64}")
DECIMAL = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"


def selection_key(stable_id):
    """Rank a stable item ID by the frozen SHA-256 draw."""
    return hashlib.sha256((SELECTION_SEED + stable_id).encode()).hexdigest(), stable_id


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _context_digest(text):
    normalized = " ".join(unicodedata.normalize("NFKC", _text(text, "context")).lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _source_identity(category, split):
    source_id, source_split = SOURCE_IDENTITIES[category]
    if split == "dev" and category in ("reading", "arithmetic"):
        source_split = "train"
    return source_id, source_split


def _required_sources(split):
    return {"reading", "arithmetic"} if split == "dev" else set(CATEGORY_COUNTS)


def _validate_source(source, category, split):
    source_id, source_split = _source_identity(category, split)
    if (source.get("source_id"), source.get("source_split")) != (source_id, source_split):
        raise ValueError(f"{category} requires {source_id} / {source_split} for {split}")
    if not REVISION.fullmatch(_text(source.get("revision"), "revision")):
        raise ValueError(f"{category} requires an immutable hexadecimal source revision")
    if not DIGEST.fullmatch(_text(source.get("sha256"), "sha256")):
        raise ValueError(f"{category} requires the local export SHA-256")
    if category == "arithmetic" and source.get("source_config") != "main":
        raise ValueError("GSM8K source_config must be main")
    if category == "basic_coding" and source["revision"] != MBPP_REVISION:
        raise ValueError("MBPP revision must match the frozen sandbox reference snapshot")
    _text(source.get("license"), "license")


def _public_row(category, row, source_split):
    if category == "reading":
        context = _text(row["context"], "SQuAD context")
        question = _text(row["question"], "SQuAD question")
        answers = row["answers"]["text"]
        if not isinstance(answers, list) or any(not isinstance(answer, str) or not answer for answer in answers):
            raise ValueError("SQuAD answer text must be a list of nonempty strings")
        context_id = _context_digest(context)
        return {
            "stable_id": f"squad_v2:{_text(row['id'], 'SQuAD ID')}",
            "cluster_id": f"squad-context:{context_id}",
            "context_sha256": context_id,
            "category": category,
            "stratum": "answerable" if answers else "unanswerable",
            "prompt": (
                "Answer using the passage. Return only the exact answer span. "
                "If the passage does not provide an answer, return only ABSTAIN.\n\n"
                f"Passage:\n{context}\n\nQuestion: {question}"
            ),
            "gold": {"answers": answers},
        }
    if category == "arithmetic":
        index = row["source_index"]
        if type(index) is not int or index < 0:
            raise ValueError("GSM8K export requires the original nonnegative source_index")
        stable_id = f"gsm8k:{source_split}:{index}"
        answer = _text(row["answer"], "GSM8K answer").rsplit("#### ", 1)
        if len(answer) != 2 or not DECIMAL.fullmatch(answer[1].strip().replace(",", "")):
            raise ValueError(f"missing canonical GSM8K answer at {stable_id}")
        return {
            "stable_id": stable_id,
            "cluster_id": row.get("cluster_id", stable_id),
            "category": category,
            "prompt": (
                f"{_text(row['question'], 'GSM8K question')}\n\n"
                "Put exactly one FINAL: <signed decimal> field on the last line. Omit grouping separators."
            ),
            "gold": {"answer": answer[1].strip().replace(",", "")},
        }
    if category == "instruction_following":
        if type(row["key"]) is not int:
            raise ValueError("IFEval release key must be an integer")
        stable_id = f"ifeval:{row['key']}"
        return {
            "stable_id": stable_id,
            "cluster_id": row.get("cluster_id", stable_id),
            "category": category,
            "prompt": _text(row["prompt"], "IFEval prompt"),
            "gold": {"instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]},
        }
    if category == "basic_coding":
        if type(row["task_id"]) is not int:
            raise ValueError("MBPP task_id must be an integer")
        stable_id = f"mbpp:sanitized:{row['task_id']}"
        return {
            "stable_id": stable_id,
            "cluster_id": row.get("cluster_id", stable_id),
            "category": category,
            "prompt": f"{_text(row['prompt'], 'MBPP prompt')}\n\nReturn only Python code.",
            "gold": {"test_imports": row["test_imports"], "test_list": row["test_list"]},
            "reference_code": _text(row["code"], "MBPP reference"),
        }
    return {**row, "category": category}


def _load_checker():
    path = ROOT / "data-generation/shiftdispatch/check_leakage.py"
    spec = importlib.util.spec_from_file_location("shiftdispatch_regression_leakage", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the repository leakage checker: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_flags


def _leakage_rows(rows, split):
    return [
        {
            "id": row["stable_id"],
            "split": split,
            "variant_group_id": f"{row['category']}:{row['cluster_id']}",
            "prompt": row["prompt"],
            "answer": row["gold"],
            "reference_code": row.get("reference_code"),
        }
        for row in rows
    ]


def _context_quotas(items, quota):
    contexts = {stratum: set() for stratum in READING_STRATA}
    for row in items:
        contexts[row["stratum"]].add(row["context_sha256"])
    needs = dict.fromkeys(READING_STRATA, quota)
    available = {key: len(values) for key, values in contexts.items()}
    total = len(set.union(*contexts.values()))
    used = set()
    result = []
    for row in items:
        context, stratum = row["context_sha256"], row["stratum"]
        if context in used or needs[stratum] == 0:
            continue
        after = {key: count - int(context in contexts[key]) for key, count in available.items()}
        if any(after[key] < needs[key] - int(key == stratum) for key in needs) or total < sum(needs.values()):
            continue
        result.append(row)
        used.add(context)
        needs[stratum] -= 1
        total -= 1
        available = after
        if not any(needs.values()):
            return result
    raise ValueError(f"insufficient distinct reading contexts for quotas: {needs}")


def _validate_items(items):
    ids = set()
    for row in items:
        stable_id = _text(row.get("stable_id"), "stable_id")
        if stable_id in ids or row.get("category") not in CATEGORY_COUNTS:
            raise ValueError(f"duplicate stable ID or invalid category: {stable_id}")
        ids.add(stable_id)
        _text(row.get("cluster_id"), "cluster_id")
        _text(row.get("prompt"), "prompt")
        if not isinstance(row.get("gold"), dict):
            raise ValueError(f"gold must be an object for {stable_id}")
        if row["category"] == "reading" and (
            row.get("stratum") not in READING_STRATA or not DIGEST.fullmatch(row.get("context_sha256", ""))
        ):
            raise ValueError(f"reading item needs a valid stratum and context hash: {stable_id}")


def _select(items, comparison, split):
    chosen = []
    seen_ids = {row["stable_id"] for row in comparison}
    seen_contexts = {row["context_sha256"] for row in comparison if row["category"] == "reading"}
    seen_formats = {row["stratum"] for row in comparison if row["category"] == "structured_extraction"}
    rejected_arithmetic = set()
    if split == "dev" and comparison:
        dev_arithmetic = [row for row in items if row["category"] == "arithmetic" and row["stable_id"] not in seen_ids]
        final_arithmetic = [row for row in comparison if row["category"] == "arithmetic"]
        audit_rows = [
            {key: value for key, value in row.items() if key in {"id", "split", "variant_group_id", "prompt"}}
            for row in _leakage_rows(dev_arithmetic, "dev") + _leakage_rows(final_arithmetic, "general")
        ]
        for flag in _load_checker()(audit_rows):
            if flag["kind"] in {"EXACT", "NEAR"}:
                rejected_arithmetic.add(flag["left"][0] if flag["left"][0] not in seen_ids else flag["right"][0])
    for category, final_count in CATEGORY_COUNTS.items():
        count = 50 if split == "dev" else final_count
        pool = sorted(
            (
                row
                for row in items
                if row["category"] == category
                and row["stable_id"] not in seen_ids
                and row["stable_id"] not in rejected_arithmetic
            ),
            key=lambda row: selection_key(row["stable_id"]),
        )
        if category == "reading":
            selected = _context_quotas([row for row in pool if row["context_sha256"] not in seen_contexts], count // 2)
        elif category == "structured_extraction":
            formats = sorted({_text(row.get("stratum"), "extraction format") for row in pool})
            if len(formats) != 10 or seen_formats.intersection(formats):
                raise ValueError("extraction requires ten formats disjoint from the comparison manifest")
            groups = {format_id: [] for format_id in formats}
            for row in pool:
                groups[row["stratum"]].append(row)
            selected = [row for group in groups.values() for row in group[: count // 10]]
            if Counter(row["stratum"] for row in selected) != dict.fromkeys(formats, count // 10):
                raise ValueError("insufficient records in one or more extraction formats")
        else:
            selected = pool[:count]
            if split == "final" and category in {"instruction_following", "basic_coding"} and len(pool) != count:
                raise ValueError(f"{category} requires the complete {count}-item union")
        if len(selected) != count:
            raise ValueError(f"{category} has {len(selected)} eligible records, expected {count}")
        chosen.extend(sorted(selected, key=lambda row: selection_key(row["stable_id"])))
    return chosen


def build_manifest(suite, sources, *, split, tokenizer_path, max_new_tokens, comparison_rows=(), runtime=None):
    """Select the five-category roster from explicit local snapshots."""
    if split not in ("dev", "final") or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("split must be dev or final, and max_new_tokens must be a positive integer")
    required = _required_sources(split)
    if set(sources) != required or set(suite) != required:
        raise ValueError(f"{split} requires exactly these local sources: {sorted(required)}")
    items = []
    for category, source in sources.items():
        _validate_source(source, category, split)
        items.extend(_public_row(category, dict(row), source["source_split"]) for row in suite[category])
    if split == "dev":
        items.extend(append_original_dev_probes())
    comparison = tuple(comparison_rows)
    _validate_items(items)
    _validate_items(comparison)
    chosen = _select(items, comparison, split)
    peer_split = "general" if split == "dev" else "dev"
    own_split = "dev" if split == "dev" else "general"
    flags = (
        _load_checker()(_leakage_rows(chosen, own_split) + _leakage_rows(comparison, peer_split)) if comparison else []
    )
    audit_sources = {key: {k: v for k, v in data.items() if k != "rows_path"} for key, data in sources.items()}
    if split == "dev":
        probes = Path(__file__).with_name("general_regression_dev.py")
        probe_digest = hashlib.sha256(probes.read_bytes()).hexdigest()
        for category in set(CATEGORY_COUNTS) - required:
            audit_sources[category] = {
                "source_id": "halo/original-dev-probes",
                "source_split": "dev",
                "revision": probe_digest,
                "sha256": probe_digest,
                "license": "original project fixtures",
            }
    return {
        "schema_version": 1,
        "split": split,
        "tokenizer_path": _text(tokenizer_path, "tokenizer_path"),
        "max_new_tokens": max_new_tokens,
        "selection": {"method": "SHA-256(seed || stable_id)", "seed": SELECTION_SEED},
        "sources": audit_sources,
        "runtime": {} if runtime is None else runtime,
        "independent_cluster_design": dict.fromkeys(CATEGORY_COUNTS, False),
        "leakage": {
            "status": ("REVIEW_REQUIRED" if flags else "NO_FLAGS") if comparison else "PENDING_COMPARISON",
            "comparison_count": len(comparison),
            "flags": flags,
        },
        "items": chosen,
    }


def main(argv=None):
    """Read an offline input plan and emit a frozen roster."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--input-plan", type=Path, required=True)
    parser.add_argument("--compare-manifest", type=Path)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(ROOT):
        raise ValueError("write manifests outside the source checkout")
    plan = json.loads(args.input_plan.read_bytes())
    sources = plan["sources"]
    suite = {}
    for category, source in sources.items():
        raw = (args.input_plan.parent / source["rows_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"local export digest mismatch for {category}")
        suite[category] = [json.loads(line) for line in raw.splitlines() if line.strip()]
    comparison = ()
    if args.compare_manifest:
        peer = json.loads(args.compare_manifest.read_bytes())
        if peer.get("split") != ("final" if args.split == "dev" else "dev"):
            raise ValueError("comparison manifest must be from the opposite split")
        comparison = peer["items"]
    manifest = build_manifest(
        suite,
        sources,
        split=args.split,
        tokenizer_path=args.tokenizer_path,
        max_new_tokens=args.max_new_tokens,
        comparison_rows=comparison,
        runtime=plan.get("runtime"),
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(manifest, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
