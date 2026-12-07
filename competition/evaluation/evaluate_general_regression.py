"""Run the pinned general-regression prompts and score them without network services."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

from competition.evaluation.evaluate_shift_dispatch import ConfirmedModelTimeout, _backend, _tokenizer_assets
from competition.evaluation.general_regression_scorers import make_ifeval_runner, make_mbpp_runner, score_case

SEEDS = (17, 43, 101)
CATEGORIES = {
    "reading": 1000,
    "arithmetic": 1000,
    "instruction_following": 541,
    "structured_extraction": 1000,
    "basic_coding": 427,
}
ARTIFACTS = Path(__file__).resolve().parent


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _tree_hash(root):
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and not ({".git", "__pycache__"} & set(path.relative_to(root).parts))
    )
    if not files:
        raise ValueError("IFEval checkout has no source files")
    digest = hashlib.sha256()
    for path in files:
        if path.is_symlink():
            raise ValueError("IFEval checkout may not point outside the prefetched source tree")
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(_file_hash(path)))
    return digest.hexdigest()


def load_manifest(path):
    """Read a frozen roster and enforce its exact split and per-stratum sizes."""
    data = path.read_bytes()
    manifest = json.loads(data)
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("expected a version-1 general regression manifest")
    split = manifest.get("split")
    if split not in {"dev", "final"}:
        raise ValueError("regression manifest split must be dev or final")
    counts = Counter()
    reading = Counter()
    extraction = Counter()
    seen = set()
    for row in manifest["items"]:
        ident, category = row["stable_id"], row["category"]
        if not all(isinstance(s, str) and s.strip() for s in (ident, row["cluster_id"], row["prompt"])):
            raise ValueError("stable ID, cluster ID and prompt must be nonempty strings")
        if ident in seen or category not in CATEGORIES or not isinstance(row["gold"], dict):
            raise ValueError(f"duplicate item, invalid category or missing gold: {ident}")
        seen.add(ident)
        counts[category] += 1
        if category == "reading":
            stratum = "answerable" if row["gold"]["answers"] else "unanswerable"
            if row["stratum"] != stratum:
                raise ValueError(f"reading answerability stratum disagrees with gold: {ident}")
            reading[stratum] += 1
        if category == "structured_extraction":
            if not isinstance(row["stratum"], str) or not row["stratum"].strip():
                raise ValueError(f"missing extraction format: {ident}")
            extraction[row["stratum"]] += 1
    expected = CATEGORIES if split == "final" else dict.fromkeys(CATEGORIES, 50)
    reading_size, format_size = (500, 100) if split == "final" else (25, 5)
    if (
        counts != expected
        or reading != {"answerable": reading_size, "unanswerable": reading_size}
        or len(extraction) != 10
        or set(extraction.values()) != {format_size}
    ):
        raise ValueError(f"invalid {split} category or stratum counts: {dict(counts)}, {reading}, {extraction}")
    return manifest, _sha(data)


def _make_runners(manifest, directory):
    runtime = manifest["runtime"]
    ifeval = (directory / runtime["ifeval_path"]).resolve(strict=True)
    runner = (directory / runtime["mbpp_runner_path"]).resolve(strict=True)
    evidence = (directory / runtime["mbpp_evidence_path"]).resolve(strict=True)
    pins = {
        "ifeval_sha256": _tree_hash(ifeval),
        "mbpp_runner_sha256": _file_hash(runner),
        "mbpp_evidence_sha256": _file_hash(evidence),
    }
    if any(runtime.get(key) != digest for key, digest in pins.items()):
        raise ValueError("regression scoring runtime differs from the local manifest pins")
    return make_ifeval_runner(ifeval), make_mbpp_runner(runner, evidence), pins


def evaluate_rows(items, render, generate, raw_log, score_log, *, ifeval_runner, coding_runner):
    """Record each response before scoring, and keep failed infrastructure attempts unscored."""
    counts = {category: Counter() for category in CATEGORIES}
    for row in items:
        category = row["category"]
        prompt, token_ids = render(row["prompt"])
        for seed in SEEDS:
            start = perf_counter()
            failure = None
            try:
                raw, result_ids, complete = generate(token_ids, seed)
                outcome = "RESPONSE" if complete else "TRUNCATED"
            except ConfirmedModelTimeout:
                raw, result_ids, outcome = None, [], "MODEL_TIMEOUT"
            except (OSError, RuntimeError) as error:
                raw, result_ids, outcome, failure = None, [], "INFRASTRUCTURE_FAILURE", error
            identity = {"stable_id": row["stable_id"], "category": category, "seed": seed}
            raw_log.write(
                json.dumps(
                    {
                        **identity,
                        "cluster_id": row["cluster_id"],
                        "prompt": prompt,
                        "prompt_sha256": _sha(prompt.encode("utf-8")),
                        "input_token_ids": token_ids,
                        "output_token_ids": result_ids,
                        "raw_response": raw,
                        "latency_seconds": perf_counter() - start,
                        "request_outcome": outcome,
                    }
                )
                + "\n"
            )
            raw_log.flush()
            success = None if failure is not None else False
            if outcome == "RESPONSE":
                try:
                    success = score_case(category, row, raw, coding_runner=coding_runner, ifeval_runner=ifeval_runner)
                    if type(success) is not bool:
                        raise RuntimeError("regression scorer must return a strict boolean")
                    outcome = "MATCH" if success else "INCORRECT"
                except (OSError, RuntimeError, ValueError) as error:
                    outcome, success, failure = "SCORING_BLOCKED", None, error
            score_log.write(json.dumps({**identity, "success": success, "stage": outcome}) + "\n")
            score_log.flush()
            if failure is not None:
                raise failure
            counts[category][outcome] += 1
    return {
        category: {
            "completions": sum(counter.values()),
            "successes": counter["MATCH"],
            "stages": dict(sorted(counter.items())),
        }
        for category, counter in counts.items()
    }


def _installed_versions():
    versions = {}
    for name in ("torch", "transformers", "tokenizers", "numpy", "accelerate", "safetensors", "nltk"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--seeds", required=True, type=int, nargs=3)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if tuple(args.seeds) != SEEDS:
        parser.error("the ordered seed set must be 17 43 101")
    if args.output_dir.resolve().is_relative_to(ARTIFACTS.parents[1]):
        parser.error("--output-dir must be outside the checkout")
    model = args.model.resolve(strict=True)
    if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
        parser.error("--model must be a prefetched full local checkpoint")
    config = (model / "config.json").read_bytes()
    if json.loads(config).get("model_type") != "mistral3":
        parser.error("--model must use the Mistral 3 composite architecture")
    manifest, manifest_digest = load_manifest(args.manifest)
    cap = manifest["max_new_tokens"]
    if type(cap) is not int or cap < 1:
        parser.error("max_new_tokens must be a positive integer")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1"
    )
    pins = json.loads((ARTIFACTS / "model_pins.json").read_bytes())
    directory = args.manifest.resolve().parent
    tokenizer = (directory / manifest["tokenizer_path"]).resolve(strict=True)
    _tokenizer_assets(tokenizer, pins)
    ifeval, coding, scoring_runtime = _make_runners(manifest, directory)
    date = pins["current_date"]
    system = f"current_date: {date}\nFollow the user's instructions exactly."
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipt = {
        "model_path": str(model),
        "model_config_sha256": _sha(config),
        "protocol": {
            "manifest_sha256": manifest_digest,
            "seeds": SEEDS,
            "sampling": {"temperature": 0.2, "top_p": 1.0, "top_k": 0, "max_new_tokens": cap},
            "tokenizer_pins": pins,
            "system_message_sha256": _sha(system.encode("utf-8")),
            "versions": _installed_versions(),
            "scoring_runtime": scoring_runtime,
            "implementation": {
                name: _file_hash(ARTIFACTS / name)
                for name in (
                    "evaluate_general_regression.py",
                    "general_regression_scorers.py",
                    "evaluate_shift_dispatch.py",
                )
            },
        },
    }
    (args.output_dir / "run.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    render, generate = _backend(model, tokenizer, system, date, cap, use_shift_schema=False)
    with (
        (args.output_dir / "responses.jsonl").open("x", encoding="utf-8") as raw_log,
        (args.output_dir / "scores.jsonl").open("x", encoding="utf-8") as score_log,
    ):
        categories = evaluate_rows(
            manifest["items"], render, generate, raw_log, score_log, ifeval_runner=ifeval, coding_runner=coding
        )
    result = {"split": manifest["split"], "categories": categories}
    serialized = json.dumps(result, sort_keys=True) + "\n"
    (args.output_dir / "summary.json").write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
