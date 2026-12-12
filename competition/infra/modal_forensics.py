"""Analyze a finished held-out eval on the Modal volume: where the misses come from.

Reads <heldout_root>/<eval_run_id>/sft_eval/scores.jsonl against the staged manifest and prints a
forensics report: per-class and per-family success, the true-class x predicted-decision confusion
matrix, failure stages, and the most common scorer errors. Read-only over the volume; writes
forensics_report.json next to the scores.

    modal run competition/infra/modal_forensics.py            # newest eval on the volume
    modal run competition/infra/modal_forensics.py --eval-run-id <id>
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import modal

VOLUME_NAME = "shiftdispatch-sft-artifacts"
HELDOUT_ROOT = Path("/artifacts/heldout_evals")
CLASSES = ("PERMITTED", "BLOCKED", "MATERIALLY_UNCERTAIN")

app = modal.App("shiftdispatch-heldout-forensics")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")


def _load_rows(eval_dir):
    scores_path = eval_dir / "sft_eval" / "scores.jsonl"
    manifest_path = eval_dir / "manifest" / "eval_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in manifest["cases"]}
    rows = []
    with scores_path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            case = cases[record["case_id"]]
            rows.append(
                {
                    **record,
                    "decision_class": case["decision_class"],
                    "constraint_family": case["constraint_family"],
                    "variant_group_id": case["variant_group_id"],
                }
            )
    return rows


def _confusion(rows):
    matrix = defaultdict(Counter)
    for row in rows:
        true_class = row["decision_class"]
        predicted = (row.get("parsed_response") or {}).get("decision", "NO_JSON")
        matrix[true_class][predicted] += 1
    return {true: dict(sorted(counts.items(), key=lambda kv: -kv[1])) for true, counts in matrix.items()}


def _group_stats(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return {
        value: {
            "completions": len(group),
            "successes": sum(1 for row in group if row["success"]),
            "success_rate": round(sum(1 for row in group if row["success"]) / len(group), 4),
        }
        for value, group in sorted(grouped.items())
    }


def _error_counts(rows):
    errors = Counter()
    for row in rows:
        if row["success"]:
            continue
        for message in row["errors"]:
            errors[message] += 1
    return dict(sorted(errors.items(), key=lambda kv: -kv[1])[:15])


def _worst_groups(rows, limit=20):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["variant_group_id"]].append(row)
    ranked = sorted(
        (
            (
                group,
                sum(1 for row in group_rows if row["success"]),
                len(group_rows),
                group_rows[0]["constraint_family"],
            )
            for group, group_rows in by_group.items()
        ),
        key=lambda item: item[1] / item[2],
    )
    return [
        {"variant_group_id": group, "successes": successes, "completions": total, "constraint_family": family}
        for group, successes, total, family in ranked[:limit]
    ]


def analyze(eval_dir) -> dict:
    rows = _load_rows(eval_dir)
    report = {
        "eval_dir": str(eval_dir),
        "completions": len(rows),
        "overall_success_rate": round(sum(1 for row in rows if row["success"]) / len(rows), 4),
        "per_true_class": _group_stats(rows, "decision_class"),
        "per_constraint_family": _group_stats(rows, "constraint_family"),
        "confusion_true_x_predicted_decision": _confusion(rows),
        "failure_stages": dict(Counter(row["stage"] for row in rows if not row["success"]).most_common()),
        "top_failure_errors": _error_counts(rows),
        "weakest_variant_groups": _worst_groups(rows),
    }
    (eval_dir / "forensics_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


@app.function(image=image, cpu=2.0, memory=4096, timeout=600, volumes={"/artifacts": vol})
def run_forensics(eval_run_id: str) -> dict:
    vol.reload()
    if eval_run_id:
        eval_dir = HELDOUT_ROOT / eval_run_id
        if not (eval_dir / "sft_eval" / "scores.jsonl").is_file():
            raise FileNotFoundError(f"no scores.jsonl under {eval_dir}")
    else:
        candidates = sorted(
            (p for p in HELDOUT_ROOT.iterdir() if (p / "sft_eval" / "scores.jsonl").is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError(f"no finished evals under {HELDOUT_ROOT}")
        eval_dir = candidates[-1]
    report = analyze(eval_dir)
    vol.commit()
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return {"report": str(eval_dir / "forensics_report.json")}


@app.local_entrypoint()
def main(eval_run_id: str = ""):
    sys.stdout.write(f"{run_forensics.remote(eval_run_id)}\n")
