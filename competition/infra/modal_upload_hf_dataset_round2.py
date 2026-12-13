"""Upload the round-2 expanded ShiftDispatch SFT corpus to HF Hub as a dataset."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import modal

VOLUME_NAME = "shiftdispatch-sft-artifacts"
CORPUS_DIR = Path("/artifacts/sft_round2/corpus")
REPO_ID = "jamestrichmond/shiftdispatch-sft-2100"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"

REQUIRED_FILES = ("fixtures.jsonl", "conversations.jsonl", "verification.json")

DATASET_CARD = f"""---
license: apache-2.0
task_categories:
- text-generation
tags:
- halo-competition
- ft-mistral
- shiftdispatch
- structured-output
configs:
- config_name: conversations
  data_files: conversations.jsonl
- config_name: fixtures
  data_files: fixtures.jsonl
---

# ShiftDispatch SFT Round-2 Corpus (2,100 rows)

The verified 420-row counterfactual ShiftDispatch corpus expanded to 2,100 rows with renamed
family variants (`4` per incident group), produced by
`data-generation/shiftdispatch/expand_sft_corpus.py` from
[`jamestrichmond/shiftdispatch-sft-420`](https://huggingface.co/datasets/jamestrichmond/shiftdispatch-sft-420).
Every row passes the frozen strict scorer (`competition/evaluation/shift_dispatch_scorer.py`)
and the full Stage-1 verification gates, with zero dev/sealed leakage flags.

- **`fixtures.jsonl`**: verified case rows (`prompt`, `case` with catalogs and accepted plans,
  `answer`, `decision_class`, `constraint_family`, `variant_group_id`).
- **`conversations.jsonl`**: Halo SFT conversations (`prompt` message list with the frozen
  dated system message and the serialized gold answer), the exact training format.
- **`verification.json`**: the Stage-1 gate report over the whole expanded set
  (`2,100` rows, `2,100` scorer passes, groups balanced per family and decision class).

Used to train [`jamestrichmond/shiftdispatch-ministral-3-8b-sft`](https://huggingface.co/jamestrichmond/shiftdispatch-ministral-3-8b-sft)
(round 2: 463/720 held-out strict case success, 165/180 dev) with White Circle Halo for the
Halo Competition `ft-mistral` track. Base model `{BASE_MODEL}`; fictional employer policy
packets; U.S. EPA Section 608 federal rules as published review packets.
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


app = modal.App("shiftdispatch-hf-dataset-upload-round2")
vol = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub>=0.30.0")


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    timeout=7200,
    volumes={"/artifacts": vol},
    secrets=[modal.Secret.from_name("hf-token")],
)
def upload_dataset() -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    missing = [name for name in REQUIRED_FILES if not (CORPUS_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"expanded corpus incomplete under {CORPUS_DIR}: missing {missing}")
    rows = sum(1 for _ in (CORPUS_DIR / "conversations.jsonl").open("r", encoding="utf-8"))
    verification = json.loads((CORPUS_DIR / "verification.json").read_text(encoding="utf-8"))
    if verification.get("expanded_rows") != rows:
        raise ValueError(
            f"verification.json expanded_rows {verification.get('expanded_rows')} != {rows} conversation rows"
        )
    if verification.get("scorer_passes") != rows:
        raise ValueError(f"verification.json scorer_passes {verification.get('scorer_passes')} != {rows}")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    commit = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="dataset",
        folder_path=str(CORPUS_DIR),
        ignore_patterns=["*.log", "expand.log"],
        commit_message="Upload round-2 expanded ShiftDispatch corpus (2,100 scorer-verified rows)",
    )
    api.upload_file(
        repo_id=REPO_ID,
        repo_type="dataset",
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Round-2 dataset card",
    )
    receipt = {
        "dataset_commit": commit.oid,
        "repo_id": REPO_ID,
        "rows": rows,
        "files": {name: _sha256(CORPUS_DIR / name) for name in REQUIRED_FILES},
    }
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    return receipt


@app.local_entrypoint()
def main():
    sys.stdout.write(f"{upload_dataset.remote()}\n")
