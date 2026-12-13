"""Upload the round-2 ShiftDispatch merged BF16 checkpoint + LoRA adapter to HF Hub."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import modal

VOLUME_NAME = "shiftdispatch-sft-artifacts"
MERGED_DIR = Path("/artifacts/sft_round2/merged")
ADAPTER_DIR = Path("/artifacts/sft_round2/checkpoints/checkpoint-789")
EVAL_RECEIPT = {
    "eval_run_id": "20261213T011600Z-heldout240-round2",
    "manifest_sha256": "5f7638fca2021d8ebbc65205dccf9f1a59790e00c697f23577eb6ac882e6699b",
    "summary_sha256": "77d4e7bef6074bc6bf3cd34344e806c47deba157419c9bed112ad6a04d42f29d",
}
REPO_ID = "jamestrichmond/shiftdispatch-ministral-3-8b-sft"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
RUN_ID = "sft-round2-20261212"
ADAPTER_IGNORE = ["optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state*.pth", "*.log"]

app = modal.App("shiftdispatch-hf-upload-round2")
vol = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub>=0.30.0")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_and_hash() -> dict:
    # A merged checkpoint has config.json and weight shards but no adapter_config.json; the
    # adapter directory is the one that must carry it.
    if not (MERGED_DIR / "config.json").is_file() or not any(MERGED_DIR.glob("*.safetensors")):
        raise FileNotFoundError(f"round-2 merged checkpoint incomplete under {MERGED_DIR}")
    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"round-2 LoRA adapter not found under {ADAPTER_DIR}")
    return {
        "merged": {path.name: _sha256(path) for path in sorted(MERGED_DIR.glob("*.safetensors"))},
        "adapter": _sha256(ADAPTER_DIR / "adapter_model.safetensors"),
    }


def _model_card(hashes: dict) -> str:
    merged_sha = hashes["merged"][sorted(hashes["merged"])[0]]
    return f"""---
base_model: {BASE_MODEL}
library_name: transformers
license: apache-2.0
pipeline_tag: text-generation
tags:
- halo-competition
- ft-mistral
- ministral-3
- lora
- merged
- structured-output
- field-service-dispatch
---

# ShiftDispatch — Ministral 3 8B (SFT Round 2, Merged BF16 + LoRA Adapter)

Round-2 post-trained checkpoint of `{BASE_MODEL}` (pinned revision `{BASE_REVISION}`) trained with
**White Circle Halo (`halo:hopper-1.3.0`)** on `1x NVIDIA H200` on **Modal** for the White Circle Halo
Competition (`ft-mistral` track). Round 2 retrains the same language-only LoRA recipe
(`r=16`, `alpha=32`, `dropout=0.0`, all `238` language projections, `0` Pixtral modules) on the
expanded `2,100`-row corpus: the verified `420`-row counterfactual corpus plus `4` renamed
surface variants per family group, every row re-verified through the frozen strict scorer with
`0` dev/sealed leakage flags.

## Evaluation (frozen evaluator, `T=0.2`, seeds `17, 43, 101`)

- **Held-out (240 cases x 3 seeds = 720):** `463 / 720` strict case successes (`64.31%`), up from
  round 1's `449 / 720` (`62.36%`). Eval receipt `{EVAL_RECEIPT["eval_run_id"]}`,
  summary SHA-256 `{EVAL_RECEIPT["summary_sha256"]}`. Per class: `MATERIALLY_UNCERTAIN 240/240`,
  `BLOCKED 122/240`, `PERMITTED 101/240`.
- **Development gate (60 cases x 3 seeds = 180):** `165 / 180` (`91.67%`), held at the round-1 level.
- **Base model:** `0 / 720` strict (`0.00%`).

## Repository layout

- Root (`/`): standalone merged BF16 `Mistral3ForConditionalGeneration` checkpoint
  (`{len(hashes["merged"])}` shards; first shard SHA-256 `{merged_sha}`).
- `adapter/`: unmerged round-2 PEFT LoRA adapter (`adapter_model.safetensors`, SHA-256
  `{hashes["adapter"]}`).

## Limitations

Recommendation-only dispatch outputs (`execution_status: "NOT_EXECUTED"`) with no live schedule
mutation; U.S. federal EPA Section 608 stationary-refrigeration scope paired with explicitly
fictional employer policy packets; text-only LoRA adaptation with the Pixtral vision tower untouched.
"""


@app.function(
    image=image,
    cpu=2.0,
    memory=8192,
    timeout=21600,
    volumes={"/artifacts": vol},
    secrets=[modal.Secret.from_name("hf-token")],
)
def upload_to_hf() -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415

    hashes = _verify_and_hash()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
    c1 = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(MERGED_DIR),
        ignore_patterns=["README.md", "*.log"],
        commit_message="Upload round-2 merged BF16 checkpoint (sft-round2, 463/720 held-out)",
    )
    c2 = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(ADAPTER_DIR),
        path_in_repo="adapter",
        ignore_patterns=ADAPTER_IGNORE + ["README.md"],
        commit_message=f"Upload round-2 language-only LoRA adapter ({RUN_ID})",
    )
    c3 = api.upload_file(
        repo_id=REPO_ID,
        repo_type="model",
        path_or_fileobj=_model_card(hashes).encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Round-2 model card: 463/720 held-out, 165/180 dev",
    )
    receipt = {
        "merged_commit": c1.oid,
        "adapter_commit": c2.oid,
        "model_card_commit": c3.oid,
        "eval_receipt": EVAL_RECEIPT,
        "merged_sha256": hashes["merged"],
        "adapter_sha256": hashes["adapter"],
    }
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    return receipt


@app.local_entrypoint()
def main():
    sys.stdout.write(f"{upload_to_hf.remote()}\n")
