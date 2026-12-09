"""Upload verified ShiftDispatch merged BF16 checkpoint + LoRA adapter from Modal Volume to HF Hub."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import modal

VOLUME_NAME = "shiftdispatch-sft-artifacts"
RUN_ID = "20261208T181405Z-c6dc510d-62b1bba7"
REPO_ID = "jamestrichmond/shiftdispatch-ministral-3-8b-sft"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"

EXPECTED_MERGED_SHA256 = {
    "model-00001-of-00004.safetensors": "c2303549e9a62cdf814b0a75d4088460ceacbae5b5ef20759778965562fd4771",
    "model-00002-of-00004.safetensors": "0c28a1cf835d57ce35739e1e8929017d8a4f1c70e876e0d3576d28f35db2c976",
    "model-00003-of-00004.safetensors": "d418faa36bf776531537ccecb12f12dd218d09c0c9873f5d58ab6375f431e1a7",
    "model-00004-of-00004.safetensors": "e7b30372435e1e317b20740ae9d5acc0fec6f84681fb2509ccdbb4f5d91bab3d",
}
EXPECTED_ADAPTER_SHA256 = "bbe89d61970e0ae982b940e27b8a3be86e347f757386a7ab0be31ac12be3bfd9"

MODEL_CARD = f"""---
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

# ShiftDispatch — Ministral 3 8B (SFT Merged BF16 + LoRA Adapter)

Post-trained checkpoint of `{BASE_MODEL}` (pinned revision `{BASE_REVISION}`) trained with **White Circle Halo (`halo:hopper-1.3.0`)** on `1x NVIDIA H200` on **Modal** for the White Circle Halo Competition (`ft-mistral` track).

## Model Summary

- **Task:** Auditable, recommendation-only (`execution_status: "NOT_EXECUTED"`) U.S. stationary-refrigeration field-service dispatch decisions (`PERMITTED`, `BLOCKED`, `MATERIALLY_UNCERTAIN`) across 7 constraint families, emitting unfenced schema-valid JSON grounded strictly in case-supplied factual evidence, approval, and missing-fact catalogs.
- **LoRA Targeting:** Language-only LoRA (`r=16`, `alpha=32`, `dropout=0.0`) across all `238` language-model projections (`34` decoder layers x `7` linear projections); `0` Pixtral vision-tower modules modified.
- **Repository Layout:**
  - Root (`/`): Standalone merged BF16 `Mistral3ForConditionalGeneration` checkpoint produced by `halo run merge-peft-adapters --dtype bf16 --device_map auto --no-trust_remote_code`.
  - `adapter/`: Unmerged PEFT LoRA adapter (`adapter_model.safetensors`, SHA-256 `{EXPECTED_ADAPTER_SHA256}`) plus tokenizer and Jinja chat template.
- **Prompt Determinism:** Trained and evaluated with explicit system message line `current_date: 2026-12-04` to eliminate host-calendar drift in the upstream Ministral 3 chat template.

## Training & Verification Summary (`{RUN_ID}`)

- **Corpus:** 420 deterministic counterfactual decision conversations (`140` independent incident groups x `3` decision classes, `20` groups per constraint family; `420/420` scorer passes; `0` leakage flags vs. dev, max 5-gram Jaccard `0.0315`).
- **Training Progression:** `159` optimizer steps (`3.0` epochs, cosine LR `1e-4`, `warmup_steps: 16`, effective batch size `8`, `seed: 17`); loss `0.5907` (step 1) -> `0.0364` (step 155) in `506.27s` (`8.44 min`) on `1x NVIDIA H200`.
- **Strict vLLM Serving Parity (`vLLM 0.32.0`, `T=0`, `bfloat16`):** `VLLM_SERVING_PARITY_VALID`; max absolute raw-logit diff vs. local PyTorch reference was `0.0625` (adapter) and `0.0625` (merged) against a `0.25` tolerance, with identical `output_token_ids`.
- **Development Split (`dev_manifest.json`, 60 cases x seeds `17, 43, 101`, `T=0.2`):**
  - Base `{BASE_MODEL}`: `0 / 180` (`0.00%`) strict case success (`180/180` JSON-stage failures).
  - Post-Trained ShiftDispatch Merged BF16: `165 / 180` (`91.67%`, `+91.67 pp`; `0` JSON/schema/truncation errors; `180/180` exact decision, action, and catalog grounding).

## Limitations

Recommendation-only dispatch outputs (`execution_status: "NOT_EXECUTED"`) with no live schedule mutation; U.S. federal EPA Section 608 stationary-refrigeration scope paired with explicitly fictional employer policy packets (no state or local regulatory packets); text-only LoRA adaptation over the 238 language projections of `Mistral3ForConditionalGeneration` with the Pixtral vision tower untouched.
"""

app = modal.App("shiftdispatch-hf-upload")
vol = modal.Volume.from_name(VOLUME_NAME)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub>=0.30.0")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    volumes={"/artifacts": vol},
    secrets=[modal.Secret.from_name("hf-token")],
)
def upload_to_hf(private: bool = False) -> dict:
    from huggingface_hub import HfApi

    run_dir = Path(f"/artifacts/runs/{RUN_ID}")
    merged_dir = run_dir / "merged"
    adapter_dir = run_dir / "hf_adapter"

    for shard, expected in EXPECTED_MERGED_SHA256.items():
        actual = _sha256(merged_dir / shard)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {shard}: {actual} != {expected}")
    actual_adapter = _sha256(adapter_dir / "adapter_model.safetensors")
    if actual_adapter != EXPECTED_ADAPTER_SHA256:
        raise ValueError(f"Adapter checksum mismatch: {actual_adapter} != {EXPECTED_ADAPTER_SHA256}")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=private, exist_ok=True)

    c1 = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(merged_dir),
        ignore_patterns=["README.md", "*.log"],
        commit_message=f"Upload verified 4-shard merged BF16 checkpoint ({RUN_ID})",
    )

    c2 = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(adapter_dir),
        path_in_repo="adapter",
        ignore_patterns=["README.md"],
        commit_message=f"Upload verified 238-module language-only LoRA adapter ({RUN_ID})",
    )

    c3 = api.upload_file(
        repo_id=REPO_ID,
        repo_type="model",
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        commit_message="Upload verified ShiftDispatch model card README.md",
    )

    return {
        "repo_id": REPO_ID,
        "private": private,
        "merged_commit": c1.oid,
        "adapter_commit": c2.oid,
        "readme_commit": c3.oid,
    }


@app.local_entrypoint()
def main(private: bool = False):
    print(upload_to_hf.remote(private=private))
