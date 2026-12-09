"""Evaluate base Ministral-3-8B checkpoint on the 240-case held-out manifest on Modal H200."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import modal

_THIS_FILE = Path(__file__).resolve()
ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else Path("/opt/shift")
ARTIFACT_VOLUME_NAME = "shiftdispatch-sft-artifacts"
SFT_RUN_ID = "20261208T181405Z-c6dc510d-62b1bba7"
MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
MANIFEST_REL = Path("data-generation/shiftdispatch/eval_manifest.json")
SEEDS = (17, 43, 101)
GPU = "H200"
TIMEOUT_SECONDS = 7200

app = modal.App("shiftdispatch-h200-heldout-base-eval")
artifact_volume = modal.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=False)

eval_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9",
        add_python="3.12",
    )
    .entrypoint([])
    .run_commands("/usr/bin/python3 -m pip install --break-system-packages jsonschema==4.26.0")
    .add_local_file(
        ROOT / "competition/infra/prefetch_h200_snapshot.py",
        "/opt/shift/competition/infra/prefetch_h200_snapshot.py",
        copy=True,
    )
    .run_commands(
        f"/usr/bin/python3 /opt/shift/competition/infra/prefetch_h200_snapshot.py {MODEL_ID} {MODEL_REVISION} /opt/ministral-base"
    )
    .add_local_dir(ROOT / "competition/evaluation", "/opt/shift/competition/evaluation", copy=True)
    .add_local_file(ROOT / str(MANIFEST_REL), f"/opt/shift/{MANIFEST_REL}", copy=True)
    .run_commands(
        "mkdir -p /opt/shift/local-artifacts/ministral-tokenizer && "
        "cp /opt/ministral-base/tokenizer_config.json /opt/ministral-base/tokenizer.json /opt/ministral-base/chat_template.jinja /opt/shift/local-artifacts/ministral-tokenizer/"
    )
    .env({"PYTHONPATH": "/opt/shift"})
)


@app.function(
    image=eval_image,
    gpu=GPU,
    memory=65536,
    timeout=TIMEOUT_SECONDS,
    volumes={"/artifacts": artifact_volume},
    block_network=True,
    retries=0,
)
def run_heldout_base_eval(eval_run_id: str) -> dict:
    artifact_volume.reload()
    base_dir = Path("/opt/ministral-base")
    if not (base_dir / "config.json").is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_dir}")

    heldout_root = Path("/artifacts/heldout_evals")
    stage_root = heldout_root / eval_run_id
    manifest_src = Path(f"/opt/shift/{MANIFEST_REL}")
    manifest_dst = stage_root / "manifest/eval_manifest.json"
    tok_dst = heldout_root / "local-artifacts/ministral-tokenizer"
    tok_dst.parent.mkdir(parents=True, exist_ok=True)
    if not tok_dst.exists():
        subprocess.run(["cp", "-r", "/opt/shift/local-artifacts/ministral-tokenizer", str(tok_dst)], check=True)
    manifest_dst.parent.mkdir(parents=True, exist_ok=True)
    manifest_dst.write_bytes(manifest_src.read_bytes())

    out_dir = stage_root / "base_eval"
    cmd = [
        "/usr/bin/python3",
        "-m",
        "competition.evaluation.evaluate_shift_dispatch",
        "--model",
        str(base_dir),
        "--manifest",
        str(manifest_dst),
        "--seeds",
        *(str(s) for s in SEEDS),
        "--output-dir",
        str(out_dir),
    ]
    env = {
        **os.environ,
        "PYTHONPATH": "/opt/shift",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    subprocess.run(cmd, env=env, check=True)
    artifact_volume.commit()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    summary_sha256 = hashlib.sha256((out_dir / "summary.json").read_bytes()).hexdigest()
    return {
        "eval_run_id": eval_run_id,
        "model_id": MODEL_ID,
        "sft_run_id": SFT_RUN_ID,
        "manifest_sha256": hashlib.sha256(manifest_dst.read_bytes()).hexdigest(),
        "summary_sha256": summary_sha256,
        "summary": summary,
    }


@app.local_entrypoint()
def main(
    sft_json: str = "/Users/jamesrichmond/Halo/shiftdispatch-runs/heldout-eval-240.json",
    paired_json: str = "/Users/jamesrichmond/Halo/shiftdispatch-runs/heldout-eval-240-paired.json",
):
    import time

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-heldout240-base"
    base_res = run_heldout_base_eval.remote(run_id)
    sft_path = Path(sft_json).expanduser().resolve()
    sft_res = json.loads(sft_path.read_text(encoding="utf-8")) if sft_path.is_file() else None

    paired = {
        "manifest_path": str(MANIFEST_REL),
        "manifest_sha256": base_res["manifest_sha256"],
        "seeds": list(SEEDS),
        "base": base_res,
        "sft": sft_res,
    }
    out_path = Path(paired_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(paired, indent=2))
