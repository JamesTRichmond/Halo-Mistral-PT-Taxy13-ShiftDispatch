"""Reproducible clean-checkout wrapper for evaluate_shift_dispatch.py accepting HF Hub IDs or local paths."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent
REPO_ROOT = ARTIFACTS.parents[1]


def _stage_pinned_tokenizer(dest: Path, pins: dict) -> None:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        cached = hf_hub_download(
            repo_id=pins["tokenizer_id"],
            filename=filename,
            revision=pins["tokenizer_revision"],
        )
        shutil.copy2(cached, dest / filename)


def _resolve_model_dir(model_ref: str, scratch: Path, pins: dict) -> Path:
    local = Path(model_ref).expanduser()
    if local.exists():
        return local.resolve()

    from huggingface_hub import snapshot_download

    target = scratch / "model"
    revision = pins["model_revision"] if model_ref == pins["model_id"] else None
    snapshot_download(
        repo_id=model_ref,
        revision=revision,
        local_dir=str(target),
        ignore_patterns=["adapter/*", "README.md", "*.md"],
    )
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF Hub repo ID or local merged checkpoint path")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data-generation/shiftdispatch/dev_manifest.json",
        help="Path to ShiftDispatch evaluation manifest",
    )
    parser.add_argument("--seeds", nargs=3, type=int, default=[17, 43, 101])
    parser.add_argument("--output-dir", required=True, type=Path, help="New output directory outside the checkout")
    args = parser.parse_args(argv)

    pins = json.loads((ARTIFACTS / "model_pins.json").read_text(encoding="utf-8"))
    manifest_path = args.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer_dir = (manifest_path.parent / manifest["tokenizer_path"]).resolve()

    with tempfile.TemporaryDirectory(prefix="shiftdispatch-eval-") as tmp:
        scratch = Path(tmp)
        model_dir = _resolve_model_dir(args.model, scratch, pins)
        if not tokenizer_dir.exists():
            _stage_pinned_tokenizer(tokenizer_dir, pins)

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
        cmd = [
            sys.executable,
            "-m",
            "competition.evaluation.evaluate_shift_dispatch",
            "--model",
            str(model_dir),
            "--manifest",
            str(manifest_path),
            "--seeds",
            *(str(s) for s in args.seeds),
            "--output-dir",
            str(args.output_dir.expanduser().resolve()),
        ]
        return subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
