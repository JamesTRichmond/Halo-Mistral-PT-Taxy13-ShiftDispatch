"""Check dated prompt rendering and projection names from a pinned local Hub snapshot."""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

from competition.infra.validate_vllm_parity import MODEL_REVISION, verify_lora_modules, verify_prompt_dates

TEMPLATE_SHA256 = "338c134a61cf54e1d250a8f6c2e974c788c14ae97dd6e7b2491d5446ec472490"
TOKENIZER_CONFIG_SHA256 = "9ea1ba673223b06cbb2ad13af6c01b44aa45f2a17da7c7da7829048f325b41cc"
PINNED_DATE = "2026-12-04"
TEST_DATES = (date(2026, 12, 5), date(2027, 1, 1))


def _snapshot_bytes(path, expected_hash):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"hash mismatch: {path.name}")
    return raw


def _render(template_text, clock_date, messages, config):
    template = _compile_jinja_template(template_text)
    return template.render(
        messages=messages,
        bos_token=config["bos_token"],
        eos_token=config["eos_token"],
        add_generation_prompt=True,
        strftime_now=clock_date.strftime,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--system-message", required=True, type=Path)
    args = parser.parse_args()
    snapshot = args.snapshot
    template = _snapshot_bytes(snapshot / "chat_template.jinja", TEMPLATE_SHA256).decode("utf-8")
    config = json.loads(_snapshot_bytes(snapshot / "tokenizer_config.json", TOKENIZER_CONFIG_SHA256))
    tokenizer_file = snapshot / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    system = args.system_message.read_bytes().decode("utf-8")
    if f"current_date: {PINNED_DATE}" not in system.splitlines():
        raise ValueError("system message lacks the exact pinned date line")
    prompt = {"role": "user", "content": "Alex leaves mid-shift. Morgan has verified HR and EHS activation records."}
    messages = [{"role": "system", "content": system}, prompt]
    renders = []
    for clock_date in TEST_DATES:
        rendered = _render(template, clock_date, messages, config)
        renders.append(
            {
                "host_date": clock_date.isoformat(),
                "current_date": PINNED_DATE,
                "prompt_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
                "token_ids": tokenizer.encode(rendered, add_special_tokens=False).ids,
            }
        )
    verify_prompt_dates(renders)
    if _render(template, TEST_DATES[0], [prompt], config) == _render(template, TEST_DATES[1], [prompt], config):
        raise ValueError("the no-system-message control did not respond to the simulated clock")

    index_path = snapshot / "model.safetensors.index.json"
    weights = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    # The Hub uses the legacy checkpoint prefix. Transformers loads its decoder below model.language_model.
    legacy = "language_model.model."
    modules = {
        ("model.language_model." + name.removeprefix(legacy) if name.startswith(legacy) else name).rsplit(".", 1)[0]
        for name in weights
    }
    selected = verify_lora_modules(sorted(modules))
    sys.stdout.write(
        json.dumps(
            {
                "revision": MODEL_REVISION,
                "evidence_kind": "simulated_template_clock_and_static_hub_weight_index",
                "host_date_renders": renders,
                "no_system_message_control": "changes_with_date",
                "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
                "weight_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
                "matched_modules": selected,
            },
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
