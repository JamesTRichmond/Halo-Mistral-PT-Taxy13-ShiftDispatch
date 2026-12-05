"""Validate vLLM adapter/merged parity evidence for fixed deterministic prompts."""

import argparse
import json
import sys
from pathlib import Path


def validate(evidence):
    if evidence.get("temperature") != 0:
        raise ValueError("parity smoke must use temperature zero")
    if evidence.get("current_date") != "2026-12-04":
        raise ValueError("current_date is not pinned")
    for key in ("model_revision", "tokenizer_revision", "engine_revision", "dtype"):
        if not evidence.get(key):
            raise ValueError(f"missing {key}")
    rows = evidence.get("rows", [])
    if not rows:
        raise ValueError("no parity rows")
    for row in rows:
        if row["adapter"]["prompt_sha256"] != row["merged"]["prompt_sha256"]:
            raise ValueError("prompt bytes differ")
        if row["adapter"]["input_token_ids"] != row["merged"]["input_token_ids"]:
            raise ValueError("input token IDs differ")
        if row["adapter"]["output_token_ids"] != row["merged"]["output_token_ids"]:
            raise ValueError("output token IDs differ")
        if row["adapter"]["finish_reason"] != row["merged"]["finish_reason"]:
            raise ValueError("finish reason differs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence")
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text())
    validate(evidence)
    sys.stdout.write("VLLM_SERVING_PARITY_VALID\n")


if __name__ == "__main__":
    main()
