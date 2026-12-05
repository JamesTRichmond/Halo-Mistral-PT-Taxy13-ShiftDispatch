"""Validate recorded MBPP sandbox evidence before model code can execute."""

import argparse
import json
import sys
from pathlib import Path

REQUIRED_TRUE = {
    "network_denied",
    "outside_write_denied",
    "secrets_absent",
    "cpu_limit_enforced",
    "memory_limit_enforced",
    "file_size_limit_enforced",
    "open_file_limit_enforced",
    "process_limit_enforced",
    "wall_time_enforced",
    "descendants_killed",
    "clean_task_directory",
    "symmetric_base_trained",
}


def validate(evidence):
    missing = sorted(REQUIRED_TRUE - evidence.keys())
    failed = sorted(key for key in REQUIRED_TRUE if evidence.get(key) is not True)
    required_text = ("image_digest", "launcher_revision", "captured_utc")
    empty = sorted(key for key in required_text if not evidence.get(key))
    if missing or failed or empty:
        raise ValueError(f"missing={missing}; failed={failed}; empty={empty}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence")
    args = parser.parse_args()
    evidence = json.loads(Path(args.evidence).read_text())
    validate(evidence)
    sys.stdout.write("MBPP_SANDBOX_EVIDENCE_VALID\n")


if __name__ == "__main__":
    main()
