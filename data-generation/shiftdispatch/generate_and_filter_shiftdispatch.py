"""Generate and pass@k filter pre-scored offline GRPO rows for ShiftDispatch RL.

Rolls out N completions per verified fixture case against a vLLM chat endpoint serving the
merged SFT checkpoint, scores each completion with the frozen strict scorer
(``competition.evaluation.shift_dispatch_scorer.score_response``), keeps only the Goldilocks
groups (1..6 strict passes out of 8 by default), and writes ``shiftdispatch_grpo_offline.jsonl``
rows (``prompt`` / ``completions`` / ``rewards``) for Halo ``grpo/offline``, plus
``rlvr_filter_report.json``. Cases are read in the ``fixtures.jsonl`` format
``build_sft_fixtures.py --corpus-output-dir`` writes; rows overlapping the held-out or dev
manifests by case ID or normalized prompt hash are refused, so RL never trains on evaluation
material. Every prompt embeds the frozen dated system message, so the Ministral-3 chat template
never injects a calendar-date default and train vs. eval cannot drift across days.

    python data-generation/shiftdispatch/generate_and_filter_shiftdispatch.py \
        --cases /tmp/shiftdispatch-sft-fixtures/fixtures.jsonl \
        --vllm-endpoint http://127.0.0.1:8000/v1 \
        --model jamestrichmond/shiftdispatch-ministral-3-8b-sft \
        --out-dir "$HALO_DATA_ROOT/shiftdispatch_rlvr"
"""

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(Path(__file__).resolve().parent), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from build_sft_fixtures import canonical_system_message, serialize_answer  # noqa: E402
from check_leakage import normalize  # noqa: E402

from competition.evaluation.shift_dispatch_scorer import score_response  # noqa: E402

STRICT_REWARD = 1.0
SEMANTIC_REWARD = 0.7
SCHEMA_REWARD = 0.2
PARSE_REWARD = 0.0
STAGE_REWARDS = {
    "STRICT_SUCCESS": STRICT_REWARD,
    "SEMANTIC": SEMANTIC_REWARD,
    "SCHEMA": SCHEMA_REWARD,
    "JSON": PARSE_REWARD,
    "MODEL_TIMEOUT": PARSE_REWARD,
    "INFRASTRUCTURE_FAILURE": PARSE_REWARD,
}


def prompt_fingerprint(prompt):
    """Normalized-prompt SHA-256, matching the leakage checker's text normalization."""
    return hashlib.sha256(normalize(prompt).encode("utf-8")).hexdigest()


def load_cases(paths):
    """Verified fixture rows keyed by case ID; every gold answer must still pass the scorer."""
    cases = {}
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                case = row["case"]
                if row["id"] in cases:
                    raise ValueError(f"duplicate case ID {row['id']}")
                verdict = score_response(serialize_answer(row["answer"]), case)
                if verdict["success"] is not True:
                    raise ValueError(f"scorer rejected {row['id']}: {verdict['stage']} {verdict['errors']}")
                cases[row["id"]] = row
    if not cases:
        raise ValueError("no fixture cases loaded")
    return cases


def load_heldout_fingerprints(manifest_paths):
    """Case IDs and normalized prompt hashes that must never reach RL training."""
    blocked_ids = set()
    blocked_prompts = set()
    for manifest_path in manifest_paths:
        manifest = json.loads(Path(manifest_path).read_bytes())
        for case in manifest["cases"]:
            blocked_ids.add(case["id"])
            blocked_prompts.add(prompt_fingerprint(case["prompt"]))
    return blocked_ids, blocked_prompts


def reject_leakage(cases, blocked_ids, blocked_prompts):
    """Fail loudly on any overlap between the RL pool and held-out material."""
    leaked = [
        case_id
        for case_id, row in cases.items()
        if case_id in blocked_ids or prompt_fingerprint(row["prompt"]) in blocked_prompts
    ]
    if leaked:
        raise ValueError(f"{len(leaked)} cases overlap held-out material; first: {leaked[0]}")


def shaped_reward(raw_completion, case):
    """Stage-shaped reward: parse 0.0, schema 0.2, semantic miss 0.7, strict success 1.0."""
    verdict = score_response(raw_completion, case)
    stage = verdict["stage"]
    if stage not in STAGE_REWARDS:
        raise ValueError(f"scorer returned an unmapped stage {stage!r}")
    return STAGE_REWARDS[stage], verdict["stage"]


async def rollout_case(client, sem, endpoint, model, system, row, n_rollouts, temperature, max_tokens):
    """One server call for N completions; no top_p/top_k/min_p/repetition_penalty cut is sent."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": row["prompt"]},
        ],
        "n": n_rollouts,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # vLLM serves n completions in one non-streaming response, so a queued batch can sit silent for
    # minutes before its first byte: the read timeout is the generous one, retries absorb a dropped
    # connection mid-run.
    async with sem:
        for attempt in (1, 2, 3):
            try:
                response = await client.post(f"{endpoint.rstrip('/')}/chat/completions", json=payload)
                response.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(5 * attempt)
        data = response.json()

    completions = [choice["message"]["content"] for choice in data["choices"]]
    if len(completions) != n_rollouts:
        raise ValueError(f"server returned {len(completions)} of {n_rollouts} completions for {row['id']}")
    rewards, stages = zip(*(shaped_reward(completion, row["case"]) for completion in completions), strict=True)
    return row, completions, list(rewards), list(stages)


def build_offline_row(system, row, completions, rewards):
    return {
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": row["prompt"]},
        ],
        "completions": [[{"role": "assistant", "content": completion}] for completion in completions],
        "rewards": rewards,
    }


async def run_pipeline(args):
    system = canonical_system_message(ROOT)
    cases = load_cases(args.cases)
    blocked_ids, blocked_prompts = load_heldout_fingerprints(args.heldout_manifests)
    reject_leakage(cases, blocked_ids, blocked_prompts)
    rows = sorted(cases.values(), key=lambda row: (row["constraint_family"], row["decision_class"], row["id"]))
    sys.stdout.write(f"Loaded {len(rows)} verified RL cases; held-out overlap: none.\n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offline_path = out_dir / "shiftdispatch_grpo_offline.jsonl"

    if args.dry_run:
        sys.stdout.write(json.dumps({"verified_cases": len(rows)}) + "\n")
        return

    sem = asyncio.Semaphore(args.concurrency)
    pass_hist = Counter()
    kept = []
    stage_hist = Counter()
    timeout = httpx.Timeout(30.0, read=args.timeout, write=60.0, pool=args.timeout)
    completed = 0
    async with httpx.AsyncClient(timeout=timeout) as client:
        tasks = [
            rollout_case(
                client,
                sem,
                args.vllm_endpoint,
                args.model,
                system,
                row,
                args.n_rollouts,
                args.temperature,
                args.max_tokens,
            )
            for row in rows
        ]
        for coro in asyncio.as_completed(tasks):
            row, completions, rewards, stages = await coro
            completed += 1
            if completed % 100 == 0:
                sys.stdout.write(f"rollouts: {completed}/{len(rows)} cases scored\n")
            stage_hist.update(stages)
            strict_passes = sum(reward == STRICT_REWARD for reward in rewards)
            pass_hist[strict_passes] += 1
            if args.min_passes <= strict_passes <= args.max_passes:
                kept.append(build_offline_row(system, row, completions, rewards))

    if not kept:
        # An empty dataset is a silent training failure downstream; the histogram says which way.
        raise RuntimeError(
            f"no Goldilocks groups kept (min {args.min_passes}, max {args.max_passes}); "
            f"strict pass histogram {dict(sorted(pass_hist.items()))}"
        )
    with offline_path.open("w", encoding="utf-8") as dest:
        for entry in kept:
            dest.write(json.dumps(entry, allow_nan=False) + "\n")

    report = {
        "verified_cases": len(rows),
        "kept_goldilocks": len(kept),
        "strict_pass_histogram": dict(sorted(pass_hist.items())),
        "completion_stage_counts": dict(sorted(stage_hist.items())),
        "reward_scale": {
            "parse": PARSE_REWARD,
            "schema": SCHEMA_REWARD,
            "semantic": SEMANTIC_REWARD,
            "strict": STRICT_REWARD,
        },
    }
    (out_dir / "rlvr_filter_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", required=True, help="Verified fixtures.jsonl files (build_sft_fixtures.py)."
    )
    parser.add_argument(
        "--heldout-manifests",
        nargs="+",
        default=[
            ROOT / "data-generation/shiftdispatch/eval_manifest.json",
            ROOT / "data-generation/shiftdispatch/dev_manifest.json",
        ],
        help="Case manifests whose cases and prompts must not appear in the RL pool.",
    )
    parser.add_argument("--vllm-endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="HF repo or local path of the served SFT checkpoint.")
    parser.add_argument("--n-rollouts", type=int, default=8)
    parser.add_argument("--min-passes", type=int, default=1)
    parser.add_argument("--max-passes", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--out-dir", default="data/shiftdispatch_rlvr")
    parser.add_argument("--dry-run", action="store_true", help="verify cases and held-out separation, then exit")
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
