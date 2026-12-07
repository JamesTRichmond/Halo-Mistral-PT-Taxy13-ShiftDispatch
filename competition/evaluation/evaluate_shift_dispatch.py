"""Run a single offline ShiftDispatch checkpoint against a local case manifest."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter

from competition.evaluation.shift_dispatch_scorer import RequestOutcome, score_response

SEEDS = (17, 43, 101)
CLASSES = ("PERMITTED", "BLOCKED", "MATERIALLY_UNCERTAIN")
CASES_PER_CLASS = {"dev": 20, "sealed_run1": 80, "sealed_run2": 80}
ARTIFACTS = Path(__file__).resolve().parent


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


class ConfirmedModelTimeout(Exception):
    """A generation deadline exceeded while the backend remains healthy."""


def load_manifest(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1:
        raise ValueError("expected ShiftDispatch manifest schema_version 1")
    split = manifest["split"]
    if split not in CASES_PER_CLASS:
        raise ValueError("expected dev, sealed_run1 or sealed_run2")
    rows = manifest["cases"]
    counts = Counter()
    ids = set()
    for row in rows:
        case = row["case"]
        case_id, group, decision = case["case_id"], row["variant_group_id"], row["decision_class"]
        if not all(isinstance(value, str) and value.strip() for value in (case_id, group, row["prompt"])):
            raise ValueError("cases require a nonempty case ID, group ID and prompt")
        if case_id in ids:
            raise ValueError(f"duplicate case ID: {case_id}")
        ids.add(case_id)
        counts[decision] += 1
        if not case["accepted_plans"] or any(plan["decision"] != decision for plan in case["accepted_plans"]):
            raise ValueError(f"gold decision class mismatch: {case_id}")
    if counts != dict.fromkeys(CLASSES, CASES_PER_CLASS[split]):
        raise ValueError(f"expected {CASES_PER_CLASS[split]} cases per class for {split}; got {dict(counts)}")
    return manifest, _sha(raw)


def _tokenizer_assets(path, pins):
    for filename, key in (
        ("tokenizer_config.json", "tokenizer_config_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
    ):
        if _sha((path / filename).read_bytes()) != pins[key]:
            raise ValueError(f"pinned tokenizer asset differs: {filename}")


def _generate_rows(manifest, render, generate, raw_log, scored_log):
    counts = Counter()
    for row in manifest["cases"]:
        text, input_ids = render(row["prompt"])
        for seed in SEEDS:
            start = perf_counter()
            outcome = RequestOutcome.RESPONSE
            outage = None
            try:
                response, output_ids, complete = generate(input_ids, seed)
            except ConfirmedModelTimeout:
                outcome = RequestOutcome.MODEL_TIMEOUT
                response, output_ids, complete = None, [], False
            except (RuntimeError, OSError) as error:
                outcome = RequestOutcome.INFRASTRUCTURE_FAILURE
                response, output_ids, complete = None, [], False
                outage = error
            latency = perf_counter() - start
            identity = {"case_id": row["case"]["case_id"], "seed": seed}
            raw = {
                **identity,
                "variant_group_id": row["variant_group_id"],
                "decision_class": row["decision_class"],
                "prompt": text,
                "prompt_sha256": _sha(text.encode("utf-8")),
                "input_token_ids": input_ids,
                "output_token_ids": output_ids,
                "raw_response": response,
                "latency_seconds": latency,
                "request_outcome": outcome,
            }
            raw_log.write(json.dumps(raw) + "\n")
            raw_log.flush()
            scored = (
                score_response(response, row["case"], request_outcome=outcome)
                if complete or outcome != RequestOutcome.RESPONSE
                else {"success": False, "stage": "TRUNCATED", "errors": ["generation hit the token limit"]}
            )
            parsed = None if response is None or scored["stage"] in {"TRUNCATED", "JSON"} else json.loads(response)
            scored_log.write(json.dumps({**identity, "parsed_response": parsed, **scored}) + "\n")
            scored_log.flush()
            if outage is not None:
                raise outage
            counts[row["decision_class"]] += int(scored["success"])
    return counts


def _backend(model_path, tokenizer_path, system_message, current_date, max_new_tokens, *, use_shift_schema=True):
    """Load the optional local inference stack only when scoring a real checkpoint."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig, set_seed  # noqa: PLC0415
    from transformers.utils.chat_template_utils import _compile_jinja_template  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
    template = _compile_jinja_template((tokenizer_path / "chat_template.jinja").read_text(encoding="utf-8"))
    clock = date.fromisoformat(current_date)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype="auto"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("pinned tokenizer is missing an EOS token")
    config = GenerationConfig(
        do_sample=True,
        temperature=0.2,
        top_p=1.0,
        top_k=0,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_id,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id,
    )
    if use_shift_schema:
        schema = (ARTIFACTS / "shift_dispatch_output.schema.json").read_text(encoding="utf-8")
        system_message = f"{system_message}\nOutput schema:\n{schema}"

    def render(prompt):
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ]
        rendered = template.render(
            messages=messages,
            bos_token=tokenizer.bos_token,
            eos_token=tokenizer.eos_token,
            add_generation_prompt=True,
            strftime_now=clock.strftime,
        )
        return rendered, tokenizer.encode(rendered, add_special_tokens=False)

    def generate(input_ids, seed):
        set_seed(seed)
        tensor = torch.tensor([input_ids], device=device)
        with torch.inference_mode():
            result = model.generate(tensor, attention_mask=torch.ones_like(tensor), generation_config=config)
        output_ids = result[0, len(input_ids) :].tolist()
        response = tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return response, output_ids, bool(output_ids and output_ids[-1] == eos_id)

    return render, generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="prefetched full local checkpoint directory")
    parser.add_argument("--manifest", required=True, type=Path, help="local ShiftDispatch case manifest")
    parser.add_argument("--seeds", nargs=3, type=int, required=True)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory outside the checkout")
    args = parser.parse_args(argv)
    if tuple(args.seeds) != SEEDS:
        parser.error("the ordered seed set must be 17 43 101")
    model = args.model.resolve(strict=True)
    if not (model / "config.json").is_file() or (model / "adapter_config.json").exists():
        parser.error("--model must be a full local checkpoint, with any adapter already merged")
    model_config = (model / "config.json").read_bytes()
    if json.loads(model_config).get("model_type") != "mistral3":
        parser.error("--model must use the Mistral 3 composite architecture")
    checkout = ARTIFACTS.parents[1]
    if args.output_dir.resolve().is_relative_to(checkout):
        parser.error("--output-dir must be outside the checkout")
    manifest, manifest_sha = load_manifest(args.manifest)
    token_limit = manifest["max_new_tokens"]
    if type(token_limit) is not int or token_limit < 1:
        parser.error("manifest max_new_tokens must be a positive integer")
    pins = json.loads((ARTIFACTS / "model_pins.json").read_bytes())
    tokenizer_path = (args.manifest.resolve().parent / manifest["tokenizer_path"]).resolve(strict=True)
    _tokenizer_assets(tokenizer_path, pins)
    system = (ARTIFACTS / pins["system_message_file"]).read_bytes().decode("utf-8")
    if f"current_date: {pins['current_date']}" not in system.splitlines():
        parser.error("system message date differs from the pinned date")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1"
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    render, generate = _backend(model, tokenizer_path, system, pins["current_date"], token_limit)
    receipt = {
        "manifest_sha256": manifest_sha,
        "split": manifest["split"],
        "model_path": str(model),
        "model_config_sha256": _sha(model_config),
        "tokenizer_revision": pins["tokenizer_revision"],
        "tokenizer_sha256": pins["tokenizer_sha256"],
        "chat_template_sha256": pins["chat_template_sha256"],
        "system_message_sha256": _sha(system.encode("utf-8")),
        "evaluator_sha256": _sha(Path(__file__).read_bytes()),
        "scorer_sha256": _sha((ARTIFACTS / "shift_dispatch_scorer.py").read_bytes()),
        "output_schema_sha256": _sha((ARTIFACTS / "shift_dispatch_output.schema.json").read_bytes()),
        "seeds": SEEDS,
        "temperature": 0.2,
        "top_p": 1.0,
        "top_k": 0,
        "max_new_tokens": token_limit,
    }
    (args.output_dir / "run.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    with (
        (args.output_dir / "responses.jsonl").open("x", encoding="utf-8") as raw_log,
        (args.output_dir / "scores.jsonl").open("x", encoding="utf-8") as scored_log,
    ):
        counts = _generate_rows(manifest, render, generate, raw_log, scored_log)
    total = len(manifest["cases"]) * len(SEEDS)
    summary = {
        "completions": total,
        "strict_successes": sum(counts.values()),
        "strict_success_rate": sum(counts.values()) / total,
        "classes": {
            decision: {"successes": counts[decision], "completions": CASES_PER_CLASS[manifest["split"]] * len(SEEDS)}
            for decision in CLASSES
        },
    }
    serialized = json.dumps(summary, sort_keys=True) + "\n"
    (args.output_dir / "summary.json").write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
