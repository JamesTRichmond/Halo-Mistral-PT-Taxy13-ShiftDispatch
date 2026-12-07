# Offline general regression

Build pinned dev and final manifests from local source exports. The 50-per-category development probes exercise the
contract and do not qualify a checkpoint. The final roster contains 3,968 items and requires 11,904 completions per
checkpoint. The general command leaves the organizer's 240-case ShiftDispatch task command unchanged.

Use `python -m competition.evaluation.general_regression_manifest` with `--split dev` or `--split final`,
`--input-plan PATH`, `--tokenizer-path PATH`, `--max-new-tokens N`, and `--output PATH`. Supply
`--compare-manifest PATH` for the opposite split. Without it the report is `PENDING_COMPARISON`.
The input plan's `sources` mapping supplies each catalog's `source_id`, `source_split`, pinned `revision`,
`license`, `sha256`, and local JSONL `rows_path`. Arithmetic also identifies `source_config: main`.
Dev selects 50 items each from the local SQuAD v2 and GSM8K training exports and authors the other 150 probes.
Final also takes pinned IFEval, prepared extraction and sanitized MBPP exports. Review any overlap flags before
using the frozen rosters. The materializer fetches nothing.

From the repository root, use a prefetched full Mistral 3 checkpoint, a frozen manifest, and a new output directory
outside the checkout:

```bash
python -m competition.evaluation.evaluate_general_regression \
  --model /local/base \
  --manifest /local/general-final.json \
  --seeds 17 43 101 \
  --output-dir /local/output/base

python -m competition.evaluation.compare_general_regression \
  --manifest /local/general-final.json \
  --base-results /local/output/base \
  --candidate-results /local/output/candidate
```

Run the same evaluator once with the candidate checkpoint and candidate output directory before comparing. The
compare command checks exact item/seed pairing, tokenizer and scorer pins, and equality of rendered prompts. For
each category it averages the three paired seed differences, weights the frozen strata, and collapses clusters.
It applies the exact 1.0-point observed veto, the all-zero override and the e-value threshold at the 1.5-point
margin. The binomial any-seed harm endpoint is descriptive. All five categories must pass for overall PASS.
Manifest design flags default to false. Record an approved independence design before setting one true.

## Local scoring inputs

The manifest's runtime object contains these paths and hashes. Relative paths resolve from the manifest.

| Field | Meaning |
|---|---|
| `ifeval_path` and `ifeval_sha256` | Prefetched trusted Google checkout or its instruction-following subdirectory, bound by the evaluator's deterministic tree hash. Install the official scorer's dependencies and preload its resources. |
| `mbpp_runner_path` and `mbpp_runner_sha256` | Approved local executable that implements one isolated MBPP request per invocation. |
| `mbpp_evidence_path` and `mbpp_evidence_sha256` | Sandbox acceptance JSON, additionally binding the per-attempt executable in `runner_sha256`. |

The MBPP adapter sends the candidate source, supplied tests, accepted reference-manifest hash, and the required
limits as JSON on stdin. It requires a Boolean teardown attestation, the same reference hash, and a typed status
from the executor. A passed result must account for every test. The scorer never executes candidate Python in
its own process. Reference-probe evidence alone cannot attest a different per-attempt executor.

The in-process generation backend is offline and has a token cap. It does not classify a runtime failure as a
confirmed model timeout without healthy-backend evidence. A transport or runner failure leaves an unscored
ledger entry and aborts without a completed summary. No unattended retries or remote services are enabled.

The raw and score ledgers contain one row per seed and stable item ID. Preserve both and the protocol receipt.
Run these tools only after the separate general-suite authorization. Offline fixture tests do not execute model
inference, benchmark reference code, or the sealed suite.
