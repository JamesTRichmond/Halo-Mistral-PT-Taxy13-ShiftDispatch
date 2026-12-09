# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @JamesTRichmond
- Branch of the public fork that holds the final code: ft-mistral-shiftdispatch

## What changed and why

We added the ShiftDispatch post-training dataset builder (`data-generation/shiftdispatch/build_sft_fixtures.py`), reviewed EPA Section 608 and labeled fictional employer policy packets (`competition/sources/`), deterministic strict-success JSON schema and citation evaluator (`competition/evaluation/`), and Halo LoRA SFT recipe (`competition/infra/sft_shiftdispatch.yaml`). On `mistralai/Ministral-3-8B-Instruct-2512-BF16`, the recipe adapts all 238 language-model projections while leaving the Pixtral vision tower untouched and pins `current_date: 2026-12-04` in the explicit system message so prompt tokenization does not drift with the host calendar. Counterfactual decision triples teach unfenced schema-valid recommendations (`PERMITTED`, `BLOCKED`, `MATERIALLY_UNCERTAIN`) grounded strictly in case-supplied evidence, approval, and missing-fact catalogs.

## Result

- Metric: strict case success (percent)
- Conditions: temperature 0.2, top_p 1.0, top_k 0, max_new_tokens 2048, seeds 17/43/101, current_date 2026-12-04
- Headline numbers (`baseline`, `value`, `repeats`, `seed`, `points`): pending final evaluation execution and publication authorization.

## How to reproduce

```bash
# Training command (finetune.command); final run.command and finetune.eval_command populated upon public artifact release:
halo launch sft competition/infra/sft_shiftdispatch.yaml -n 1 --report_to=none
```

- GPUs: 1 (`hardware` and `minutes` recorded upon final evaluation run).

## What it builds on

Nothing (`builds_on: []`).

## Limits

Recommendation-only dispatch outputs (`execution_status: NOT_EXECUTED`) with no live schedule mutation; U.S. federal EPA Section 608 stationary-refrigeration scope paired with explicitly fictional employer policy packets (no state or local regulatory packets); text-only LoRA adaptation over the 238 language projections of `Mistral3ForConditionalGeneration` with the Pixtral vision tower untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesTRichmond, 2026-12-04; Participating solo; The competition deadline was extended to December 13, 2026 at 11:59 p.m. CET (5:59 p.m. Eastern ET).
