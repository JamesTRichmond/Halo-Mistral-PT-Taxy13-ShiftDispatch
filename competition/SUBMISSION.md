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

Round 2 (final): the verified 420-row corpus is expanded to 2,100 rows with renamed family variants (`data-generation/shiftdispatch/expand_sft_corpus.py`, every row re-verified through the frozen scorer, zero leakage flags) and the same LoRA recipe is retrained end-to-end on Modal (`competition/infra/modal_sft_round2.py`: expand, train, merge, dev gate). Round 1 added the ShiftDispatch post-training dataset builder (`data-generation/shiftdispatch/build_sft_fixtures.py`), reviewed EPA Section 608 and labeled fictional employer policy packets (`competition/sources/`), deterministic strict-success JSON schema and citation evaluator (`competition/evaluation/`), and Halo LoRA SFT recipe (`competition/infra/sft_shiftdispatch.yaml`). On `mistralai/Ministral-3-8B-Instruct-2512-BF16`, the recipe adapts all 238 language-model projections while leaving the Pixtral vision tower untouched and pins `current_date: 2026-12-04` in the explicit system message so prompt tokenization does not drift with the host calendar. Counterfactual decision triples teach unfenced schema-valid recommendations (`PERMITTED`, `BLOCKED`, `MATERIALLY_UNCERTAIN`) grounded strictly in case-supplied evidence, approval, and missing-fact catalogs.

## Result

- Metric: strict case success (percent)
- Conditions: temperature 0.2, top_p 1.0, top_k 0, max_new_tokens 2048, seeds 17/43/101, current_date 2026-12-04
- Headline numbers (`baseline`, `value`, `repeats`, `seed`, `points`): baseline 0.0% (0/720), value 64.31% (463/720, run 20261213T011600Z-heldout240-round2, +14 completions over round 1's 449/720), repeats 3 (seeds 17/43/101), seed 17, points +64.31pp vs base / +1.95pp vs round 1. Per class: MATERIALLY_UNCERTAIN 240/240, BLOCKED 122/240, PERMITTED 101/240. Dev gate held at 165/180 (91.67%).

## How to reproduce

```bash
# Training (finetune.command): expand corpus, train, merge, dev-gate on one H200 via Modal
modal run competition/infra/modal_sft_round2.py
```

- GPUs: 1 (H200); the eval command takes ~45 minutes.

## What it builds on

Nothing (`builds_on: []`).

## Limits

Recommendation-only dispatch outputs (`execution_status: NOT_EXECUTED`) with no live schedule mutation; U.S. federal EPA Section 608 stationary-refrigeration scope paired with explicitly fictional employer policy packets (no state or local regulatory packets); text-only LoRA adaptation over the 238 language projections of `Mistral3ForConditionalGeneration` with the Pixtral vision tower untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JamesTRichmond, 2026-12-04; Participating solo; The competition deadline was extended to December 13, 2026 at 11:59 p.m. CET (5:59 p.m. Eastern ET).
