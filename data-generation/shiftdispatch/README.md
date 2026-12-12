# ShiftDispatch development scenario skeletons

These records are hand-authored planning skeletons for Gate 1b. They are not training examples, scored cases, or sealed final cases. `split` must remain `dev` and `sealed_final` must remain false.

A skeleton may become a development fixture only after every `source_packet_id` resolves to an accepted packet, the executable scorer and leakage checks pass, and a human reviews the completed case. Related `variant_group_id` values stay in one split. Employer records are fictional and must be labeled `EMPLOYER_POLICY`; federal packets cannot supply employer approval rules.

Production generation remains blocked.

## Leakage preflight

Run `python data-generation/shiftdispatch/check_leakage.py PATH [PATH ...]` on offline
JSONL exports. Each record carries a globally unique `id`, a `split`, a
`variant_group_id` and `prompt`. Include `answer` and `reference_code` when the dataset has them.
The checker compares material across splits, including across fields, and emits only IDs and match counts.
Any flag requires review. Records with fewer than five tokens only have exact-hash coverage. A clear scan
does not rule out paraphrase, shared templates or common generator ancestry. Keep sealed inputs in the restricted
review environment. The six planning skeletons are not the comparison export.

## Sealed roster design

Keep paired counterfactuals in training and development, with each family confined to one split. Design Run 1 and
the Option 1 reserve as disjoint sets of 240 independently authored singleton families, with 80 cases per
decision class in each run. Audit common incident ancestry, shared variants and group IDs across all splits
before freezing either roster. Related cases cannot become independent by assigning different IDs.

If the independence design holds, each family has weight 1/240. The sum of squared weights is 1/240, so projected
effective sample size is exactly 240 in each run. The one-sided 95% Hoeffding deduction is 15.80 percentage
points. With three seeds, the smallest attainable observed gain meeting the 7.5-point lower-bound target is
168/720, or 23.33 points, before the per-class guardrail. Seeds do not increase the independent-family count.
Recalculate from the frozen family weights before any sealed inference. No sealed cases are included in this PR.

## RLVR rollout generation

`generate_and_filter_shiftdispatch.py` turns verified `fixtures.jsonl` cases into pre-scored offline GRPO rows.
It refuses any case whose ID or normalized prompt appears in the dev or sealed manifests, re-verifies every gold
answer through the frozen scorer, and rolls out N completions per case against a vLLM chat endpoint with the
frozen dated system message and temperature alone (no `top_p`/`top_k`/`min_p`/`repetition_penalty` cut). Each
completion is scored by `score_response` into a stage-shaped reward (parse `0.0`, schema `0.2`, semantic `0.7`,
strict `1.0`); only Goldilocks groups (1-6 strict passes out of 8 by default) reach
`shiftdispatch_grpo_offline.jsonl`, whose rows feed `competition/infra/offline-grpo-ministral3-8b-shiftdispatch.yaml`.
Iterate by regenerating rollouts from each round's merged checkpoint. Online GRPO is not used: Halo 1.3.0's RLVR
terms grade a `\boxed{}` answer, which this task's unfenced JSON output cannot match.

## Development evaluator manifest

`dev_manifest.json` supplies 60 development-only cases, balanced at 20 per decision class. The 20 families
each have three variants. The Morgan family contains the pending-activation and verified-activation pair and an
uncertain variant. The roster covers all seven constraint families and references only the five accepted packets.
The authoring records and reference actions are fictional QA fixtures.

The evaluator resolves `tokenizer_path` relative to the manifest. Stage the pinned tokenizer snapshot at
`local-artifacts/ministral-tokenizer` in the evaluation checkout. The manifest caps each completion at 2,048
new tokens. Three seeds yield 180 completions for a dev run. Keep this manifest separate from training and sealed
evaluation. The per-case comparison fields are the prompt and accepted plans.

Run `python -m pytest data-generation/shiftdispatch` from the repository root to verify the roster, source hashes,
reference scorer outcomes and checker. The manifest-only scan verifies ingestion and family labels. Cross-corpus
clearance requires the actual training, sealed and general exports.

The leakage checker groups exact hashes by split and indexes globally ordered five-gram prefixes for near
matches. Its length and prefix filters preserve the inclusive 0.80 Jaccard threshold. Dense duplicate corpora can
still produce many reported pairs. This is expected output volume.
