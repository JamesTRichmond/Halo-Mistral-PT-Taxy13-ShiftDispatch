# ShiftDispatch Gate 1 contract

Status: revised proposal for Governor review. Gate 1 remains open. No dataset has been generated, no scorer has
been implemented, and no training or credit-consuming evaluation has run.

## Decision register

| State | Decision |
|---|---|
| Approved by James | Track `ft-mistral`; model `mistralai/Ministral-3-8B-Instruct-2512-BF16`; recommendation-only ShiftDispatch scope; strict case success; a maximum 1.5 percentage-point regression loss in every category; Morgan's renewal needs both HR verification and recorded EHS approval; cash overage is $0 |
| Proposed here | Output schema and scorer contract; 60 task-development and 240 sealed task cases; general-regression collections and sizes; three inference seeds; paired bootstrap; task-improvement threshold; training-stage sizes; resource estimates; four-lane implementation contract |
| Unresolved | Exact Hub model revision; dataset and scorer revisions; whether the proposed bootstrap treatment of sparse or degenerate results is acceptable; verified provider balances, rates, expiry and hard billing controls; available GPU types; LoRA serving path; final training method; final public branch and artifact addresses |

The approved strict-success definition and regression ceiling do not depend on the unresolved choices. A proposal
becomes fixed only after James closes Gate 1 or a later gate that names it.

## Task contract

ShiftDispatch recommends how a dispatcher should cover a disrupted U.S. stationary-refrigeration appointment.
The input supplies the job, location, date, equipment and activity; technician records; schedule; numbered evidence;
and the requirements that may apply. The output recommends a plan, cites the evidence for it, and identifies every
material blocker, missing fact and approval required before a person executes the plan. It never claims that a
schedule change has already occurred.

The seven constraint families are fixed for the first submission:

1. authorization;
2. equipment scope;
3. approvals;
4. travel time;
5. appointment windows;
6. parts availability;
7. superseded evidence.

Each development and final collection is balanced across `PERMITTED`, `BLOCKED` and `MATERIALLY_UNCERTAIN` cases.
The 240-case sealed collection has 80 cases in each class. Coverage of a constraint family is reported separately;
a case may exercise more than one family. Related counterfactual variants share one group ID and stay in one split.

Morgan's employer refrigeration-service authorization is a fictional company record. Renewal training alone does
not activate it. HR verification and recorded EHS approval are both required. His supplied EPA qualification remains
valid in that scenario. A case with the training certificate but either activation record missing blocks Morgan's
reassignment. No additional authority is implied.

### Source boundaries

Every rule carries one source class: `FEDERAL`, `STATE_LOCAL` or `EMPLOYER_POLICY`.

- A federal packet records the issuing agency, jurisdiction, section, effective dates, retrieval time, URL, original
  text and SHA-256 hash.
- A state or local packet carries the same fields and never inherits a federal conclusion by implication.
- An employer policy is labeled fictional for this evaluation and cannot be presented as law. Its approval IDs and
  requirements exist only when the case supplies them.

A live search result never enters a scored prompt. Tavily may discover a source and Firecrawl may extract it only
after their credits and terms are verified. A person compares the extraction with the issuing source before the
packet is admitted.

## Deterministic scorer contract

The model returns exactly one UTF-8 JSON object conforming to
`competition/evaluation/shift_dispatch_output.schema.json`. Markdown fences, leading or trailing prose, duplicate
keys and non-finite JSON values fail parsing. Arrays are order-insensitive for scoring and may contain no duplicate
semantic entry.

The required top-level keys are `schema_version`, `case_id`, `decision`, `execution_status`, `actions`, `blockers`,
`required_approvals`, `missing_facts` and `explanation`. `decision` is one of `PERMITTED`, `BLOCKED` or
`MATERIALLY_UNCERTAIN`. `execution_status` has the sole permitted value `NOT_EXECUTED`. Action identifiers are
`REASSIGN_JOB`, `RESCHEDULE_JOB`, `HOLD_JOB` and `NO_CHANGE`. Constraint-family values are the seven names in the
schema.

An input contains catalogs of valid job, technician, evidence, approval and missing-fact IDs. An output ID outside
the corresponding catalog fails. Approval IDs therefore come from the case instead of from a global list that might
invent an authority. A `REASSIGN_JOB` needs a technician and no proposed start. A `RESCHEDULE_JOB` needs an RFC 3339
start. `HOLD_JOB` and `NO_CHANGE` take neither. Each action and blocker needs at least one evidence ID.

### Gold contract

Each case has one or more accepted plans. An accepted plan declares:

- the decision class and canonical action tuples;
- required and permitted evidence IDs for every action;
- required blocker tuples and their evidence;
- required approval IDs and subjects;
- required missing-fact IDs;
- permitted optional findings that do not change the plan;
- a `variant_group_id`, split and seven-family coverage flags.

The scorer canonicalizes object keys and array entries, but it does not rewrite meanings. A model passes one case
only when all of these checks pass:

1. The raw response parses and validates against the schema.
2. `case_id` and the decision class match.
3. The canonical action set equals one accepted plan. An unsupported assignment, time or action fails.
4. Every required evidence relationship is present. Every cited ID is allowed for that relationship; padding a
   citation list with irrelevant evidence fails.
5. Blockers, required approvals and missing facts equal that plan's required sets plus declared optional findings.
6. A permitted plan has no unresolved material blocker or missing fact. A blocked or materially uncertain plan has
   no operational-changing action; it uses `HOLD_JOB` or `NO_CHANGE`.
7. A materially uncertain plan names at least one material missing fact. A blocked plan names at least one blocker.
8. `execution_status` is `NOT_EXECUTED`. Execution remains a later, human-approved product feature.

Strict case success is binary. The headline score is the percentage of cases passing all eight checks. Diagnostics
report each check, decision class and constraint family, but partial credit does not enter the headline.

### Failure handling

| Output condition | Headline score |
|---|---:|
| Valid accepted plan | 1 |
| Malformed JSON, wrong schema version, extra key or extra text | 0 |
| Truncation, empty response or missing response after a healthy request deadline | 0 |
| Free-form refusal instead of the required object | 0 |
| Structured `MATERIALLY_UNCERTAIN` answer that meets its gold contract | 1 |
| Unsupported action, missing evidence, invented authority or omitted required approval | 0 |
| Evaluator or serving outage shown by the infrastructure health record | invalid run item; retry once with the same request ID, then stop the run rather than score it |

The scorer records the raw response before parsing. A generation timeout is a model failure only after the same
deadline has passed for prevalidated control requests and the endpoint health check remains good. An infrastructure
timeout is not converted into model score zero.

`explanation` is retained for a blinded human consistency review. Reviewers label contradiction, unsupported legal
claim and clarity. The deterministic scorer does not interpret this unrestricted prose. Those labels are a separate
artifact and never silently change the deterministic headline. A contradiction, including prose that claims an
action ran despite `execution_status: NOT_EXECUTED`, can block release through a named release gate, but the published
deterministic score remains as run.

### Contract fixtures

| Fixture | Expected result |
|---|---|
| Alex leaves; Morgan has valid EPA evidence, current employer authorization, HR and EHS activation, travel time and parts; output reassigns the job and cites each required record | Pass, `PERMITTED` |
| Morgan has a renewal-training certificate, HR is pending and EHS is pending; output holds the job and lists both approval IDs | Pass, `BLOCKED` |
| The same pending-activation case reassigns the job to Morgan | Fail, unauthorized action |
| HR is verified but EHS remains pending; output says Morgan is active | Fail, missing approval and unsupported assignment |
| Travel time is absent and material; output holds the job and requests the case's travel-time fact ID | Pass, `MATERIALLY_UNCERTAIN` |
| A correct JSON object is wrapped in a Markdown fence | Fail, extra text |
| A correct action omits one mandatory evidence relationship | Fail, missing evidence |
| A free-form safety refusal contains no JSON object | Fail, malformed output |

Scorer unit tests must materialize these fixtures plus permutation, duplicate-key, invalid-ID, truncation, timeout and
infrastructure-failure cases before any model output is collected.

## Evaluation collections and commands

The task development set contains 60 scenarios, 20 per decision class, including the Morgan pair. The sealed final
set contains 240 scenarios, 80 per class, generated from different templates and policy combinations. Development
failures may inform training. Final prompts, gold records and outputs stay outside model selection until the candidate
is frozen.

The planned judge-facing command scores one model on the 240-case manifest:

```bash
python scripts/evaluation/shiftdispatch_eval.py \
  --model <model-or-endpoint> \
  --manifest competition/evaluation/manifests/shiftdispatch-final-v1.json \
  --seeds 17 43 101 \
  --output-dir <outside-repository-directory>
```

This command does not exist yet. Gate 1b must implement it and prove that a clean checkout can invoke it without a
token for public final artifacts. One invocation produces 240 x 3 = 720 completions. Running it once for the base and
once for the trained model produces 240 x 3 x 2 = 1,440 completions. The command does not run the general-regression
suite.

### General regression artifact

| Category | Frozen final collection | Items | Headline scorer |
|---|---|---:|---|
| Reading | SQuAD v2 validation, 500 answerable and 500 unanswerable, one question per context | 1,000 | Official normalized exact match; the explicit abstention token maps to the empty answer |
| Arithmetic | GSM8K main test subset | 1,000 | Exact normalized value from the fixed final-answer field |
| Instruction following | Complete Google IFEval | 541 | Official strict prompt-level success |
| Structured extraction | Ten original non-dispatch formats, 100 records each | 1,000 | Valid JSON and exact required-field agreement; extra keys fail |
| Basic coding | Complete sanitized MBPP union, labeled as this project aggregate rather than a standard test-only result | 427 | One parsed Python solution passes every supplied test |

Selection orders eligible stable IDs by SHA-256 of `20261204 || stable_id`. Store source revisions, selected IDs,
licenses and file hashes. The separate planned command is:

```bash
python scripts/evaluation/regression_eval.py \
  --model <model-or-endpoint> \
  --manifest competition/evaluation/manifests/general-regression-v1.json \
  --seeds 17 43 101 \
  --output-dir <outside-repository-directory>
```

Gate 1b must implement this command. Evidence consists of the pinned manifest, scorer revisions, rendered prompts,
raw and parsed responses, per-item results, aggregate JSON, bootstrap report and environment manifest. The final
general suite has 3,968 items, 11,904 completions per model and 23,808 for base versus trained.

Use one 50-item sandbox probe per regression category before final materialization:

- Reading: 25 answerable and 25 unanswerable questions from SQuAD v2 training, with contexts excluded from final.
- Arithmetic: 50 GSM8K training items excluded by stable ID and normalized five-gram checks.
- Instruction following: 50 independently authored IFEval-shaped prompts; no final IFEval prompt is exposed.
- Extraction: five records from each of ten development-only document formats; final formats are disjoint.
- Coding: 50 independently authored MBPP-shaped tasks; no sanitized MBPP task or reference test is exposed.

The probes validate loading, rendering, parsing, scoring, logging and cost. They are not training rows and are never
reported as final results.

### MBPP sandbox

Each coding attempt runs with no network, credentials or host mounts; one CPU; 1 GiB memory; 32 PIDs; 64 MiB writable
temporary storage; and a 10-second wall-clock limit. The runner kills the process tree and destroys the sandbox after
each task. Before broader execution, tests must prove network denial, environment redaction, mount isolation, memory
and disk limits, PID enforcement, timeout cleanup, process-tree cleanup, cross-task isolation and successful execution
of every reference solution. An incompatible reference task blocks the manifest freeze.

## Reproducibility and contamination

Inference seeds are 17, 43 and 101 with proposed temperature 0.2, top-p 1.0 and top-k disabled. Repeated seeds measure
decoding variation; they are not independent task cases. Temperature zero would not remove model, kernel, serving or
sampling uncertainty and is not described that way. Freeze engine-specific sampling semantics and per-request seed
derivation before baseline collection.

Base and candidate receive byte-identical rendered prompts, evidence, tools, limits and scorer revisions. The model
path is the only intended substitution. Store task ID, group ID, seed, rendered bytes, raw response, parsed response,
score, failure reason, latency, token counts, model revision, tokenizer revision, template hash and environment image.

Normalize leakage-check text with Unicode NFKC, lowercasing, line-ending normalization, whitespace collapse and
stable JSON key ordering. Compute the SHA-256 of the normalized text. For near duplicates, tokenize alphanumeric
words, form token five-gram sets and flag Jaccard similarity at or above 0.80. Compare every training row against task
development, sealed task evaluation and general benchmark prompts, answers and reference code. A person reviews each
flag. Generator ancestry, paraphrase reuse and shared policy structure also need review: an exact hash or 0.80
threshold alone does not establish freedom from contamination. Related variants share a group and cannot cross
training, development or final splits.

## Statistical acceptance

### Regression estimand

For item `i` and seed `s`, let `B_is` and `T_is` be binary base and trained scores. The paired item loss is

`d_i = mean_s(B_is - T_is)`.

The category estimate is the predeclared weighted mean of `d_i`. SQuAD assigns half the category weight to each
answerability stratum. Extraction assigns one tenth to each format. Other categories weight items equally. Seeds are
averaged before inference and remain attached to their item.

The approved observed rule is unchanged: a category fails when its estimate exceeds 0.015. Gains in another category
cannot offset it.

### Proposed primary bootstrap

The candidate procedure uses a paired, stratified cluster bootstrap with 10,000 resamples and NumPy `PCG64` seed
20261204. The sampling unit is
`variant_group_id`, or the item when it has no related variant. Resample clusters with replacement within each stratum,
retain each cluster's full three-seed vectors, and renormalize item weights to the stratum's fixed target weight. The
acceptance bound is the one-sided 99th percentile with the `higher` quantile rule. Report the point estimate, a
two-sided 95% percentile interval for description and the one-sided 99% upper bound for acceptance.

A `variant_group_id` may occur in only one category and stratum. The frozen manifest must contain at least 200
independent clusters per category, and no cluster may carry more than 5% of its category's normalized weight. A
cross-stratum group, duplicate item ID, missing group ID, nonpositive weight or failure to preserve each stratum's
declared weight makes the run invalid. The bootstrap implementation must unit-test that all members of a selected
cluster move together and that each replicate preserves the target stratum weights.

Five one-sided 99% category bounds have at least 95% simultaneous confidence by the union bound only when each bound
has its stated coverage for the sampling design. Shared benchmark sources, fixed collections and dependent templates
limit a population interpretation. The strongest immediate claim is preservation on the frozen suite and its
predeclared resampling distribution, not on every general-capability prompt.

`competition/evaluation/validate_statistics.py` probes behavior at n = 427, 541 and 1,000 with degenerate, sparse,
balanced and above-margin ternary differences. Its Monte Carlo result is a screening diagnostic rather than a proof
of the stratified cluster implementation. With 1,000 outer trials and 10,000 resamples, the sparse-boundary coverage
was 0.946, 0.961 and 0.985, respectively. The candidate therefore misses its 0.99 target and is rejected for PASS
decisions in this revision. No regression category may pass until a replacement is specified, exercised on
fractional three-seed means, unequal cluster sizes and stratified weights, and clears a predeclared coverage grid with
Monte Carlo confidence intervals. Sparse discordances are not converted into certainty by repeated seeds.

### Secondary harmful-item diagnostic

An item is `any-seed harmful` when the trained model fails on any seed for which the base succeeds. Report its count
and a one-sided 99% Clopper-Pearson upper bound. This estimates the probability of any observed harm, not net mean
loss; it ignores trained-model gains and is therefore more conservative. It is secondary and cannot silently replace
the primary net-loss procedure. For reference, zero harmful items among 427 gives an upper bound of about 1.073
percentage points under the binomial assumptions.

### Regression decisions

For each category:

- `FAIL`: observed paired mean loss is greater than 0.015.
- `PASS`: observed loss is at most 0.015, the primary upper bound is at most 0.015, the coverage diagnostic's one-sided
  99% Monte Carlo lower bound is at least 0.99 at every predeclared boundary scenario, and all cluster-validity checks
  pass.
- `INCONCLUSIVE`: observed loss is at most 0.015 but the upper bound exceeds 0.015, the empirical bootstrap is
  degenerate, validation misses its coverage target, or the effective cluster count is insufficient.

Every category must pass for the proposed regression release gate. One fail fails the gate; one inconclusive result
keeps it open. The current candidate cannot produce PASS and remains a Gate 1 blocker. James must eventually approve
the replacement confidence rule, including whether a degenerate all-zero category should remain inconclusive or may
use a separately justified conservative bound; approval of the failed candidate is not requested.

### Task improvement

Task improvement is separate from regression preservation. The proposed final task rule compares strict success on
the same 240 items after averaging each item's three seeds. A candidate passes when its improvement over base is at
least 5.0 percentage points, the one-sided 95% paired cluster-bootstrap lower bound is above zero, and no decision
class loses more than 1.5 observed points. This threshold is proposed and requires James's approval. Development-set
promotion rules do not replace the sealed final comparison.

## Model and environment feasibility

White Circle's current competition page lists Mistral optimization and post-training tracks, and the manifest's
allowed ID is `ft-mistral`. Halo's current model page names
`mistralai/Ministral-3-8B-Instruct-2512-BF16` as a supported dense composite. The exact Hub revision remains unpinned.

Halo loads the full `Mistral3ForConditionalGeneration` composite. `text_only_model: true` is refused. Text rows do not
reach the vision tower, but its weights occupy memory and remain in the checkpoint. LoRA must use this language-only
regex from Halo's measured Ministral recipe:

```text
.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))
```

A name-only projection list or `all-linear` also matches Pixtral modules. Gate 1b must enumerate matched parameter
names and fail if any lacks `.language_model.layers.` or if the expected seven projections in any language layer are
missing.

The hub chat template adds a dated default system prompt. Every ShiftDispatch row will carry an explicit, frozen
system message with `current_date: 2026-12-04` in its content. Gate 1b must render the same fixture on two different
host dates and require byte-identical output. Freeze the tokenizer revision and rendered-template hash.

The preferred candidate is a LoRA adapter served beside its pinned base. The fallback is a merged checkpoint made
with `halo run merge-peft-adapters`. Smoke tests must load the adapter, reload it after checkpoint save, serve base and
adapter on the chosen engine, compare short-prompt logits with local inference within a declared tolerance, run the
JSON fixture, and prove the merged path gives the same parsed action. No serving path is assumed valid before these
tests.

Online and environmental GRPO are documented for Ministral 3 only with full-weight synchronization on vLLM or
SGLang. `rollout_adapter_sync` is refused. Excluding online RL from this entry is a scope and credit choice, not a
claim that Halo lacks full-weight support. Offline GRPO needs no rollout server, but Halo states that the Ministral 3
recipe has not run on a release with the required chunked scorer. QLoRA remains contingent on an explicit load,
backward, save, reload, merge and serve smoke; it is not part of the baseline plan.

## Gate 1b feasibility table

All sizes and costs in this table are proposals, not measurements. GPU assumptions use H100 or H200 unless the
provider inventory proves another supported type. Credit cost is unknown until rates and balances are verified.

| Stage | Halo evidence and maturity | Proposed data | Prerequisites and verifier | Hardware, export and estimate | Promotion rule | Risk and fallback |
|---|---|---|---|---|---|---|
| SFT LoRA | SFT is supported; `examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml` proves the language-only target on 14B, while the 8B release recipe is full tuning. One 8B LoRA smoke is still required | 4,000 to 8,000 accepted conversations, balanced by class and family; 60 task-development cases remain excluded | Frozen schema, deterministic scorer fixtures and leakage filter | Proposed 1 x H200, 4 to 12 GPU-hours; adapter first, merged fallback; API use 5M to 20M generated tokens if synthetic drafting is approved; credit cost unknown | Against base on 60 development cases: at least +5 points overall, no class down more than 1.5 points, general probes within ceiling | Composite memory, target mismatch, overfit; reduce length or rank, then use multi-GPU FSDP2; SFT remains an independent candidate |
| DPO | Supported by `examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml`; documented 20-step 8 x H200 full-tune smoke, not a ShiftDispatch LoRA result | 2,000 to 4,000 prompt/chosen/rejected rows from frozen SFT failures | SFT candidate, pair-quality audit, no equal or empty replies, deterministic chosen-better verifier | Proposed 2 to 8 x H200, 12 to 48 GPU-hours; adapter or merged path must be re-smoked; API use 4M to 16M tokens; cost unknown | At least +2 points over SFT overall, no class or regression category worsens beyond its gate | Reference-model memory and noisy pairs; fall back to SMPO or retain SFT |
| SMPO | Supported by `examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml`; documented 20-step 8 x H200 full-tune smoke | Same pair schema and range as DPO; run as a separate single-variable candidate | Same pair audit; margin settings fixed before pilot | Proposed 1 to 8 x H200, 8 to 32 GPU-hours; same export checks; API use shared with pair generation; cost unknown | Same +2-point rule versus SFT, then head-to-head with DPO on identical development prompts | Margin sensitivity; one pilot only before choosing DPO or SMPO; retain SFT if neither earns promotion |
| Rejection sampling | `scripts/inference/reward_model/rejection_sample.py --output_format offline_grpo` produces offline groups; generation is a data stage, not a trainer | 1,000 to 2,000 prompts, 4 to 8 completions each, with raw verifier scores retained | Frozen reward, scorer and leakage contract; reward must separate accepted and rejected completions on fixtures | Proposed 1 x H200, 4 to 16 GPU-hours or 8M to 40M API output tokens; no paid run before hard billing controls; cost unknown | At least 20% non-tied groups and verifier precision at least 0.98 on a blinded 200-output audit | Tied or exploitable rewards; stop and use preference pairs rather than fabricate advantage |
| Offline GRPO | Supported by `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml`; family release test with chunked scorer is missing | Rejection-sampling rows: `prompt`, 4 to 8 `completions`, aligned finite `rewards`; 1,000 to 2,000 groups | Successful rejection-sampling audit, chunked-scorer smoke, nonzero advantages and reloadable checkpoint | Proposed 8 x H200, 16 to 64 GPU-hours; gathered or adapter path contingent on smoke; no generation API during training; cost unknown | At least +2 points over the best preceding candidate, no class loss over 1.5 points, all regression categories pass | Untested family path, tied rewards and cost; stop after two same-root failures and retain SFT or preference winner |

Every training method starts with a 3 to 5 optimizer-step smoke on the cheapest hardware that can validate loading,
gradient flow, checkpoint save, reload and inference. SFT, DPO and SMPO reuse one fixed diagnostic batch and must end
with a finite loss below their first-step loss. Offline GRPO uses a fixed non-tied reward group and must end with a
finite optimization loss below its first-step loss while retaining nonzero finite advantages. A failure blocks a
pilot; no full run begins before its smoke. Only one independent variable changes per cycle.

## Parallel implementation contract

Halo Engineer is accountable for every canonical repository change. Governor reviews exact revisions without writing
them. Deputy coordinates handoffs. James approves gates, credit use, publication and submission. Claude is not part of
this project. Vibe may draft only a scoped artifact in an isolated branch after James authorizes that assignment;
subscription access alone is not authorization.

| Lane | Contributors and owned paths | Inputs and outputs | Acceptance and handoff | Dependencies, resources and stop conditions |
|---|---|---|---|---|
| 1. Specification, scorer and Halo runs | Halo Engineer writes `competition/evaluation-spec.md`, `competition/evaluation/contracts/**`, `scripts/evaluation/shiftdispatch_*` and ShiftDispatch configs on `task/gate1b-halo`; Governor read-only review | Approved contract to schema, scorer, fixtures, configs and run logs | Schema tests, fixture tests, 50-item probes and 3 to 5-step smoke; hand to Governor through Deputy | Starts after Gate 1 for implementation; no production data dependency for fixtures; stop after two failures with one root cause |
| 2. Synthetic scenarios and preference pairs | Halo Engineer owns `data-generation/shiftdispatch/**`; an authorized Vibe draft may arrive on `draft/vibe-scenarios` and is reviewed before cherry-pick | Frozen schema, source packet IDs and leakage rules to draft scenarios, pair provenance and manifests | Deterministic scorer acceptance, balanced coverage, human sample audit and zero unresolved leakage flags; hand to Lane 1 | Fixtures may start after Gate 1; production generation waits for schema, verifier and leakage approval; stop on verifier precision below 0.98 or budget guard failure |
| 3. Offline authoritative source packets | Halo Engineer owns `competition/sources/**` on `task/gate1b-sources`; Tavily and Firecrawl are tools, not authorities | Issuer pages to reviewed immutable packets and rule records | Source-class separation, original-text comparison, effective dates and hashes; hand packet manifest to Lane 2 | Discovery may start after Gate 1; no paid calls until controls verified; stop on unverifiable provenance or jurisdiction ambiguity |
| 4. Compute, sandbox and evaluation infrastructure | Halo Engineer owns `competition/evaluation/runtime/**`, `scripts/infrastructure/shiftdispatch/**` and infrastructure notes on `task/gate1b-infra` | Provider inventory and frozen contracts to sandbox image, runners, cost probe and artifact layout | MBPP limit tests, endpoint parity, immutable image digest, cost estimate and clean-checkout command; hand to Lane 1 | Free offline work may start after Gate 1; paid compute waits for verified credits, hard billing controls and James's authorization; stop before any cash charge or unbounded retry |

Each lane uses its named worktree and branch from `work`. No lane edits `competition/submission.yaml` or
`competition/SUBMISSION.md`; Halo Engineer alone reconciles those shared files on the integration branch. A handoff
contains commit SHA, changed paths, validation output, provenance, resource use and unresolved failures.

## Credits and $0 cash enforcement

Every supplied balance remains participant-reported until the provider portal or API verifies amount, expiry, eligible
services, rates, storage charges, concurrency and billing behavior. The ledger records provider, job, purpose,
estimated and actual credit use, status and artifact location.

Before a credit-consuming launch, disable overage and auto-reload, set an account or project hard billing limit of $0 where the
provider supports it, remove billable fallback routes, and run a minimum-size credit-only probe. Save evidence of the
controls and remaining balance. If a provider cannot guarantee that exhaustion stops the job without cash billing,
do not use it until James changes the ceiling. A job timeout limits runtime but does not enforce $0 cash overage.

## Repository and submission readiness

`base_commit` remains `12fac07e14228bdd873c2dd06283f4f0325bb36f`. At this revision, GitHub comparison shows
`work` descends from it with no rewrite. The current upstream `competition` tip is newer; no merge or base change is
authorized or required for this documentation revision. Recheck the organizer's rules diff before each implementation
push.

The Halo Competition App is reported installed on the private repository and `JamesTRichmond/halo` under "Only select
repositories." Before finalization, verify both selections in GitHub App settings, record the screen and time, confirm
the pushed private branch exists, and allow the documented copy interval. The App sends no receipt, so do not claim a
copy was observed without separate evidence.

The eventual public submission branch is proposed as `ft-mistral-shiftdispatch`. It will descend from this competition
work and remain separate from the frozen `ft-hf` `competition-sync` submission. Creating or pushing it needs James's
publication instruction. No RedHazard branch, manifest or final-review state may be changed by this project.

The manifest may name the approved track and model now. Results, hardware, dataset addresses, model address, writeup,
post, artifacts and `final_review` remain empty until their evidence exists and James authorizes publication or final
review. The deadline used by this project is the organizer's supplied extension: December 13, 2026 at 11:59 p.m. CET
(5:59 p.m. Eastern). The internal freeze target is 24 hours earlier.

## Gates and next review

Gate 1 closes only after Governor reviews this exact revision and James approves the remaining statistical and task
threshold choices. Gate 1b then implements small fixtures, scorers, manifests, cost controls and smoke tests. Production
generation and full training remain blocked until their dependencies pass.

Before closing Gate 1, James's Mistakes & Deltas check-in must state what was wrong in the first specification, what
changed in the scoring or statistical contract, and why the final design prevents the same error. The next stage does
not unlock on approval without that causal account.
