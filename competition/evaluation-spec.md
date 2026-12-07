# ShiftDispatch Gate 1 contract

Status: Gate 1 closed by James on 2026-12-05 after Governor readiness confirmation at
`60a682b3ceb8263763fdc50fe0a6d08b6ec70a5b`. Gate 1b implementation is active. No training or
credit-consuming evaluation has run.

## Decision register

| State | Decision |
|---|---|
| Approved by James | Track `ft-mistral`, model `mistralai/Ministral-3-8B-Instruct-2512-BF16`, recommendation-only scope, strict case success, HR verification and recorded EHS approval for Morgan, $0 cash overage and Cards 1–9 below |
| Proposed here | Output schema and scorer contract, 60 development cases, training-stage sizes, resource estimates and four-lane implementation contract |
| Pending execution evidence | Hub, dataset and scorer revisions, verified provider balances, rates, expiry and hard billing controls, GPU availability, serving path, final training method and public artifacts |

James's Gate 1 closure fixes the task, regression, sampling, judge-scope and Option 1 follow-up contracts recorded
below. Items explicitly assigned to later gates remain proposals until their named approval.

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

An input contains catalogs of valid job, technician, subject, evidence, approval and missing-fact IDs. An output ID outside
the corresponding catalog fails. IDs use exact, case-sensitive matching without whitespace trimming.
Approval IDs come from the case instead of from a global list that might
invent an authority. A `REASSIGN_JOB` needs a technician and no proposed start. A `RESCHEDULE_JOB` needs an RFC 3339
start with seconds and an explicit offset. The scorer compares starts as UTC instants and preserves fractional
precision. The scheduling profile excludes leap seconds and starts outside the representable UTC calendar.
`HOLD_JOB` and `NO_CHANGE` take neither a technician nor a start. Each action and blocker needs at least one evidence ID.

### Gold contract

Each case has one or more accepted plans. An accepted plan declares:

- the decision class and canonical action tuples;
- required and permitted evidence IDs for every action;
- required blocker tuples and their evidence;
- required approval IDs and subjects;
- required missing-fact IDs;
- permitted optional findings that do not change the plan;
- a `variant_group_id`, split and seven-family coverage flags.

In gold records, `evidence_ids` is the mandatory set on each relationship. The optional
`permitted_evidence_ids` field is the full allowlist and defaults to the mandatory set. Gold
`optional_findings` declares any additional entries by `blockers`, `required_approvals` or `missing_facts`.
An optional entry has its own evidence requirements. Semantic identities exclude evidence arrays, so repeating
one identity with a different citation list fails. Each response must match one complete accepted plan.

The scorer canonicalizes object keys and array entries. A model passes one case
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

The evaluation harness records the raw response before parsing and supplies the transport classification.
The scorer returns no numeric score for a classified infrastructure failure. A generation timeout is a model failure only after the same
deadline has passed for prevalidated control requests and the endpoint health check remains good. An infrastructure
timeout is not converted into model score zero. For the 3,968-item suite, permit one identical transport retry per verified infrastructure
failure, at most ten retry attempts per checkpoint across the suite, with identical deadlines and eligibility for
Base and Trained. Retry only the original payload, seed and request ID. Record every failure, cause, timestamp,
health evidence, model, item, seed, attempt and disposition. Stop both sides on exhaustion, repeated outage or
expiry cutoff; incomplete evidence cannot certify promotion. Reserve both retry budgets before launch. James may
authorize this suite only after provider evidence confirms complete credit coverage, expiry time ahead of the
December 13 credit expiration, a provider-enforced $0 cash fallback and enough time for both arms and retries.
Use the earlier verified provider cutoff if applicable. Stop if expiry or overage protection cannot be verified.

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
python -m competition.evaluation.evaluate_shift_dispatch \
  --model <prefetched-full-checkpoint-directory> \
  --manifest competition/evaluation/manifests/shiftdispatch-final-v1.json \
  --seeds 17 43 101 \
  --output-dir <outside-repository-directory>
```

The offline evaluator requires a pre-existing full local checkpoint directory. If the candidate uses LoRA, export a
merged checkpoint for this backend. A version-1 JSON manifest declares `split`, `tokenizer_path` (relative to the
manifest or absolute), `max_new_tokens`, and `cases`. Each row carries the model-visible `prompt` and scorer-only
`case`, `decision_class` and `variant_group_id`. The evaluator supplies the pinned system message and output
schema. Freeze the manifest, tokenizer and output cap before collecting model outputs. The output directory is new
and outside the checkout. It holds the run receipt, separate raw-response and score JSONL ledgers joined by case
ID and seed, and a summary emitted on completion.
The generation loop and output contract can be tested without weights. Clean-checkout end-to-end execution on
the pinned checkpoint remains a Gate 1b prerequisite. One invocation produces 240 x 3 = 720 completions. Running it once for the base and
once for the trained model produces 240 x 3 x 2 = 1,440 completions. The command does not run the general-regression
suite.

Compare complete sealed ledgers offline with
`python -m competition.evaluation.compare_shift_dispatch --manifest PATH --base-results DIR --candidate-results DIR`.
The paired command requires identical evaluation pins and case-and-seed prompts and rejects incomplete or unscored
evidence. The bound can qualify a candidate only if the frozen manifest records an approved independent cluster
design with `independent_cluster_design: true`. The command reports only the task verdict.

A backend-confirmed model timeout counts zero. The in-process local backend has a token cap and no wall-clock
watchdog. A transport or runtime outage is logged unscored and aborts the run without a summary.

### General regression artifact

| Category | Frozen final collection | Items | Headline scorer |
|---|---|---:|---|
| Reading | SQuAD v2 validation, 500 answerable and 500 unanswerable, one question per context | 1,000 | Official normalized exact match; the explicit abstention token maps to the empty answer |
| Arithmetic | GSM8K main test subset | 1,000 | Exact normalized value from the fixed final-answer field |
| Instruction following | Complete Google IFEval | 541 | Official strict prompt-level success |
| Structured extraction | Ten original non-dispatch formats, 100 records each | 1,000 | Valid JSON and exact required-field agreement; extra keys fail |
| Basic coding | Complete sanitized MBPP union, labeled as this project aggregate rather than a standard test-only result | 427 | One parsed Python solution passes every supplied test |

Selection orders eligible stable IDs by SHA-256 of `20261204 || stable_id`. Store source revisions, selected IDs,
licenses and file hashes. The separate offline command is:

```bash
python -m competition.evaluation.evaluate_general_regression \
  --model <prefetched-full-checkpoint-directory> \
  --manifest <frozen-local-general-regression-manifest> \
  --seeds 17 43 101 \
  --output-dir <outside-repository-directory>
```

See [Offline general regression](evaluation/GENERAL_REGRESSION.md) for materialization, runtime pins and paired analysis.
Evidence consists of the pinned manifest, scorer revisions, rendered prompts,
raw and parsed responses, per-item results, aggregate JSON, confidence-bound report and environment manifest. The final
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

Inference seeds are 17, 43 and 101 with approved temperature 0.2, top-p 1.0 and top-k disabled. Repeated seeds measure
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

The hard observed-loss veto is 0.010 in each category. The population certification margin is 0.015.

### Approved paired regression bound

Freeze the item roster, strata, weights and dependence groups before seeing outputs. Each item contributes its
three-seed mean difference. Give each item equal weight inside its stratum and retain the category stratum masses
above. Collapse each dependence group to its weighted mean X and total weight w, even across strata. Weights sum to
one. Use context groups for reading, shared problem families for arithmetic and coding, shared prompt variants for
IFEval, and common source scenarios for extraction. Treat formats as fixed strata only when independent source
records within each format are defensible. Correlated templates or shared random effects spanning groups require
coarser grouping. If independence cannot be defended, report the frozen-suite estimate and INCONCLUSIVE confidence.
A task item, seed or variant cannot contribute a second independent observation.

For independent bounded cluster means X_j in [-1,1] with fixed weights, target mu=sum(w_j E[X_j]) conditional on
this design and fixed decoding protocol. For each proposed upper endpoint m < 1 use the product of factors

    E(m) = product_j [1 + 0.90 (w_j / max(w)) (m - X_j) / (1 - m)].

Each factor is positive and nondecreasing in m. Under mu >= m, the arithmetic mean of expected factors is at most
one. Independence and the arithmetic-geometric mean inequality give E[E(m)] <= 1. Markov's inequality bounds the
chance of E(m) >= 100 by 1%. Invert the test: U is the infimum m in [-1,1) reaching 100, or 1 if none reaches it.
Use summed log1p terms and compare directly at the margin to avoid rounding. The bet 0.90 is fixed before outcomes.
Five one-sided 99% upper bounds give at least 95% simultaneous coverage by union bound, conditional on the stated
assumptions. The population is limited to the predeclared sampling design. A curated fixed suite alone supplies
descriptive outcomes.

Apply the rules in order to the unrounded weighted observations. Any category above 0.010 is FAIL and vetoes
promotion. In each remaining category, if every paired item mean difference is zero, return INCONCLUSIVE,
including when E(0.015) reaches 100. Offsetting nonzero differences do not trigger this override. Otherwise a
category passes only with a valid independent-cluster design and E(0.015) >= 100. Every other result is
INCONCLUSIVE. Overall FAIL takes precedence, five category passes give PASS, and any other combination is
INCONCLUSIVE. The observed veto is descriptive. It does not certify a 1.0-point population margin.
With b gain-only and c harm-only items, b>0,c=0 increases evidence relative to all-zero at equal weights.
With b=c=0 and equal cluster weights the evidence is (1+0.90*0.015/0.985)^n and the override still applies. Unequal weights can leave the
same item count inconclusive. A rare harmful change sharply reduces evidence. Fractional and mixed seed outcomes
use the actual signed means. Keep the any-seed harmful count and 99% one-sided Clopper-Pearson upper endpoint
as a secondary binomial diagnostic for independent exchangeable item indicators. Label that endpoint descriptive
where clustering or stratification violates that assumption.

Alternatives on the same weighted cluster means and five-category allocation:

* Weighted Hoeffding adds sqrt(2 log(100) sum(w²)) to the observed loss. It admits heterogeneity and bounded
  independent clusters. Its radius is unchanged for sparse, gain-only and all-zero observations. At zero it takes
  over 40,900 equally weighted units to certify this margin.
* The previous paired stratified percentile bootstrap resampled entire clusters and averaged seeds before inference.
  Sparse harm gives a small empirical upper tail, gain-only samples include no unseen harm, and all-zero data give
  zero width. Its nominal 99% category bounds had sparse-boundary coverage 94.6%, 96.1% and 98.5% at 427, 541
  and 1,000 items. Retain validate_statistics.py with its original defaults. This method cannot certify the gate.

Run `python competition/evaluation/validate_cluster_bound.py` from the repository root. Columns give item
count, scenario, grouped flag, coverage at truth, its Monte Carlo SE, PASS, FAIL and INCONCLUSIVE fractions.
Using NumPy 2.3.5, PCG64 seed 20261205 and 50,000 trials per cell, all 42 cells ran. Sizes were 427, 541
and 1,000 with singletons or two half-weight strata including perfectly dependent pairs. Minimum coverage
was 0.99842 and maximum estimated SE was 0.00017762. All six zero cells returned 0% PASS, 0% FAIL and
100% INCONCLUSIVE. At 427 grouped items the improving scenario gave 83.920% PASS, 0% FAIL and 16.080%
INCONCLUSIVE. At the boundary these fractions were 0.038%, 67.156% and 32.806%. In the clearly failing
scenario they were 0%, 99.288% and 0.712%. The diagnostic also covers gain-only, near-boundary and fractional
three-seed differences. Coverage measures the unmodified bound. Gate outcomes additionally enforce the observed
veto and all-zero override. The simulations test these designs. The guarantee depends on the independence and
weight assumptions above.

### Independent assessment and all-zero triage

**Option 1 (approved by James).** Freeze both assessments before viewing any outputs. Register disjoint sealed
cluster rosters for task and regression, candidate and Base revisions, seeds, weights, formulas, cutoffs, retry
policy and the follow-up trigger. Each assessment has the same class/category sizes and acceptance rules. Run 2
requires fresh independent scenario families and regression units, including independence from Run 1. Neither
the checkpoint nor the procedure may be selected or modified using Run 1 results.

Evaluate all three class and five category observed ceilings and both task and regression confidence criteria.
Run 1 PASS qualifies. Any Run 1 FAIL ends promotion for this checkpoint. Only a Run 1 INCONCLUSIVE with every
observed loss verified <= 0.010 and no FAIL permits one independent follow-up. If these ceilings cannot be
verified, hold. Run 2 may independently qualify the checkpoint only by passing every criterion on its first
pre-specified execution. Retain both reports and label which run qualified. Never pool evidence, choose the
better run, tune cutoffs, or overturn a FAIL. A Run 2 FAIL or INCONCLUSIVE ends the attempt. No third assessment,
including after a pipeline repair. If the independent reserve or credit authorization is unavailable, hold.

An all-zero task or category is INCONCLUSIVE on either run and cannot qualify a candidate. A FAIL elsewhere
still vetoes the whole candidate. Allow one read-only audit of joins, logs, checkpoint paths and config versions.
Resolve as a confirmed tie or document an instrumentation defect; preserve invalidated outputs. Verification of
a repair cannot create another qualifying attempt. Transport retries follow the frozen infrastructure rules.
The stated confidence levels apply to each pre-specified assessment. Two opportunities to qualify do not
supply a candidate-wide 95% guarantee: a union bound allows up to 10% task-bound error across two looks.

### Task improvement

Use the signed gain (Trained minus Base), reversing the regression loss sign. For each of 240 cases average
the three paired binary strict-success differences at seeds 17, 43 and 101. Each class (PERMITTED, BLOCKED,
MATERIALLY_UNCERTAIN) has 80 cases and mass 1/3. Each case therefore has mass 1/240. Keep raw pairs intact.
Freeze family IDs, sizes and membership, including cross-class links, before outputs. Never split related
variants or regroup after inspection. Freeze a sample design supporting independence between families.
With a convenience-only roster the estimate describes the roster; it cannot certify generalization.

**One-sided 95% weighted Hoeffding lower bound.** Condition on the frozen design. For family g let n_g be its
total case count across classes, w_g = n_g/240, and X_g its mean item gain. The target is the design-weighted
expected gain, sum(w_g E[X_g]). The observed gain G = sum(w_g X_g) is also the mean of the three class gains.
Arbitrary dependence within a family and differing family means are allowed. Independent families contribute
bounded terms in [-w_g,w_g]. Hoeffding's inequality gives the lower endpoint
L = max(-1, G - sqrt(2 ln(20) sum(w_g²))). This is a closed form: no resamples, quantile interpolation,
or inference RNG. Use natural logarithms, binary64 for L and unrounded comparisons. Compute observed vetoes
and gain thresholds with integer paired-success totals. Require effective independent count
N_eff = 240²/sum(n_g²) >= 60, compared by integer cross-multiplication. This design floor caps the confidence
deduction at 31.61 points. Even 240 independent singletons deduct 15.80 points. A moderate real gain may
therefore remain inconclusive. Freeze and report the per-class counts and N_eff for each assessment.

Apply the task rules in order to complete, valid pairs. Missing or invalid evidence cannot produce a PASS.
A confirmed class loss > 0.010 is FAIL (three net lost successes out of 240 class completions suffice).
Otherwise all 240 item gains exactly zero is INCONCLUSIVE, including cancellations within each item's three
seeds. Otherwise observed gain below 54 net successes out of 720 (+7.5 points) is FAIL. With observed
gain >= +7.5 points and every class within its ceiling, PASS requires the independent design, N_eff >= 60
and L >= +0.075. Otherwise return INCONCLUSIVE. Constant nonzero item differences use the same bound.
Class or category vetoes take precedence in the combined verdict. A sealed task PASS also needs all five
regression categories to PASS for promotion.

**Synthetic validation.** From the repository root run `python competition/evaluation/validate_task_bound.py`.
NumPy PCG64 seed 20261206, 50,000 independent trials per cell, three class offsets (-0.04, 0, +0.04).
Within each cluster outcomes are shared: gains flip three seeds, harms flip one. A singleton design has
80 independent cases per class. The unequal design has 40 cross-class triples and ten four-case families
per class (70 independent families, N_eff = 68.571). The target is identical under both designs.

| Design | True gain | Coverage | Monte Carlo SE | PASS | FAIL | INCONCLUSIVE |
|---|---:|---:|---:|---:|---:|---:|
| Singletons | 0.070 | 1.00000 | 0 | 0 | 0.59546 | 0.40454 |
| Singletons | 0.075 | 1.00000 | 0 | 0 | 0.51946 | 0.48054 |
| Singletons | 0.080 | 1.00000 | 0 | 0 | 0.43878 | 0.56122 |
| Singletons | 0.400 | 0.99998 | 0.00002000 | 1.00000 | 0 | 0 |
| Unequal | 0.070 | 1.00000 | 0 | 0 | 0.57352 | 0.42648 |
| Unequal | 0.075 | 1.00000 | 0 | 0 | 0.52602 | 0.47398 |
| Unequal | 0.080 | 1.00000 | 0 | 0 | 0.48544 | 0.51456 |
| Unequal | 0.400 | 1.00000 | 0 | 0.67188 | 0.00002 | 0.32810 |

Coverage counts L <= true gain; SE is sqrt(p(1-p)/50000). With zero misses the plug-in SE is zero and
the exact one-sided 95% upper miss rate is 1 - 0.05^(1/50000), about 0.000060. These simulations check
the implementation under the specified designs. Finite-sample coverage follows from the independent-family
assumption and bounded scores. Development promotion selects a
candidate only. Judges receive a plain-English verdict scoped to the tested population and checkpoints, followed
by the statistical evidence, assumptions, per-class and per-category results, observed vetoes, independent
follow-up disposition and all-zero overrides. The offline judge command runs 720 completions per checkpoint,
1,440 for both. The 3,968-item regression verification artifact stays separate (23,808 additional completions,
25,248 combined).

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
| SFT LoRA | SFT is supported; `examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml` proves the language-only target on 14B, while the 8B release recipe is full tuning. One 8B LoRA smoke is still required | 4,000 to 8,000 accepted conversations, balanced by class and family; 60 task-development cases remain excluded | Frozen schema, deterministic scorer fixtures and leakage filter | Proposed 1 x H200, 4 to 12 GPU-hours; adapter first, merged fallback; API use 5M to 20M generated tokens if synthetic drafting is approved; credit cost unknown | Against base on 60 development cases: observed gain >= +7.5 points, no class loss > 1.0 point and general probes within ceiling; dev screening only. Sealed promotion additionally requires the 95% lower bound >= +7.5 points | Composite memory, target mismatch, overfit; reduce length or rank, then use multi-GPU FSDP2; SFT remains an independent candidate |
| DPO | Supported by `examples/preference/ministral3/dpo-ministral3-8b-tulu3-prefmix.yaml`; documented 20-step 8 x H200 full-tune smoke, not a ShiftDispatch LoRA result | 2,000 to 4,000 prompt/chosen/rejected rows from frozen SFT failures | SFT candidate, pair-quality audit, no equal or empty replies, deterministic chosen-better verifier | Proposed 2 to 8 x H200, 12 to 48 GPU-hours; adapter or merged path must be re-smoked; API use 4M to 16M tokens; cost unknown | At least +2 points over SFT overall, no class or regression category worsens beyond its gate | Reference-model memory and noisy pairs; fall back to SMPO or retain SFT |
| SMPO | Supported by `examples/preference/ministral3/smpo-ministral3-8b-tulu3-prefmix.yaml`; documented 20-step 8 x H200 full-tune smoke | Same pair schema and range as DPO; run as a separate single-variable candidate | Same pair audit; margin settings fixed before pilot | Proposed 1 to 8 x H200, 8 to 32 GPU-hours; same export checks; API use shared with pair generation; cost unknown | Same +2-point rule versus SFT, then head-to-head with DPO on identical development prompts | Margin sensitivity; one pilot only before choosing DPO or SMPO; retain SFT if neither earns promotion |
| Rejection sampling | `scripts/inference/reward_model/rejection_sample.py --output_format offline_grpo` produces offline groups; generation is a data stage, not a trainer | 1,000 to 2,000 prompts, 4 to 8 completions each, with raw verifier scores retained | Frozen reward, scorer and leakage contract; reward must separate accepted and rejected completions on fixtures | Proposed 1 x H200, 4 to 16 GPU-hours or 8M to 40M API output tokens; no paid run before hard billing controls; cost unknown | At least 20% non-tied groups and verifier precision at least 0.98 on a blinded 200-output audit | Tied or exploitable rewards; stop and use preference pairs rather than fabricate advantage |
| Offline GRPO | Supported by `examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-gsm8k.yaml`; family release test with chunked scorer is missing | Rejection-sampling rows: `prompt`, 4 to 8 `completions`, aligned finite `rewards`; 1,000 to 2,000 groups | Successful rejection-sampling audit, chunked-scorer smoke, nonzero advantages and reloadable checkpoint | Proposed 8 x H200, 16 to 64 GPU-hours; gathered or adapter path contingent on smoke; no generation API during training; cost unknown | At least +2 points over the best preceding candidate, no class loss over 1.0 point, all regression categories pass | Untested family path, tied rewards and cost; stop after two same-root failures and retain SFT or preference winner |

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
| 1. Specification, scorer and Halo runs | Halo Engineer writes `competition/evaluation-spec.md`, `competition/evaluation/contracts/**`, future ShiftDispatch evaluator entry points and ShiftDispatch configs on `task/gate1b-halo`; Governor read-only review | Approved contract to schema, scorer, fixtures, configs and run logs | Schema tests, fixture tests, 50-item probes and 3 to 5-step smoke; hand to Governor through Deputy | Starts after Gate 1 for implementation; no production data dependency for fixtures; stop after two failures with one root cause |
| 2. Synthetic scenarios and preference pairs | Halo Engineer owns `data-generation/shiftdispatch/**`; an authorized Vibe draft may arrive on `draft/vibe-scenarios` and is reviewed before cherry-pick | Frozen schema, source packet IDs and leakage rules to draft scenarios, pair provenance and manifests | Deterministic scorer acceptance, balanced coverage, human sample audit and zero unresolved leakage flags; hand to Lane 1 | Fixtures may start after Gate 1; production generation waits for schema, verifier and leakage approval; stop on verifier precision below 0.98 or budget guard failure |
| 3. Offline authoritative source packets | Halo Engineer owns `competition/sources/**` on `task/gate1b-sources`; Tavily and Firecrawl are tools, not authorities | Issuer pages to reviewed immutable packets and rule records | Source-class separation, original-text comparison, effective dates and hashes; hand packet manifest to Lane 2 | Discovery may start after Gate 1; no paid calls until controls verified; stop on unverifiable provenance or jurisdiction ambiguity |
| 4. Compute, sandbox and evaluation infrastructure | Halo Engineer owns future evaluation-runtime and ShiftDispatch-infrastructure directories plus infrastructure notes on `task/gate1b-infra` | Provider inventory and frozen contracts to sandbox image, runners, cost probe and artifact layout | MBPP limit tests, endpoint parity, immutable image digest, cost estimate and clean-checkout command; hand to Lane 1 | Free offline work may start after Gate 1; paid compute waits for verified credits, hard billing controls and James's authorization; stop before any cash charge or unbounded retry |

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

Gate 1 closed on 2026-12-05 after Governor readiness confirmation, Deputy reconciliation and James's formal
close. Gate 1b now implements fixtures, scorers, manifests, cost controls and smoke tests.

James completed the Mistakes & Deltas check-in. The original bootstrap achieved 94.6% coverage against a
99% target in the 427-item sparse-boundary diagnostic. Rare harms were underrepresented in empirical tails,
risking false certification. Independent clusters prevent shared failures among related items from counting
as independent evidence. In Morgan's case, clean JSON and valid renewal paperwork still fail strict success
for reassignment if either HR verification or EHS activation is missing. With both recorded, a reassignment
passes when the other gold requirements and citations are satisfied. A justified hold with the complete
required evidence in a different order passes the same set comparison.

## Decisions and dependencies for Governor review

| Decision | State and source |
|---|---|
| Cards 1–2. Observed task gain and one-sided 95% lower bound each >= +7.5 points | APPROVED by James |
| Card 3. Maximum observed loss of 1.0 point independently in each dispatch class | APPROVED by James |
| Card 4. Maximum observed loss of 1.0 point per general category, fixed-weight E(0.015) >= 100 in all five | APPROVED by James |
| Cards 5–6. Pre-registered independent follow-up for INCONCLUSIVE, Option 1: one independent Run 2 may qualify only after an eligible Run 1 INCONCLUSIVE. No pooling, reversal of FAIL or third attempt. All-zero remains INCONCLUSIVE | APPROVED by James |
| Card 7. Temperature 0.2, top-p 1.0, top-k disabled, seeds 17/43/101 | APPROVED by James |
| Card 8. Judge reruns only 240 cases, with separate general verification and scoped verdict | APPROVED by James |
| Card 9. Conditional general-suite authorization, hard $0 overage and bounded symmetric retries | APPROVED by James |
| Cards 10–11. Causal check-in on coverage and scoring | COMPLETED by James |
| Gate 1 closure | CLOSED by James on 2026-12-05 after Governor readiness confirmation at `60a682b3ceb8263763fdc50fe0a6d08b6ec70a5b` |

Gold authors derive the action sets from job scope, applicable dated rules, travel, parts and appointment evidence.
A renewal certificate establishes training only. Known pending HR or EHS activation blocks assignment. An unknown
material input with no decisive blocker requires the missing fact. Check every required relation against one complete
gold plan. Equal IDs use exact Unicode scalar sequences, case-sensitive, with no trimming or folding. JSON syntax
whitespace is allowed. Arrays compare as sets after duplicate rejection. Sort tuples by their exact typed fields.
Use explicit date-time format validation; canonicalize an offset timestamp to its exact UTC instant before comparison.
A reschedule has null technician. Every case needs a nonempty action set. JSON null is a literal, never the string
"null". A hold recommends no schedule mutation. NOT_EXECUTED reports recommendation-only status in every class.
A structured uncertain response needs an allowed hold and the exact missing fact. Correct schema with wrong evidence,
an ID prefixed by a space, duplicate evidence or an invented approval scores zero. Permuting valid evidence preserves
success. A contradiction only in explanation goes to human release review. Production fixture execution is pending.

SQuAD maps the entire case-sensitive token ABSTAIN after ASCII edge trimming to empty; reject empty raw responses.
Otherwise apply official exact-match normalization. GSM8K accepts one final field on the last line prefixed by
"FINAL: " and a signed decimal number with digits on both sides of an optional decimal point. Compare exact decimal
values. Abstention, null, multiple final fields and missing answers fail. Extraction requires exactly the declared
keys, types and values, including literal null for absent fields; compare strings exactly with no implicit date or
whitespace conversion. Freeze canonical ISO dates in the gold. Render the fixed explicit system message before
tokenization on every path and compare both bytes and token IDs under two mocked host dates before any baseline.

| Gate and deadline | Owner, first action, evidence and dependency |
|---|---|
| Gate 1 before implementation | Governor confirms readiness on the exact revision, Deputy reconciles findings and James formally closes. Freeze class definitions, cluster assumptions, verifier and leakage contract. |
| Lane 1 immediately after closure | Engineer owns evaluation contracts, schema, statistics and scorer in competition/evaluation and task entry points. Build only hand-authored scorer fixtures first. Pin Hub, tokenizer and template revisions before rendering any model probe. Deliver fixture verdicts to Governor. |
| Lane 2 after closure | Engineer on task/gate1b-data owns data-generation/shiftdispatch. Draft dev-only scenario skeletons. Production waits for accepted source packets, executable verifier and leakage checks. Vibe needs James's scoped authorization. |
| Lane 3 after closure | Engineer on the sources branch owns competition/sources. Index issuer snapshots and separately label fictional employer records. Deliver reviewed hashes before any derived scenario enters production. |
| Lane 4 after closure | Engineer on the infra branch owns competition/infra exclusively. Inspect credit and hard billing evidence offline. Deliver sandbox isolation and reference-probe results before any MBPP model code runs. Verify model serving on vLLM via adapter or merged full composite before scheduled eval. |
| Artifact freeze before baseline | Engineer pins all dataset revisions, split/group roster, source hashes and scorer revision. Governor checks sealed cases are absent from probes and curriculum. |
| Before each credit-consuming probe or run | James authorizes a named estimate after provider evidence guarantees zero cash fallback. Stop on uncertain billing or the existing two-failure rule. |
| Before release | James verifies selected App coverage and monitoring evidence and authorizes public artifacts. Governor requires clean offline replay before submission. |

The eventual HF checkpoint is open-weight and trained in Halo. Prefetch public pinned weights, tokenizer, code and
data as a separate preparation step. The judge command uses local artifacts with networking disabled, zero service
credentials and zero external calls. A missing artifact fails preflight. Mistral API, Nebius, OpenAI, OpenRouter,
Firecrawl, Tavily and White Circle are confined to offline preparation, acquisition or auxiliary grading outside
the submitted scorer. Sealed cases stay out of all external services.
