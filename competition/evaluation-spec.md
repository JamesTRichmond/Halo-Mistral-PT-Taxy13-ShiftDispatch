# ShiftDispatch evaluation specification

Status is draft for James's Gate 1 review. This specification records proposed engineering choices alongside the approved strict-success metric and 1.5 percentage-point regression ceiling. Dataset materialization, scorer implementation and model evaluation are pending.

## Task and scope

ShiftDispatch recommends how a dispatcher should cover a disrupted refrigeration-service appointment. Inputs contain the job date and location, equipment and activity, technician records, applicable requirements, employer policy, approvals, schedule constraints and numbered evidence records. Outputs identify the recommended changes, affected jobs and technicians, supporting evidence IDs, blockers and required approvals.

The initial scope is U.S. stationary refrigeration with reviewed federal sources and explicitly fictional employer policies. State comparisons require verified source coverage before inclusion. Country, state, industry and organization fields support later coverage. An uncovered requirement produces a targeted clarification request. Recommendation quality is the initial evaluated capability. Human dispatchers approve changes.

The reference model is `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Pin its revision, tokenizer, chat template and serving environment before baseline collection. Control the system message so the template's default date cannot change a comparison.

## Strict case success

A case passes when all of these conditions hold.

- The response selects the requirements applicable to the supplied work, location, date and organization.
- Its proposed plan respects qualification, approval, availability and scheduling constraints.
- Its citations identify records that support its decision and its stated blockers.
- It requests each material missing fact or approval needed for its plan.

Each case declares acceptable plans, required evidence relationships and unresolved conditions. Equivalent feasible plans pass. An invented requirement, unsupported assignment, unnecessary hold or claim that a change has already executed fails. Malformed output fails. Infrastructure failures invalidate the affected run and require a logged retry.

Citation membership alone is insufficient. Gold evidence relationships bind each proposed action to the necessary record IDs. Deterministic checks evaluate structured decisions and evidence relationships. Human review checks ambiguous cases and contradictions in explanatory text. An unresolved contradiction keeps the result provisional.

Use 60 development scenarios and 240 sealed final scenarios. Each set has equal numbers of permitted, blocked and materially uncertain cases. Include authorization, equipment scope, approvals, travel time, appointment windows, parts availability and superseded evidence. Report each decision class and constraint family separately.

Morgan's fictional employer authorization lasts 12 months and requires HR verification plus recorded EHS approval after renewal training. His supplied EPA qualification is valid for the scenario. A training certificate with pending activation blocks reassignment. A paired case adds both activation records and checks the remaining schedule constraints.

## General regression suite

Each category produces a binary item score per seed and a percentage success rate. All counts are distinct items. Use a 50-item disjoint development probe per category. For IFEval and MBPP, author separate development probes so the final collection stays intact.

| Category | Final evaluation collection | Items | Primary scoring |
|---|---|---:|---|
| Reading comprehension | SQuAD v2 validation subset, 500 answerable and 500 unanswerable questions, one question per distinct context | 1,000 | Official normalized exact match against any accepted answer, with an explicit abstention token mapped to the empty answer |
| Arithmetic | GSM8K main test subset | 1,000 | Exact final numeric answer parsed from a fixed final-answer field |
| Instruction following | Complete Google IFEval collection | 541 | Official strict prompt-level success across all instructions in the prompt |
| Structured extraction | Original non-dispatch documents generated independently from training | 1,000 | Valid JSON and exact agreement for every required field |
| Basic coding | Complete sanitized MBPP collection across its splits | 427 | One completion passes all supplied tests in an isolated sandbox |

Reading also reports token F1 and answerable/unanswerable accuracy as diagnostics. Arithmetic normalization accepts equivalent integer or decimal representations without approximate numerical tolerance. Missing or conflicting final answers fail.

Extraction uses ten frozen document formats with 100 independently generated records each. Fields cover names, dates, quantities, identifiers, optional missing values and repeated references. Missing information maps to null. Fix allowed date and numeric normalization before collection. Extra keys and fabricated values fail. Its generator, template roster and seed list must be committed before creating final items.

Coding supplies the task description, required callable name and signature, and a fixed instruction to return Python code. Extract the interface through a deterministic AST rule and validate it before freezing. Reference implementations, tests and other evaluation tasks stay outside the prompt. Supply one completion per seed, execute setup plus tests, and report success per seed. A predeclared parser accepts either one Python fence or plain code. Multiple candidate solutions fail. The sandbox has no network, credentials or host mounts, with one CPU, 1 GiB memory, a 32-process PID cap, 64 MiB writable temporary storage and a 10-second wall-clock execution timeout per task. Terminate the entire process tree on timeout and destroy the sandbox after every task. Prevalidate reference solutions under these limits before freezing. Any incompatible task blocks the freeze until the dataset or environment decision is reviewed.

The MBPP aggregate spans all sanitized splits and is a project regression measure. It must be labeled with that exact collection when reported. Public benchmarks may be familiar to the base model. These results support claims about preservation on this suite, with additional fresh dispatch cases testing the intended skill.

Sources and licenses are recorded from the primary dataset pages. Preserve attribution and applicable notices when publishing derived artifacts.

- SQuAD v2 is distributed under CC BY-SA 4.0. [Stanford source](https://rajpurkar.github.io/SQuAD-explorer/)
- GSM8K is labeled MIT. [OpenAI dataset](https://huggingface.co/datasets/openai/gsm8k)
- IFEval is labeled Apache 2.0. [Google dataset](https://huggingface.co/datasets/google/IFEval)
- MBPP is labeled CC BY 4.0. Verify the 427-task sanitized union during materialization. [Google Research dataset](https://huggingface.co/datasets/google-research-datasets/mbpp)

## Pairing and reproducibility

Use inference seeds 17, 43 and 101 for every evaluated checkpoint. Use temperature 0.2, top-p 1.0 and top-k disabled, with fixed output budgets per category. Proposed budgets are 256 tokens for reading, 1,024 for arithmetic, 2,048 for instruction following, 512 for extraction, 2,048 for coding and 1,024 for dispatch. Freeze engine-specific equivalents and per-request seed derivation before baseline execution.

Both models receive byte-identical prompts, evidence, tools, decoding limits and scorer versions. Format substitutions for the model path are the only intended comparison change. Retain task ID, seed, rendered prompt, raw response, parsed response, score, failure reason, latency, token counts and model revision. A truncated response counts under the normal scorer. Record timeouts as model failures only when the prevalidated per-task limits are reached successfully by the infrastructure.

Select benchmark subsets by ascending SHA-256 of a fixed selection seed and stable item ID after enforcing eligibility and context uniqueness. Pin selection seed 20261204. Store selected IDs, source revisions and file hashes. An infeasible count blocks materialization review.

Three runs of the same items remain one item collection. Report category means over seeds and item counts separately. Inference seeds measure decoding variation. Training stability requires separately trained checkpoints.

The final general suite contains 3,968 items. One checkpoint requires 11,904 completions. Base and final checkpoints require 23,808 completions. The 240 dispatch cases add 1,440 completions across both checkpoints and three seeds. The combined planned final comparison is 25,248 completions, excluding probes, retries and optional intermediate-checkpoint runs.

## Regression decision and uncertainty

James's ceiling is a maximum observed mean loss of 1.5 percentage points in each category. Define loss as base success rate minus trained success rate. Categories pass independently. Gains in one category cannot offset another category's loss.

Report a paired item bootstrap interval for mean loss using 10,000 resamples and bootstrap seed 20261204. Resample an item's entire three-seed vector together. Repeated contexts or scenario variants must stay in one cluster for diagnostic intervals. Label bootstrap intervals as descriptive where template dependence or boundary behavior limits inference.

For a conservative confirmation, mark an item harmful if the trained model fails on any seed for which the base model succeeds. Compute the one-sided 99% Clopper-Pearson upper bound on harmful-item probability in each category. Mean loss is bounded above by this probability, so requiring each bound to be at most 0.015 can supply conservative simultaneous coverage of at least 95% across five categories when items are sampled independently from a common category distribution. Seed dependence within an item is preserved. The fixed benchmark subsets and stratified extraction plan require a sampling-design review before that population-coverage claim can be made. Until that review validates an applicable bound, label the bounds diagnostic and leave statistical confirmation unresolved. Shared template or source dependence must be reported.

At 427 items and zero harmful items the upper bound is approximately 1.073 percentage points. Thus this suite can establish the target for some outcomes. Sample size alone cannot guarantee a conclusion.

- Pass a category when observed loss is at most 1.5 points and its conservative upper bound is at most 1.5 points.
- Fail the observed-score criterion when observed loss exceeds 1.5 points.
- Mark other outcomes inconclusive. The conservative bound ignores gains that offset declines and can leave an acceptable model inconclusive.

The confidence procedure is an engineering proposal for review. An inconclusive final result keeps the release gate open. Any changed uncertainty method or additional independent test must be specified and reviewed before collecting its outputs. Preserve the original result and disclose the additional assessment. Final items and failures stay outside training and model-selection work.

## Contamination and source controls

Separate training, development and final scenario structures, document templates and policy combinations. Reserve the Morgan example for development. Check exact text hashes and normalized token five-gram Jaccard similarity of at least 0.80, then manually inspect flagged pairs. Also inspect generator ancestry and semantic reuse that lexical checks miss. Compare the entire training corpus with general benchmark prompts, answers and reference code. Remove contaminated training rows before tuning.

Final source packets contain reviewed snapshots with issuing authority, URL, jurisdiction, section, applicable dates, retrieval timestamp and content hash. Preserve the original extracted text and the reviewed rule representation. Label fictional employer policies explicitly. Live web results stay outside scored runs.

Tavily can support source discovery and Firecrawl can support extraction when the provider credits and usage conditions are verified. Review extracted text against the original source before admitting a rule. Broad legal coverage remains unverified until its sources and cases pass review.

## Freeze and gates

| Taxy13 tier | Current component |
|---|---|
| 1 Era | Evaluation & Data |
| 2 Stage | Task selection and evaluation design |
| 3 Gate | Gate 1, pending James's review of the design |
| 4 Module | Evaluation harness design, three hours of active investigation |
| 5 Tracks | Task scorer, general regression, sources and contamination |
| 6 Components | This specification, pinned item manifest, scorer contract and budget estimate |

The existing causal-understanding check is recorded in the conversation. James correctly identified that HR verification alone leaves the EHS approval requirement outstanding. Review of the statistical proposal is still required.

Gate 1 approves dataset choices, selection rules, scorer contracts, generator design, sampling settings and the uncertainty policy using small fixtures. Large dataset generation follows that approval. Freeze immutable dataset and scorer revisions, selected item IDs, generator version, prompts, hashes and sandbox image after materialization and before baseline collection. Validate scorer edge cases and reference answers, and review exclusions before model outputs are collected. Gate 1 remains open until James reviews the design and statistical qualification. The later artifact-freeze gate remains open until materialization and validation finish.

The initial implementation uses disjoint development probes. After Gate 1, Pass 1 must demonstrate data loading, finite learning signals and a reloadable checkpoint within 3-5 optimizer steps before a full training run. Each experiment changes one independent variable. Two failures from the same root cause trigger a pivot or scope cut.

## Resources and publication

Cash overage is capped at $0. Before running inference or generation, verify available provider balances, expiry, rates and controls that prevent cash charges. Estimate tokens and runtime from a small development probe, record the ledger entry and reserve credits for the final comparison and recovery. Source research and this specification used no partner-funded jobs.

The release bundle includes the evaluation command, pinned manifest, scorers, raw outputs, aggregates, contamination checks, regression report and limitations. Models, datasets and writeup become public only on James's publication instruction. Keep final evaluation artifacts private through model selection and publish them for submission.

The competition cutoff is December 13, 2026 at 11:59 p.m. CET, based on the supplied organizer announcement and James's time clarification. The internal freeze target is December 12 at 11:59 p.m. CET.

## Review status

This commit defines a proposed experiment. Datasets have not been materialized, scorer code has not been written, and measurements have not been produced. Exact revisions, cost feasibility and scorer validation remain freeze prerequisites.
