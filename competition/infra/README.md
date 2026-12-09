# Gate 1b infrastructure evidence

This lane records provider controls, MBPP sandbox isolation, vLLM adapter/merged parity, and the Base `_dev` headroom baseline. Raw JSON and engine log artifacts remain outside the repository; only redacted hashes, immutable image IDs, timestamps, conclusions, and reviewer records are committed here.

Paid work stays blocked until every provider used by a named run has a verified balance, expiration, eligible service, and provider-enforced $0 cash fallback. A timeout limits runtime but cannot enforce billing.

## Gate 1b verified standing

| Run | Scope | Status | Launcher revision | Image / engine digest | Primary evidence SHA-256 | Captured UTC | Conclusion and reviewer |
|---|---|---|---|---|---|---|---|
| Run A | MBPP sandbox isolation (`427` sanitized references) | `VERIFIED` | `42bc11af0cb1b38fdcdda3a4baf18dc5aadc1904` | Modal `im-xfaNXz1djNMkBbXplgn1kC` (`sandbox_runtime: vm`) | `300a75a6d272ad5ceef33cc7bf0e8138ed8ba34b6635e3d3a1f8e23481d1265c` | `2026-12-08T07:27:55.092748+00:00` | `MBPP_SANDBOX_EVIDENCE_VALID`; `427/427` passed; `RLIMIT_NPROC` `[32, 32]` under outer UID/GID `65534:65534` (`cap_effective: 0000000000000000`); reviewer: James |
| Run B | vLLM pre-SFT parity smoke (`parity_mode: pre_sft`, `T=0`) | `VERIFIED` | `ba63c921247e0e583572db37de0a94294a7f80b0` (validated on `42bc11af0cb1b38fdcdda3a4baf18dc5aadc1904`) | `vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9` (`vLLM 0.32.0`) | `1315642496890acaaa8db1120700cf6b74c143c16b61da09d1742c6da65f5a96` | `2026-12-08T03:04:12Z` to `2026-12-08T03:05:52Z` | `VLLM_PRE_SFT_SMOKE_VALID`; `238` language LoRA projections and `0` Pixtral modules across `775` composite modules; max abs logit diff `0.03125` (adapter) and `0.0625` (merged) vs `0.25` tolerance; reviewer: James |
| Run C | Base `_dev` headroom baseline (`60` cases × seeds `17, 43, 101`, `T=0.2`) | `VERIFIED` | `ba63c921247e0e583572db37de0a94294a7f80b0` | `1x NVIDIA H200` (`Mistral3ForConditionalGeneration`, `bfloat16`) | `5d208cf8279f9fe0246ccf44b1999477bd56a0681576862d4ec9fa0efc76480c` | `2026-12-08T03:05:52Z` to `2026-12-08T03:27:54Z` (`1321.96s`) | `0/180` strict (`0.0%` across `PERMITTED`, `BLOCKED`, `MATERIALLY_UNCERTAIN`); `180/180` `JSON`-stage failures from Markdown fences and `$schema`/`$id` metadata (`dev_base_ceiling_signal: false`); reviewer: James |

## MBPP acceptance

Run A executed inside the pinned VM sandbox image (`im-xfaNXz1djNMkBbXplgn1kC`) against sanitized MBPP commit
`4bb6404fdc6cacfda99d4ac4205087b89d32030c` with reference manifest SHA-256
`19bb64f2d2fb1be4a4b1dcb670350f2d185610d69664b782209993d205018052`. Boundary probes verified one CPU (`cpu_max: ["vm:1"]`),
1 GiB memory (`memory_max: vm:992716kB`), 32 PIDs (`rlimit_nproc: [32, 32]`, `children_started: 30`, `spawn_errno: 11`),
64 MiB writable scratch, 10-second wall deadline (`timeout_probe_seconds: 10.009`), network denial, secret redaction,
process-tree teardown, and `mount_isolation` (`host_mounts_absent: true`, `root_read_only: true`,
`scratch_isolated_per_task: true`). All `427/427` sanitized MBPP reference solutions passed. Validate saved Run A
evidence offline with `python -m competition.infra.validate_mbpp_sandbox FILE`. The status is `VERIFIED`.

## vLLM serving parity and Base `_dev` baseline acceptance

Prefetch the pinned full composite (`mistralai/Ministral-3-8B-Instruct-2512-BF16` at
`fb3313d27dd71163eb24636a1845883489b542f2`) and tokenizer. In Run B, prompt rendering with explicit system message line
`current_date: 2026-12-04` produced identical UTF-8 prompt SHA-256
`ce554809ac860a9c9f86813b049d04ba9804cf39c34814d79bf89b0dc69a4d76` and `1,573` input token IDs across two host calendar
dates (`2026-12-08` under `Pacific/Kiritimati` and `2026-12-07` under `Etc/GMT+12`). Module enumeration over all `775`
loaded `Mistral3ForConditionalGeneration` modules matched all `238` language projections and `0` Pixtral modules.

Use `python -m competition.infra.check_ministral_snapshot --snapshot PATH --system-message competition/evaluation/system_message.txt`
with the local pinned Hub files to exercise the template under two simulated clock dates and check the saved
weight index. The no-system-message control changes with the clock.

The frozen logit protocol (`logit_protocol_sha256`:
`d7c1a3bf0d64c5467331c1464c8840f77e7df47164c21f915d7127ee7b3f0801`) compares raw logits at the final prompt token over
token IDs `[0, 1, 2, 9, 32, 127, 1000, 10000]` in `bfloat16` at temperature `0` with `0.25` absolute tolerance:

- **Pre-SFT Gate 1b smoke (Run B — `VERIFIED`).** `validate_pre_sft_smoke()` verified synthetic LoRA adapter
  (`adapter_sha256: 2fea455aabb3e170f9bd5f8c41fd4069eb4f9aedef7c6194246200f7b250778c`) and merged serving
  (`model.safetensors` SHA-256 `358e7550224d381d54a85b292a70aecc734b0120662f5cc2ce56d9e0acb33114`) with maximum absolute
  logit differences `0.03125` (adapter vs local) and `0.0625` (merged vs local) and matching parsed decision and
  canonical actions. Check saved Run B evidence with
  `python -m competition.infra.validate_vllm_parity --pre-sft-smoke FILE`.
- **Base `_dev` headroom baseline (Run C — `VERIFIED`).** Scored against `dev_manifest.json` (SHA-256
  `62cbcc68d3fe859f198349d04c3b100ad67c29e635c7f0d84a44505b613a3bf4`) across `60` cases × seeds `17, 43, 101` (`180`
  completions) at `T=0.2`, `top_p=1.0`, `top_k=0`, `max_new_tokens=2048` (`run.json` SHA-256
  `ee61b7ac1bc69b880e3657b76769962798ac9b089588a736591c0c5936a468f1`, `summary.json` SHA-256
  `4035e82a242dbd72a83e940b8bb496515644ac9b2fab208a324e8b85eefc8de3`, `responses.jsonl` SHA-256
  `0f71e5df8ead0bab8551a3efa5e58c94fa28584cba331d054a03d2772265a3a0`, `scores.jsonl` SHA-256
  `00ef3a36091dd1ace6dce14a1cd2102698c03da17d0b703d44abecdfa546cb9c`). Base scored `0/180` strict (`18,316,049,408`
  bytes peak Torch allocated, `18,421,383,168` bytes peak reserved).
- **Post-SFT serving parity gate (`PENDING_AUTHORIZED_SFT_RUN`).** `validate()` requires `parity_mode: strict` on
  evidence from the trained checkpoint, identical output token IDs, unfenced JSON, matching gold fixture actions, and
  raw-logit tolerance before final evaluation. Use `python -m competition.infra.validate_vllm_parity FILE` for strict
  acceptance.

## Owner launch commands

From the repository root on the authenticated Mac, use a new local output directory outside the checkout for
each command. Runtime environments have outbound networking disabled (`block_network=True`) and zero automatic retries.
Image builds fetch public inputs in cached layers ahead of launcher code copies, and H200 runs commit artifacts to
Modal Volumes with SHA-256 verification on download.

```bash
modal run competition/infra/modal_mbpp_probe.py --output-dir /absolute/output/run-a
modal run competition/infra/modal_h200_gate1b.py --output-dir /absolute/output/runs-b-c
modal run competition/infra/modal_sft_train_and_eval.py --output-dir /absolute/output/sft-run
```

`modal_sft_train_and_eval.py` executes Stage 1 (verified 420-row counterfactual corpus build, Halo 1.3.0 Hopper SFT LoRA
training on `competition/infra/sft_shiftdispatch.yaml`, `halo run merge-peft-adapters`, and Hugging Face-ready adapter
export) and Stage 2 (post-SFT `parity_mode: strict` vLLM validation plus 180-completion `_dev` evaluation) sequentially
through the `shiftdispatch-sft-artifacts` Modal Volume.
