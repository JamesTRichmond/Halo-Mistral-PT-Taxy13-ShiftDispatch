# Gate 1b infrastructure evidence

This lane records provider controls, MBPP sandbox isolation, and vLLM adapter/merged parity. A template or validator is not execution evidence.

Paid work stays blocked until every provider used by a named run has a verified balance, expiration, eligible service, and provider-enforced $0 cash fallback. A timeout limits runtime but cannot enforce billing. Capture screenshots or API exports outside the repository if they include account data; commit only a redacted hash, timestamp, conclusion, and reviewer.

## MBPP acceptance

Run the probe inside the exact image and launcher that will execute MBPP. Verify the specified one CPU, 1 GiB RAM,
32 PIDs, 64 MiB writable scratch and 10-second wall deadline with boundary probes. Record mount isolation under
`mount_isolation` using `host_mounts_absent`, `root_read_only` and `scratch_isolated_per_task`.
Record the sanitized manifest hash and the actual tested/passed counts in `reference_solutions_passed`.
All 427 references must pass inside that sandbox. Preserve the existing network, secrets, resource, cleanup and
symmetry evidence. The current status is PENDING_EXECUTION.

## vLLM serving parity acceptance

Prefetch the pinned full composite and tokenizer. Capture UTF-8 prompt SHA-256 and input token IDs for the same
fixture under two distinct host dates with the explicit system message set to `current_date: 2026-12-04`.
Record the full module-name inventory to verify the regex selects all 238 language projections and zero
Pixtral modules, then capture this again from the loaded model before training.

Use `python -m competition.infra.check_ministral_snapshot --snapshot PATH --system-message competition/evaluation/system_message.txt`
with the local pinned Hub files to exercise the template under two simulated clock dates and check the saved
weight index. The no-system-message control must change with the clock. These results do not establish token
parity on separate hosts or verify the module names of a running model.

Freeze and hash a logit comparison protocol before serving. Include the fixture, local post-adapter checkpoint,
dtype, next-token position, ordered vocabulary IDs and absolute tolerance. Record raw logits for the same
position and IDs on local inference, adapter serving and merged serving. Top-k log-probabilities cannot substitute
for these logits. Retain prompt hashes, input and output token IDs, finish reasons, checkpoint hashes and
engine logs. Both checks use temperature zero.

- **Pre-SFT Gate 1b smoke (Run B).** `validate_pre_sft_smoke()` checks Base plus synthetic LoRA serving,
  raw-logit tolerance, and adapter–merged agreement on the parsed decision and complete actions. It accepts
  fenced JSON and differences in output token IDs. Passing authorizes Run C (the Base `_dev` baseline) and
  provides agreement evidence only. Use
  `python -m competition.infra.validate_vllm_parity --pre-sft-smoke FILE` to check saved Run B evidence.
- **Post-SFT serving parity gate.** `validate()` requires `parity_mode: strict` on evidence from the trained
  checkpoint, identical output token IDs, unfenced JSON, matching gold fixture actions, and raw-logit tolerance
  before final evaluation. Use `python -m competition.infra.validate_vllm_parity FILE` for strict acceptance.

The Base-only dev probe requires the accepted 60-case dev manifest and uses the frozen temperature 0.2 and three
seeds (180 completions). Both GPU probes await James's run authorization. The current status is PENDING_GPU_EXECUTION.

## Owner launch commands

From the repository root on the authenticated Mac, use a new local output directory outside the checkout for
each command. These are separate launches. The H200 command runs B, validates the report, and then runs C in
the same allocation. Both commands require the bundled inputs to match HEAD. Runtime environments have outbound
networking disabled. Image builds fetch public inputs. The H200 result includes adapter and merged engine logs
when those workers ran.

```bash
modal run competition/infra/modal_mbpp_probe.py --output-dir /absolute/output/run-a
modal run competition/infra/modal_h200_gate1b.py --output-dir /absolute/output/runs-b-c
```

Run A pins the Hugging Face sanitized MBPP commit and materializes its four splits in the image. It retains the
immutable Modal image ID and reference manifest hash. The VM runtime supports nested Linux isolation. A
bubblewrap namespace creates each task's read-only
root and bounded temporary filesystem. Unsupported namespace operations or invisible cgroup limits stop
the run before executing any reference. A failed validator is written to the same evidence JSON.

The H200 launcher requests 48 GiB of host RAM for checkpoint loading and merging. It keeps the Halo local
PyTorch/Transformers/PEFT environment separate from the vLLM serving environment in one image. It captures
two real calendar dates using different timezone scopes on that allocation,
with the system date fixed in both renders. The raw-logit smoke compares eight fixed token IDs at the final
prompt position with a declared 0.25 absolute tolerance. Run C reports per-family figures with overlapping
membership and measures peak Torch allocation and reservation. A failure JSON identifies the stage if the
remote run stops before a complete result. Neither launcher automatically retries a paid run.
