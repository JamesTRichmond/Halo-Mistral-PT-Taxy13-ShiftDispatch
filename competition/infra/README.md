# Gate 1b infrastructure evidence

This lane records provider controls, MBPP sandbox isolation, and vLLM adapter/merged parity. A template or validator is not execution evidence.

Paid work stays blocked until every provider used by a named run has a verified balance, expiration, eligible service, and provider-enforced $0 cash fallback. A timeout limits runtime but cannot enforce billing. Capture screenshots or API exports outside the repository if they include account data; commit only a redacted hash, timestamp, conclusion, and reviewer.

## MBPP acceptance

Run the probe inside the exact image and launcher that will execute MBPP. The evidence must show: network connection denied; writes outside the task directory denied; environment secrets absent; CPU, memory, file-size, open-file, process and wall-time limits enforced; descendants killed on timeout; a clean working directory per item; Base and Trained receive the same image digest and limits. The current status is PENDING_EXECUTION.

## vLLM serving parity acceptance

Prefetch the pinned full composite and tokenizer. Render the same fixed prompts with `current_date: 2026-12-04`. Compare adapter serving with the selected merged-weight export using identical engine revision, dtype, sampling and seeds. Record prompt byte hashes, token IDs, output token IDs, finish reasons, log-prob availability, checkpoint hashes and engine logs. Exact token equality is required at temperature zero for the parity smoke; the approved evaluation sampling remains temperature 0.2. The current status is PENDING_GPU_EXECUTION.
