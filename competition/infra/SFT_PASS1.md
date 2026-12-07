# ShiftDispatch SFT Pass 1

James runs the launcher from an authenticated Modal checkout after authorizing Stage 1. The output
directory must be new and outside the checkout.

    modal run competition/infra/modal_sft_pass1.py --output-dir /absolute/path/shift-sft-pass1

The launcher pins the public Halo 1.3.0 Hopper image by digest. An image-build step reads the fixed
public Ministral commit and checks all three tokenizer and chat-template byte hashes. The H200
runtime has networking blocked and zero automatic retries. The software configuration accepts no
training corpus argument and uses one repeated fictional conversation, with a fifth identical row
reserved for Halo's loader split. Evaluation on that row is disabled.

Halo runs four optimizer steps on the same diagnostic batch with the canonical system date,
2026-12-04. The log includes Halo's passive efficiency metrics. The evidence requires four
recorded finite losses, a final loss lower than step 1, and 238 trained A/B projection pairs confined
to the language model. It reloads the adapter, runs JSON inference, uses Halo's merge-peft-adapters
CLI, reloads the standalone model, and scores both JSON responses with the strict ShiftDispatch
verifier.

The launcher exports sft_pass1_evidence.json, train.log, and merge.log as available. The temporary
diagnostic checkpoints stay within the remote job. Local offline tests prove launcher wiring and
validation behavior only. A live smoke must pass before its evidence supports a pilot. The
repeated fixture cannot measure held-out gain.
