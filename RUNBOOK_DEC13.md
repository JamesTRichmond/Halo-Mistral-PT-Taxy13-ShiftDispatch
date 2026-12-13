# ShiftDispatch Runbook — Dec 13, cutoff 5:00 PM EST

The GRPO rollout (app ap-syjhCX1c) caps at 1:13 AM. Everything below assumes you wake at 1:15 AM.

## Step 1 — 1:15 AM: read the rollout terminal

Run in: the terminal that launched the rollout (leave it open)

- `GRPO_ROUND_COMPLETE output=/artifacts/grpo/round1` or a JSON line with "offline_dataset" → SUCCESS, go to Step 2.
- Timeout / traceback → paste it to BOTH chat sessions (this one and the GRPO session). The corpus stage is saved on the volume; a retry skips it. DO NOT relaunch before a session sees the error.
- Still running (no output yet) → it dies at the 1:13 AM cap; wait for the terminal, then treat as timeout.

## Step 2 — ~1:30 AM: launch the train stage

Run in: repo terminal (~/Halo-Mistral-PT-Taxy13-ShiftDispatch @ ft-mistral-shiftdispatch)

```bash
modal run competition/infra/modal_grpo_round.py --stage train
```

Then go back to bed. Train caps at 6 h (realistically 1-3 h). The train function prints the filter report (rlvr_filter_report.json) at its start — check the terminal when you wake.

## Step 3 — morning: the gate (NO held-out eval yet)

1. Paste the filter report + train log tail to BOTH sessions.
2. Gate checklist (all must pass before the held-out peek):
   - Filter report shows a healthy band across cases (GRPO session's 1-6/8 rule)
   - Dev score on the GRPO checkpoint is strong (GRPO session runs this)
   - Spot-check: IDs copied verbatim in dev answers, not invented
3. If any gate fails → iterate a second GRPO round with the sessions. Budget: one round max before ~1 PM.

## Step 4 — the peek (one shot, only after the gate)

The held-out eval is launched by the GRPO session's command (CLI, deliberate). Record the score. No reruns.

## Step 5 — submission (before 5:00 PM, aim for 3:00 PM)

1. Final code pushed to the PUBLIC fork (verify in incognito browser).
2. Writeup posted (HF Space or Lovable).
3. Nothing else running on Modal (`modal app list` should show zero ephemeral apps).

## Hard deadlines (working backwards from 5:00 PM)

- 3:00 PM — everything committed and posted
- ~1:00 PM — held-out peek launched (it takes ~40-80 min)
- Morning — gate passed, second GRPO round done if needed
- 1:30 AM — train stage running

## Invariants

- Never launch anything containing "heldout" without a session saying so.
- One candidate, one peek. Dev signals are free; the peek is not.
- If credits get low (check the Usage tab), tell a session before launching anything long.
