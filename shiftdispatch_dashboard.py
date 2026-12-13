#!/usr/bin/env python3
"""ShiftDispatch training dashboard. One file, one-click runs, plain-English scores.

Run it:
    pip install streamlit   # once
    streamlit run shiftdispatch_dashboard.py
Then open the URL it prints (usually http://localhost:8501).

NOTE: held-out evals are deliberately NOT here. They are the scarcest resource
(a limited peek budget). Run them only by deliberate CLI after a dev gate passes.
"""
import json
import subprocess
from pathlib import Path

import streamlit as st

REPO = Path.home() / "halo" / "Halo-Mistral-PT-Taxy13-ShiftDispatch"
OUT = Path.home() / "halo" / "output"

st.set_page_config(page_title="ShiftDispatch Trainer", layout="wide")
st.title("ShiftDispatch Trainer")
st.caption("One button = one GPU run on Modal. Held-out evals are CLI-only (deliberate).")


def run_modal(script, out_name):
    out = OUT / out_name
    cmd = ["modal", "run", script, "--output-dir", str(out)]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr, out


# ---------- buttons ----------
c1, c2 = st.columns(2)
with c1:
    confirmed = st.checkbox("Confirm: I am ready to spend an H200 dev run", key="train_confirm")
    if st.button("TRAIN (SFT, dev only)", type="primary", use_container_width=True, disabled=not confirmed):
        with st.spinner("Training on H200... this takes a while. Watch the log expand below."):
            rc, log, out = run_modal(
                "competition/infra/modal_sft_train_and_eval.py",
                f"sft-run-{int(__import__('time').time())}",
            )
        st.session_state["last_log"] = log
        st.session_state["last_rc"] = rc
        st.rerun()
with c2:
    if st.button("REFRESH", use_container_width=True):
        st.rerun()

if "last_rc" in st.session_state:
    if st.session_state["last_rc"] == 0:
        st.success("Done")
    else:
        st.error("Failed, see log")
    with st.expander("Run log (tail)"):
        st.code(st.session_state["last_log"][-4000:])

# ---------- runs table ----------
st.header("Runs")
runs = sorted(OUT.glob("sft-run-*")) + sorted(OUT.glob("eval-heldout-*.json"))
if not runs:
    st.info("No runs yet. Hit TRAIN.")
for r in runs:
    label = r.name
    if r.is_dir():
        summary = r / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            rate = s.get("strict_success_rate", 0)
            st.metric(label, f"{rate:.1%}", f"{s.get('strict_successes')}/{s.get('completions')} strict")
        else:
            st.write(f"- {label} (no summary yet)")
    else:
        s = json.loads(r.read_text())
        summ = s.get("summary", {})
        rate = summ.get("strict_success_rate", 0)
        st.metric(label, f"{rate:.1%}", f"{summ.get('strict_successes')}/{summ.get('completions')} strict, run {s.get('sft_run_id','')[:13]}")

# ---------- latest detail ----------
st.header("Latest SFT detail")
sft_runs = sorted(OUT.glob("sft-run-*"), key=lambda p: p.stat().st_mtime)
if sft_runs:
    latest = sft_runs[-1]
    st.write(f"Latest: `{latest.name}`")
    rep = latest / "dev_eval_report.json"
    if rep.exists():
        d = json.loads(rep.read_text())
        fam = d.get("per_constraint_family", {})
        cols = st.columns(len(fam) or 1)
        for col, (k, v) in zip(cols, fam.items()):
            col.metric(k, f"{v.get('strict_success_rate', 0):.0%}", f"{v.get('successes')}/{v.get('completions')}")
    scores = latest / "scores.jsonl"
    if scores.exists():
        fails = [json.loads(l) for l in scores.read_text().splitlines() if l.strip()]
        fails = [f for f in fails if not f.get("success")]
        st.subheader(f"Failing cases: {len(fails)}")
        seen = set()
        for f in fails:
            cid = f.get("case_id")
            if cid in seen:
                continue
            seen.add(cid)
            with st.expander(f"{cid} ({f.get('stage')})"):
                st.write("errors:", f.get("errors"))
                st.write("model said:", f.get("parsed_response", {}).get("decision"),
                         [b.get("constraint_family") for b in f.get("parsed_response", {}).get("blockers", [])])
else:
    st.info("Nothing to show yet.")
