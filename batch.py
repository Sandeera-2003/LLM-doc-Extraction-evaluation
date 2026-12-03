"""Batch page: run ONE prompt on ALL invoices of a dataset split, then inspect the scores.

Run:  python -m streamlit run batch.py
This page calls the model (one request per invoice that is not already saved).
Runs are saved under results/<run id>/ and can be resumed; the dashboard (app.py) reads the same files.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.document_loader import load_pages
from src.runner import ROOT, load_config, next_run_id, read_jsonl, run_experiment

CFG = load_config()
RESULTS = ROOT / CFG["results_dir"]

st.set_page_config(page_title="Run invoice experiment", layout="wide")
st.title("Run the model on all invoices")
st.caption("Choose a dataset and a prompt, press Run. Finished invoices are kept, so you can stop and resume later.")


def pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.1f}%"


def existing_runs(split: str, prompt: str) -> list[str]:
    out = []
    for d in sorted(RESULTS.glob("run_*")):
        f = d / "run_config.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))
            if c["split"] == split and c["prompt_version"] == prompt and not c.get("mock"):
                out.append(d.name)
    return out


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Experiment")
split = st.sidebar.selectbox("Dataset", ["development", "evaluation"],
                             help="development = the 10 practice invoices; evaluation = the 60 final test invoices")
prompt = st.sidebar.radio("Prompt", list(CFG["prompts"]))
if split == "evaluation":
    st.sidebar.warning("Final evaluation: prompts must be frozen first (`python -m src.runner freeze`) "
                       "and must not be changed afterwards.")
runs = existing_runs(split, prompt)
run_id = st.sidebar.text_input("Run ID", runs[0] if runs else next_run_id(RESULTS),
                               help="Re-using an existing ID resumes that run. A new ID starts a fresh run.")
retry = st.sidebar.checkbox("Retry invoices that had errors", value=True)
limit = st.sidebar.number_input("Only the first N invoices (0 = all)", min_value=0, value=0, step=1)
st.sidebar.caption(f"Model: **{CFG['model']['name']}** ({CFG['model']['provider']}). Free tier ~20 requests/day: "
                   "if the quota runs out the run stops cleanly and can be resumed later.")

# ------------------------------------------------------------------ run
cases = read_jsonl(ROOT / CFG["datasets"][split])
run_dir = RESULTS / run_id
saved = {json.loads(l)["case_id"]: json.loads(l) for l in (run_dir / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines()
         if l.strip()} if (run_dir / "raw_responses.jsonl").exists() else {}
n_total = min(limit, len(cases)) if limit else len(cases)
n_ok = sum(1 for c in cases[:n_total] if c["case_id"] in saved and not saved[c["case_id"]].get("error"))
st.info(f"**{run_id}** | {split} | `{prompt}` prompt | {n_total} invoices | already saved without error: {n_ok} | "
        f"requests needed now: {n_total - n_ok if retry else n_total - len([c for c in cases[:n_total] if c['case_id'] in saved])}")

if st.button("Run / resume", type="primary"):
    bar = st.progress(0.0, text="Starting...")
    log, lines = st.empty(), []

    def on_progress(i, total, case_id, status, secs):
        bar.progress(i / total, text=f"{i}/{total}  {case_id}")
        lines.append(f"{case_id}  {status}  {secs:.1f}s")
        log.code("\n".join(lines[-12:]), language="text")

    try:
        run_experiment(split, prompt, run_id, int(limit) or None, mock=False, retry_failed=retry, progress=on_progress)
        bar.progress(1.0, text="Finished")
    except SystemExit as exc:  # e.g. prompts not frozen
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Run failed: {exc}")
    if not lines:
        rc = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8")) if (run_dir / "run_config.json").exists() else {}
        if rc.get("stopped_early") == "daily_quota":
            m = re.search(r"retry in ([0-9hms.]+)", rc.get("stop_message") or "")
            st.error("No invoice could be run: the daily API quota is still used up "
                     f"(free tier ~20 requests/day per model). {('Google says to retry in about ' + m.group(1).rstrip('.')) if m else 'Try again after it resets.'} "
                     "Your saved results are safe; press Run / resume again then.")
        else:
            st.warning("Nothing was run: everything is already saved, or the first request failed.")

# ------------------------------------------------------------------ results
if not (run_dir / "field_results.csv").exists():
    st.stop()

cfg_run = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["overall"]
field_df = pd.read_csv(run_dir / "field_results.csv", dtype=str, keep_default_na=False)
field_df["correct"] = field_df["correct"] == "True"
doc_df = pd.read_csv(run_dir / "document_results.csv", keep_default_na=False)
for c in ("failed", "exact_match", "schema_valid"):
    doc_df[c] = doc_df[c].astype(str) == "True"

st.header(f"Results: {run_id}")
st.caption(f"model `{cfg_run['model']}` | prompt `{cfg_run['prompt_version']}` | {cfg_run['split']}")
if cfg_run.get("stopped_early") == "daily_quota":
    st.warning("This run stopped early because the daily API quota ran out. Press **Run / resume** again after it resets; "
               "invoices not yet run are scored as failed (not_run) until then.")
not_run = int((doc_df["failure_reason"] == "not_run").sum())
c = st.columns(5)
c[0].metric("Field accuracy", pct(summary["field_accuracy"]))
c[1].metric("Exact match (all 10 fields)", pct(summary["exact_match_rate"]))
c[2].metric("Schema valid", pct(summary["schema_valid_rate"]))
c[3].metric("Failed invoices", f"{summary['documents_failed']} / {summary['documents']}")
c[4].metric("Mean latency", "n/a" if summary["latency_mean_s"] is None else f"{summary['latency_mean_s']:.1f}s")
c = st.columns(4)
c[0].metric("Precision", pct(summary["precision"]))
c[1].metric("Recall", pct(summary["recall"]))
c[2].metric("Unsupported-fill rate", pct(summary["unsupported_fill_rate"]), help="Invented a value where the answer is null")
c[3].metric("Correct null handling", pct(summary["null_handling_accuracy"]))
if not_run:
    st.caption(f"{not_run} invoice(s) not run yet; they count as failed in these numbers.")

st.subheader("Invoices")
show = doc_df[["case_id", "category", "fields_correct", "exact_match", "schema_valid", "failure_reason", "latency_s"]].copy()
show["exact_match"] = show["exact_match"].map({True: "Yes", False: "No"})
show["schema_valid"] = show["schema_valid"].map({True: "Yes", False: "No"})
st.dataframe(show.style.apply(lambda r: ["background-color:#fde2e2;color:#111" if r["exact_match"] == "No" else
                                         "background-color:#e3f4e3;color:#111" for _ in r], axis=1), hide_index=True)
st.download_button("Download field results (CSV)", field_df.to_csv(index=False).encode(), f"{run_id}_field_results.csv", "text/csv")

wrong = field_df[~field_df["correct"] & (field_df["outcome"] != "failed_document")]
if not wrong.empty:
    st.subheader("Every wrong field")
    st.dataframe(wrong[["case_id", "category", "field", "expected", "predicted", "outcome", "error_pattern"]], hide_index=True)

st.subheader("Look at one invoice")
cid = st.selectbox("Invoice", doc_df["case_id"].tolist())
case = next(x for x in cases if x["case_id"] == cid)
left, right = st.columns(2)
with left:
    for p in load_pages(ROOT / case["document"]):
        st.image(p.data, caption=f"{cid} page {p.index}", width="stretch")
with right:
    st.caption(case["scenario"])
    d = field_df[field_df["case_id"] == cid][["field", "expected", "predicted", "correct", "outcome", "error_pattern"]].copy()
    d["correct"] = d["correct"].map({True: "Yes", False: "No"})
    st.dataframe(d.style.apply(lambda r: ["background-color:#fde2e2;color:#111" if r["correct"] == "No" else
                                          "background-color:#e3f4e3;color:#111" for _ in r], axis=1), hide_index=True, height=420)
    raw = saved.get(cid, {})
    with st.expander("Raw model response"):
        st.code(raw.get("raw_text") or f"(no response) {raw.get('error')}", language="json")
