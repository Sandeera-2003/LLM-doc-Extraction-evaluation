"""Streamlit dashboard. Reads SAVED results only; changing a filter never calls the LLM.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.document_loader import load_pages
from src.metrics import pattern_counts, per_category, per_field, summarize
from src.schema import FIELDS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Invoice Extraction Evaluation", layout="wide")


# ------------------------------------------------------------------ loading (cached, file-based)
@st.cache_data(show_spinner=False)
def load_run(run_dir: str, mtime: float) -> dict:
    d = Path(run_dir)
    cfg = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    field_df = pd.read_csv(d / "field_results.csv", dtype=str, keep_default_na=False).replace({"": None})
    field_df["correct"] = field_df["correct"] == "True"
    doc_df = pd.read_csv(d / "document_results.csv", keep_default_na=False).replace({"": None})
    for c in ("failed", "schema_valid", "exact_match"):
        doc_df[c] = doc_df[c].astype(str) == "True"
    doc_df["latency_s"] = pd.to_numeric(doc_df["latency_s"], errors="coerce")
    # re-attach NaN for null-like columns used by metrics
    field_df["expected_norm"] = field_df["expected_norm"].where(field_df["expected_norm"].notna(), None)
    raw = {}
    rp = d / "raw_responses.jsonl"
    if rp.exists():
        for line in rp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                raw[r["case_id"]] = r
    cases = {}
    cp = ROOT / cfg["cases_file"]
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                cases[c["case_id"]] = c
    return {"cfg": cfg, "field": field_df, "doc": doc_df, "raw": raw, "cases": cases}


def discover_runs() -> dict[str, dict]:
    runs = {}
    for d in sorted(RESULTS.glob("*")):
        if (d / "run_config.json").exists() and (d / "field_results.csv").exists():
            runs[d.name] = load_run(str(d), (d / "field_results.csv").stat().st_mtime)
    return runs


def pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.1f}%"


def csv_button(df: pd.DataFrame, label: str, name: str, key: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv", key=key)


def filtered(run: dict, categories: list[str], failed_only: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, d = run["field"], run["doc"]
    if categories:
        f, d = f[f["category"].isin(categories)], d[d["category"].isin(categories)]
    if failed_only:
        ids = set(d.loc[d["failed"], "case_id"])
        f, d = f[f["case_id"].isin(ids)], d[d["case_id"].isin(ids)]
    return f, d


def metrics_row(label: str, f: pd.DataFrame, d: pd.DataFrame) -> dict:
    if d.empty:
        return {"run": label}
    s = summarize(f, d)
    return {"run": label, "documents": s["documents"], "failed": s["documents_failed"],
            "field_accuracy": s["field_accuracy"], "exact_match": s["exact_match_rate"],
            "precision": s["precision"], "recall": s["recall"], "f1": s["f1"],
            "schema_valid": s["schema_valid_rate"], "unsupported_fill": s["unsupported_fill_rate"],
            "null_handling": s["null_handling_accuracy"], "latency_mean_s": s["latency_mean_s"],
            "latency_p95_s": s["latency_p95_s"]}


def color_scale(v):
    if v is None or pd.isna(v):
        return ""
    g = int(255 - 140 * (1 - v))  # low = red-ish, high = white/green-ish
    return f"background-color: rgb({255 if v < 0.9 else 200}, {g}, {g if v < 0.9 else 220}); color: #111"


# ------------------------------------------------------------------ sidebar
runs = discover_runs()
st.sidebar.title("Invoice extraction evaluation")
if not runs:
    st.title("LLM Evaluation Framework for Invoice Information Extraction")
    st.info("No saved runs yet. Create one with:\n\n"
            "`python -m src.runner run --split development --prompt baseline`\n\n"
            "then reload this page.")
    st.stop()

splits = sorted({r["cfg"]["split"] for r in runs.values()})
sel_split = st.sidebar.multiselect("Dataset split", splits, default=["evaluation"] if "evaluation" in splits else splits)
versions = sorted({r["cfg"]["prompt_version"] for r in runs.values()})
sel_versions = st.sidebar.multiselect("Prompt version", versions, default=versions)
avail = [k for k, r in runs.items() if r["cfg"]["split"] in sel_split and r["cfg"]["prompt_version"] in sel_versions]
sel_runs = st.sidebar.multiselect("Runs", avail, default=avail)
all_cats = sorted({c for r in runs.values() for c in r["doc"]["category"].unique()})
sel_cats = st.sidebar.multiselect("Category (empty = all)", all_cats)
failed_only = st.sidebar.checkbox("Failed documents only")
view = st.sidebar.radio("View", ["Overview", "Field / category analysis", "Case explorer", "Experiment comparison"])
st.sidebar.caption("All views read saved results; filters never send model requests.")

st.title("LLM Evaluation Framework for Invoice Information Extraction")
if any(runs[k]["cfg"].get("mock") for k in sel_runs):
    st.warning("Some selected runs come from the offline MOCK simulator (pipeline testing). "
               "Their scores say nothing about a real model.")
if not sel_runs:
    st.info("Select at least one run in the sidebar.")
    st.stop()


def run_label(k: str) -> str:
    c = runs[k]["cfg"]
    return f"{k} ({c['prompt_version']}, {c['split']}, {c['model']})"


# ------------------------------------------------------------------ views
if view == "Overview":
    st.header("Overview")
    rows = [metrics_row(k, *filtered(runs[k], sel_cats, failed_only)) for k in sel_runs]
    table = pd.DataFrame(rows)
    pick = st.selectbox("Run for headline numbers", sel_runs, format_func=run_label)
    f, d = filtered(runs[pick], sel_cats, failed_only)
    if d.empty:
        st.info("No documents match the current filters.")
    else:
        s = summarize(f, d)
        c = st.columns(4)
        c[0].metric("Field accuracy", pct(s["field_accuracy"]))
        c[1].metric("Document exact match", pct(s["exact_match_rate"]))
        c[2].metric("Schema-valid rate", pct(s["schema_valid_rate"]))
        c[3].metric("Documents attempted / failed", f"{s['documents']} / {s['documents_failed']}")
        c = st.columns(4)
        c[0].metric("Precision", pct(s["precision"]))
        c[1].metric("Recall", pct(s["recall"]))
        c[2].metric("F1", pct(s["f1"]))
        c[3].metric("Unsupported-fill rate", pct(s["unsupported_fill_rate"]))
        c = st.columns(4)
        c[0].metric("Correct null handling", pct(s["null_handling_accuracy"]))
        c[1].metric("Mean latency", "n/a" if s["latency_mean_s"] is None else f"{s['latency_mean_s']:.2f}s")
        c[2].metric("Median latency", "n/a" if s["latency_median_s"] is None else f"{s['latency_median_s']:.2f}s")
        c[3].metric("p95 latency", "n/a" if s["latency_p95_s"] is None else f"{s['latency_p95_s']:.2f}s")
        if s["failure_reasons"]:
            st.subheader("Failure reasons (strict scoring: zero correct fields)")
            st.dataframe(pd.DataFrame(list(s["failure_reasons"].items()), columns=["reason", "documents"]), hide_index=True)
    st.subheader("All selected runs")
    st.dataframe(table.style.format({c: "{:.1%}" for c in ["field_accuracy", "exact_match", "precision", "recall", "f1",
                                                           "schema_valid", "unsupported_fill", "null_handling"]
                                     if c in table.columns} | {c: "{:.2f}" for c in ["latency_mean_s", "latency_p95_s"] if c in table.columns},
                                    na_rep="n/a"), hide_index=True)
    csv_button(table, "Download run summary (CSV)", "run_summary.csv", "dl_overview")

elif view == "Field / category analysis":
    st.header("Field and category analysis")
    pick = st.selectbox("Run", sel_runs, format_func=run_label)
    f, d = filtered(runs[pick], sel_cats, failed_only)
    if d.empty:
        st.info("No documents match the current filters.")
        st.stop()
    pf, pc = per_field(f), per_category(f, d)
    st.subheader("Accuracy by field")
    st.bar_chart(pf.set_index("field")["accuracy"], horizontal=True)
    st.dataframe(pf, hide_index=True)
    csv_button(pf, "Download per-field metrics", f"{pick}_per_field.csv", "dl_pf")
    st.subheader("Accuracy by document category")
    st.bar_chart(pc.set_index("category")["field_accuracy"], horizontal=True)
    st.dataframe(pc, hide_index=True)
    csv_button(pc, "Download per-category metrics", f"{pick}_per_category.csv", "dl_pc")
    st.subheader("Category x field accuracy")
    pivot = f.groupby(["category", "field"])["correct"].mean().unstack("field").reindex(columns=FIELDS)
    st.dataframe(pivot.style.map(color_scale).format("{:.0%}", na_rep=""))
    st.subheader("Error patterns")
    pat = pattern_counts(f)
    st.dataframe(pat, hide_index=True)
    if not pat.empty:
        chosen = st.selectbox("Show cases for pattern", pat["error_pattern"].tolist())
        ex = f[f["error_pattern"] == chosen][["case_id", "category", "field", "expected", "predicted", "outcome"]]
        st.dataframe(ex, hide_index=True)
        csv_button(ex, "Download these cases", f"{pick}_{chosen}.csv", "dl_pat")
    st.download_button("Download all field results (CSV)", f.to_csv(index=False).encode(), f"{pick}_field_results.csv",
                       "text/csv", key="dl_ff")

elif view == "Case explorer":
    st.header("Case explorer")
    pick = st.selectbox("Run", sel_runs, format_func=run_label)
    run = runs[pick]
    f, d = filtered(run, sel_cats, failed_only)
    if d.empty:
        st.info("No documents match the current filters.")
        st.stop()
    only_wrong = st.checkbox("Only documents with at least one wrong field")
    if only_wrong:
        d = d[d["fields_correct"].astype(int) < d["fields_total"].astype(int)]
    ids = d["case_id"].tolist()
    if not ids:
        st.info("No documents match.")
        st.stop()
    cid = st.selectbox("Case", ids)
    case, doc, rawr = run["cases"].get(cid, {}), d[d["case_id"] == cid].iloc[0], run["raw"].get(cid, {})
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Document")
        path = ROOT / case.get("document", "")
        if path.is_file():
            for p in load_pages(path):
                st.image(p.data, caption=f"{cid} page {p.index}", width="stretch")
        else:
            st.warning("Document file not found.")
    with right:
        st.subheader(f"{cid}  -  {doc['category']}")
        st.caption(case.get("scenario", ""))
        st.write(f"**Fields correct:** {doc['fields_correct']}/{doc['fields_total']}  |  "
                 f"**Exact match:** {doc['exact_match']}  |  **Schema valid:** {doc['schema_valid']}  |  "
                 f"**Latency:** {doc['latency_s']}")
        if doc["failed"]:
            st.error(f"Failed document: {doc['failure_reason']}  {rawr.get('error') or ''}")
        cmp_df = f[f["case_id"] == cid][["field", "expected", "predicted", "correct", "outcome", "error_pattern"]].copy()
        cmp_df["correct"] = cmp_df["correct"].map({True: "Yes", False: "No"})

        def hi(row):
            bad = row["correct"] == "No"
            return ["background-color: #fde2e2; color:#111" if bad else "" for _ in row]

        st.dataframe(cmp_df.style.apply(hi, axis=1), hide_index=True, height=420)
        if case.get("notes"):
            st.caption(f"Notes: {case['notes']}")
        with st.expander("Raw model response"):
            st.code(rawr.get("raw_text") or f"(no response) {rawr.get('error')}", language="json")

else:  # Experiment comparison
    st.header("Experiment comparison: baseline vs improved")
    all_keys = list(runs)
    base_default = next((k for k in all_keys if runs[k]["cfg"]["prompt_version"] == "baseline" and runs[k]["cfg"]["split"] == "evaluation"), all_keys[0])
    imp_default = next((k for k in all_keys if runs[k]["cfg"]["prompt_version"] == "improved" and runs[k]["cfg"]["split"] == "evaluation"), all_keys[-1])
    c1, c2 = st.columns(2)
    a = c1.selectbox("Baseline run", all_keys, index=all_keys.index(base_default), format_func=run_label)
    b = c2.selectbox("Improved run", all_keys, index=all_keys.index(imp_default), format_func=run_label)
    if runs[a]["cfg"]["cases_file"] != runs[b]["cfg"]["cases_file"]:
        st.warning("These runs use different datasets; the comparison is not like-for-like.")
    (fa, da), (fb, db) = filtered(runs[a], sel_cats, failed_only), filtered(runs[b], sel_cats, failed_only)
    if da.empty or db.empty:
        st.info("No documents match the current filters.")
        st.stop()
    ma, mb = metrics_row("baseline", fa, da), metrics_row("improved", fb, db)
    keys = ["field_accuracy", "exact_match", "precision", "recall", "f1", "schema_valid", "unsupported_fill",
            "null_handling", "failed", "latency_mean_s"]
    comp = pd.DataFrame({"metric": keys, "baseline": [ma[k] for k in keys], "improved": [mb[k] for k in keys]})
    comp["change"] = comp["improved"] - comp["baseline"]
    st.dataframe(comp, hide_index=True)
    csv_button(comp, "Download comparison (CSV)", "experiment_comparison.csv", "dl_cmp")
    st.subheader("Accuracy by field")
    pfa, pfb = per_field(fa).set_index("field")["accuracy"], per_field(fb).set_index("field")["accuracy"]
    st.bar_chart(pd.DataFrame({"baseline": pfa, "improved": pfb}), stack=False)
    st.subheader("Accuracy by category")
    pca, pcb = per_category(fa, da).set_index("category")["field_accuracy"], per_category(fb, db).set_index("category")["field_accuracy"]
    cat_df = pd.DataFrame({"baseline": pca, "improved": pcb})
    cat_df["change"] = cat_df["improved"] - cat_df["baseline"]
    st.bar_chart(cat_df[["baseline", "improved"]], stack=False)
    st.dataframe(cat_df.reset_index(), hide_index=True)
    st.subheader("Documents that changed")
    m = da.merge(db, on="case_id", suffixes=("_base", "_imp"))[["case_id", "category_base", "fields_correct_base", "fields_correct_imp", "exact_match_base", "exact_match_imp"]]
    m["fields_correct_base"] = m["fields_correct_base"].astype(int)
    m["fields_correct_imp"] = m["fields_correct_imp"].astype(int)
    m["delta_fields"] = m["fields_correct_imp"] - m["fields_correct_base"]
    changed = m[m["delta_fields"] != 0].sort_values("delta_fields")
    st.caption(f"Improved: {(changed['delta_fields'] > 0).sum()} documents | Regressed: {(changed['delta_fields'] < 0).sum()} | "
               f"Unchanged: {(m['delta_fields'] == 0).sum()}")
    st.dataframe(changed, hide_index=True)
    csv_button(changed, "Download changed documents", "changed_documents.csv", "dl_chg")
