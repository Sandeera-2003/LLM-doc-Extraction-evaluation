"""Simple live tester: pick or upload ONE invoice, run the model, see predictions vs correct answers.

Run:  streamlit run tester.py
(This page DOES call the model - one request per click. The dashboard in app.py never does.)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.document_loader import load_pages
from src.evaluator import evaluate_case
from src.extractor import ExtractionResult, extract, interpret
from src.llm_client import make_client
from src.runner import load_config, read_jsonl
from src.schema import FIELDS

ROOT = Path(__file__).resolve().parent
CFG = load_config()

st.set_page_config(page_title="Invoice extraction tester", layout="wide")
st.title("Invoice extraction tester")
st.caption("Pick a dataset invoice or upload your own, run the model, and check each field against the correct answer.")


@st.cache_resource
def get_client(model_name: str):
    cfg = {**CFG, "model": {**CFG["model"], "name": model_name}}
    client = make_client(cfg)
    client.model = model_name  # the sidebar choice wins over any LLM_MODEL environment override
    return client


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
model_name = st.sidebar.text_input("Model", CFG["model"]["name"],
                                   help="Defaults to config.yaml. Final experiments must use the model in config.yaml.")
prompt_version = st.sidebar.radio("Prompt", list(CFG["prompts"]), index=1)
with st.sidebar.expander("Show prompt"):
    st.code((ROOT / CFG["prompts"][prompt_version]).read_text(encoding="utf-8"), language="text")
source = st.sidebar.radio("Invoice source", ["Dataset case", "Upload invoice", "Score pasted answer (no API)"])
paste = source.startswith("Score pasted")

# ------------------------------------------------------------------ choose the invoice
doc_path: Path | None = None
upload_bytes, upload_name = None, None
expected: dict | None = None
case: dict = {}
sel_key = ""

if source in ("Dataset case", "Score pasted answer (no API)"):
    split = st.sidebar.selectbox("Dataset", ["development", "evaluation"])
    if split == "evaluation":
        st.sidebar.warning("Evaluation cases must not be used to improve prompts. Use them to look, not to tune.")
    cases = read_jsonl(ROOT / CFG["datasets"][split])
    labels = {c["case_id"]: f"{c['case_id']}  -  {c['category']}" for c in cases}
    cid = st.sidebar.selectbox("Case", list(labels), format_func=labels.get)
    case = next(c for c in cases if c["case_id"] == cid)
    doc_path, expected, sel_key = ROOT / case["document"], case["expected"], f"{split}:{cid}"
    st.sidebar.caption(case["scenario"])
else:
    up = st.sidebar.file_uploader("PDF, PNG or JPG (1-2 pages)", type=["pdf", "png", "jpg", "jpeg"])
    if up is not None:
        upload_bytes, upload_name = up.getvalue(), up.name
        sel_key = f"upload:{up.name}:{len(upload_bytes)}"
    if st.sidebar.checkbox("I know the correct answers (score the result)"):
        st.sidebar.caption("Leave a box empty for null (field not on the invoice).")
        expected = {f: (st.sidebar.text_input(f, key=f"exp_{f}").strip() or None) for f in FIELDS}

if not sel_key:
    st.info("Upload an invoice in the sidebar to begin.")
    st.stop()

# ------------------------------------------------------------------ preview + run
left, right = st.columns([1, 1])
with left:
    st.subheader("Invoice")
    try:
        if doc_path is not None:
            pages = load_pages(doc_path)
        else:
            with tempfile.NamedTemporaryFile(suffix=Path(upload_name).suffix, delete=False) as tmp:
                tmp.write(upload_bytes)
            pages = load_pages(tmp.name)
        for p in pages:
            st.image(p.data, caption=f"page {p.index}", width="stretch")
    except Exception as exc:
        st.error(f"Could not open the document: {exc}")
        st.stop()

with right:
    st.subheader("Model result")
    pasted = st.text_area("Paste the model's JSON answer", height=180, key=f"paste_{sel_key}",
                          placeholder='{"invoice_number": "...", ...}') if paste else ""
    clicked = st.button("Score pasted answer" if paste else "Extract fields", type="primary")
    if clicked and paste:
        res = ExtractionResult(raw_text=pasted, model="pasted answer", latency_s=0.0, n_pages=len(pages))
        st.session_state["last"] = {"key": sel_key, "prompt": "-", "model": "pasted answer",
                                    "res": res, "interp": interpret(res.raw_text, None)}
    elif clicked:
        path = doc_path
        if path is None:
            tmp_path = Path(tempfile.gettempdir()) / f"upload_{abs(hash(sel_key))}{Path(upload_name).suffix}"
            tmp_path.write_bytes(upload_bytes)
            path = tmp_path
        prompt = (ROOT / CFG["prompts"][prompt_version]).read_text(encoding="utf-8")
        with st.spinner(f"Asking {model_name} (retries automatically if the model is busy)..."):
            try:
                res = extract(path, prompt, get_client(model_name), CFG["document"])
            except Exception as exc:  # e.g. missing API key
                st.error(str(exc))
                st.stop()
        st.session_state["last"] = {"key": sel_key, "prompt": prompt_version, "model": model_name,
                                    "res": res, "interp": interpret(res.raw_text, res.error)}

    last = st.session_state.get("last")
    if not last or last["key"] != sel_key:
        st.info("Paste the answer and press **Score pasted answer**." if paste else "Press **Extract fields** to run the model on this invoice.")
        st.stop()

    res, it = last["res"], last["interp"]
    st.caption(f"model `{last['model']}` | prompt `{last['prompt']}` | {res.latency_s:.1f}s | {res.n_pages} page(s)")
    if it["failed"]:
        st.error(f"No usable answer: {it['failure_reason']}. {res.error or ''}")
        if res.error and ("503" in res.error or "UNAVAILABLE" in res.error):
            st.info("The model is overloaded. Try again in a minute or pick another model in the sidebar.")
    else:
        if not it["schema_valid"]:
            st.warning("Output structure is invalid: " + "; ".join(it["schema_errors"]))
        pred = it["prediction"] or {}
        if expected is not None:
            rows, doc = evaluate_case({"case_id": "live", "category": case.get("category", ""), "expected": expected,
                                       "distractors": case.get("distractors", [])},
                                      {**it, "latency_s": res.latency_s})
            c1, c2, c3 = st.columns(3)
            c1.metric("Fields correct", f"{doc['fields_correct']} / {doc['fields_total']}")
            c2.metric("Exact match", "Yes" if doc["exact_match"] else "No")
            c3.metric("Schema valid", "Yes" if it["schema_valid"] else "No")
            df = pd.DataFrame(rows)[["field", "expected", "predicted", "correct", "outcome", "error_pattern"]]
            df["correct"] = df["correct"].map({True: "Yes", False: "No"})
            st.dataframe(df.style.apply(lambda r: ["background-color:#fde2e2;color:#111" if r["correct"] == "No"
                                                   else "background-color:#e3f4e3;color:#111" for _ in r], axis=1),
                         hide_index=True, height=420)
            st.caption("outcome: correct_value / correct_null / wrong_value / missed_value (returned null but a value exists) "
                       "/ unsupported_fill (invented a value where the answer is null)")
        else:
            st.dataframe(pd.DataFrame({"field": FIELDS, "predicted": [pred.get(f) for f in FIELDS]}), hide_index=True, height=420)
            st.caption("No correct answers given, so this is not scored. Compare the values with the invoice yourself, "
                       "or tick 'I know the correct answers' in the sidebar.")
    with st.expander("Raw model response"):
        st.code(res.raw_text or f"(no response) {res.error}", language="json")
