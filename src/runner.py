"""Run a whole experiment and score it.  CLI:

  python -m src.runner check                                   # one image request to confirm API access
  python -m src.runner extract PATH --prompt baseline          # one invoice, prints the JSON
  python -m src.runner run --split development --prompt baseline
  python -m src.runner freeze                                  # record prompt hashes before final evaluation
  python -m src.runner rescore --run-dir results/run_001       # re-score saved responses, NO LLM call
Add --mock to any command to use the offline simulator (pipeline testing only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from .evaluator import evaluate
from .extractor import extract, interpret
from .llm_client import make_client
from .metrics import pattern_counts, per_category, per_field, summarize

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- helpers
def load_config(path: Path | None = None) -> dict:
    return yaml.safe_load((path or ROOT / "config.yaml").read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def retry_write(path: Path, write, tries: int = 6) -> None:
    """Windows refuses to overwrite a file that another program has open (Excel, editor preview, sync tools).
    Retry briefly; if it still fails, say what to do. The raw responses are never affected."""
    for i in range(tries):
        try:
            write()
            return
        except PermissionError:
            if i == tries - 1:
                raise PermissionError(
                    f"Cannot write {path.name}: another program has it open (Excel, a VS Code preview tab, OneDrive...). "
                    "Close it and press Run / resume again. Your saved model responses are safe.") from None
            time.sleep(1.5)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def next_run_id(results_dir: Path) -> str:
    nums = [int(p.name.split("_")[1]) for p in results_dir.glob("run_*") if p.name.split("_")[1].isdigit()]
    return f"run_{(max(nums) + 1 if nums else 1):03d}"


# ----------------------------------------------------------------- freezing
def freeze_prompts(cfg: dict) -> dict:
    hashes = {name: sha256(ROOT / p) for name, p in cfg["prompts"].items()}
    out = {"frozen_at": now(), "sha256": hashes}
    (ROOT / "prompts" / "frozen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def check_frozen(cfg: dict, prompt_version: str) -> None:
    f = ROOT / "prompts" / "frozen.json"
    if not f.exists():
        raise SystemExit("Prompts are not frozen. Run `python -m src.runner freeze` first "
                         "(or pass --allow-unfrozen).")
    frozen = json.loads(f.read_text())["sha256"]
    if frozen.get(prompt_version) != sha256(ROOT / cfg["prompts"][prompt_version]):
        raise SystemExit(f"Prompt '{prompt_version}' changed after freezing. Final evaluation must use frozen prompts.")


# ----------------------------------------------------------------- scoring (no LLM)
def score_run(run_dir: Path, cases: list[dict]) -> dict:
    """Re-parse saved raw responses, evaluate against verified answers, write CSV/JSON outputs."""
    raw = read_jsonl(run_dir / "raw_responses.jsonl")
    results, predictions = {}, []
    for r in raw:
        interp = interpret(r.get("raw_text"), r.get("error"))
        interp["latency_s"] = r.get("latency_s")
        results[r["case_id"]] = interp
        predictions.append({"case_id": r["case_id"], **{k: interp[k] for k in
                            ("prediction", "schema_valid", "schema_errors", "failed", "failure_reason")}})
    retry_write(run_dir / "predictions.jsonl", lambda: write_jsonl(run_dir / "predictions.jsonl", predictions))

    field_df, doc_df = evaluate(cases, results)
    retry_write(run_dir / "field_results.csv", lambda: field_df.to_csv(run_dir / "field_results.csv", index=False))
    retry_write(run_dir / "document_results.csv", lambda: doc_df.to_csv(run_dir / "document_results.csv", index=False))
    summary = {
        "overall": summarize(field_df, doc_df),
        "per_field": per_field(field_df).to_dict("records"),
        "per_category": per_category(field_df, doc_df).to_dict("records"),
        "error_patterns": pattern_counts(field_df).to_dict("records"),
    }
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        summary["run"] = {k: json.loads(cfg_path.read_text()).get(k)
                          for k in ("run_id", "split", "prompt_version", "model", "mock")}
    retry_write(run_dir / "summary.json",
                lambda: (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8"))
    return summary


# ----------------------------------------------------------------- experiment
def run_experiment(split: str, prompt_version: str, run_id: str | None = None, limit: int | None = None,
                   mock: bool = False, retry_failed: bool = False, allow_unfrozen: bool = False,
                   config_path: Path | None = None, progress=None) -> Path:
    """`progress(i, total, case_id, status, seconds)` is called after each document (used by the batch page)."""
    cfg = load_config(config_path)
    if split == "evaluation" and not mock and not allow_unfrozen:
        check_frozen(cfg, prompt_version)
    cases_path = ROOT / cfg["datasets"][split]
    cases = read_jsonl(cases_path)
    if limit:
        cases = cases[:limit]
    prompt_path = ROOT / cfg["prompts"][prompt_version]
    prompt = prompt_path.read_text(encoding="utf-8")
    client = make_client(cfg, mock=mock)

    results_dir = ROOT / cfg["results_dir"]
    results_dir.mkdir(exist_ok=True)
    run_id = run_id or next_run_id(results_dir)
    run_dir = results_dir / run_id
    run_dir.mkdir(exist_ok=True)

    raw_path = run_dir / "raw_responses.jsonl"
    existing = read_jsonl(raw_path)
    if retry_failed:
        existing = [r for r in existing if not r.get("error")]
    done = {r["case_id"] for r in existing}
    write_jsonl(raw_path, existing)

    cfg_file = run_dir / "run_config.json"
    started = json.loads(cfg_file.read_text())["started_at"] if cfg_file.exists() else now()
    run_config = {
        "run_id": run_id, "split": split, "prompt_version": prompt_version, "prompt_file": str(prompt_path.relative_to(ROOT)),
        "prompt_sha256": sha256(prompt_path), "model": client.model, "mock": mock, "settings": cfg["model"],
        "document": cfg["document"], "cases_file": cfg["datasets"][split], "cases_sha256": sha256(cases_path),
        "n_cases": len(cases), "started_at": started, "finished_at": None,
    }
    cfg_file.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    todo = [c for c in cases if c["case_id"] not in done]
    stopped, stop_message = None, None
    print(f"{run_id}: {len(todo)} to run, {len(done)} already saved ({'MOCK' if mock else client.model})")
    with raw_path.open("a", encoding="utf-8") as fh:
        for i, case in enumerate(todo, 1):
            ctx = {"case_id": case["case_id"], "expected": case["expected"], "prompt_version": prompt_version}
            res = extract(ROOT / case["document"], prompt, client, cfg["document"], context=ctx if mock else None)
            if res.error_type == "DailyQuotaExceeded":
                stopped = "daily_quota"
                stop_message = res.error
                print(f"  STOPPED at {case['case_id']}: daily API quota used up. Nothing was saved for this document.")
                print("  Re-run the SAME command (same --run-id) after the quota resets; finished documents are kept.")
                break
            rec = {"case_id": case["case_id"], "run_id": run_id, "model": res.model or client.model,
                   "prompt_version": prompt_version, "raw_text": res.raw_text, "error": res.error,
                   "error_type": res.error_type, "latency_s": round(res.latency_s, 3), "usage": res.usage,
                   "n_pages": res.n_pages, "timestamp": now()}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            status = "ERROR " + (res.error_type or "") if res.error else "ok"
            print(f"  [{i}/{len(todo)}] {case['case_id']} {status} {res.latency_s:.1f}s")
            if progress:
                progress(i, len(todo), case["case_id"], status, res.latency_s)

    run_config["finished_at"] = None if stopped else now()
    run_config["stopped_early"] = stopped
    run_config["stop_message"] = (stop_message or "")[:600] or None
    run_config["temperature_dropped"] = bool(getattr(client, "temperature_dropped", False))
    cfg_file.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    summary = score_run(run_dir, cases)
    o = summary["overall"]
    print(f"{'STOPPED EARLY (quota)' if stopped else 'done'}: field_accuracy={o['field_accuracy']:.3f} exact_match={o['exact_match_rate']:.3f} "
          f"failures={o['documents_failed']}  -> {run_dir}")
    return run_dir


def rescore(run_dir: Path) -> dict:
    rc = json.loads((run_dir / "run_config.json").read_text())
    cases = read_jsonl(ROOT / rc["cases_file"])
    return score_run(run_dir, cases)


# ----------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m src.runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").add_argument("--mock", action="store_true")
    p = sub.add_parser("extract"); p.add_argument("path"); p.add_argument("--prompt", default="baseline"); p.add_argument("--mock", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--split", choices=["development", "evaluation"], required=True)
    p.add_argument("--prompt", choices=["baseline", "improved"], required=True)
    p.add_argument("--run-id"); p.add_argument("--limit", type=int)
    p.add_argument("--mock", action="store_true"); p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--allow-unfrozen", action="store_true")
    sub.add_parser("freeze")
    p = sub.add_parser("rescore"); p.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    cfg = load_config()

    if a.cmd == "check":
        from PIL import Image, ImageDraw
        from .document_loader import load_pages
        tmp = ROOT / "results" / "_check.png"
        tmp.parent.mkdir(exist_ok=True)
        im = Image.new("RGB", (600, 200), "white")
        ImageDraw.Draw(im).text((20, 80), "Invoice No: INV-001   Total: 11300.00", fill="black")
        im.save(tmp)
        client = make_client(cfg, mock=a.mock)
        r = client.complete("Read the text in the image and reply with it.", load_pages(tmp),
                            {"expected": {}, "case_id": "check"})
        print("model:", r.model, "| error:", r.error, "| latency: %.2fs" % r.latency_s)
        print("reply:", r.text)
        tmp.unlink(missing_ok=True)
        sys.exit(1 if r.error else 0)
    elif a.cmd == "extract":
        prompt = (ROOT / cfg["prompts"][a.prompt]).read_text(encoding="utf-8")
        res = extract(a.path, prompt, make_client(cfg, mock=a.mock), cfg["document"])
        print(json.dumps(interpret(res.raw_text, res.error), indent=2))
        print("raw:", res.raw_text, "| error:", res.error, "| %.1fs" % res.latency_s)
    elif a.cmd == "run":
        run_experiment(a.split, a.prompt, a.run_id, a.limit, a.mock, a.retry_failed, a.allow_unfrozen)
    elif a.cmd == "freeze":
        print(json.dumps(freeze_prompts(cfg), indent=2))
    elif a.cmd == "rescore":
        s = rescore(Path(a.run_dir))
        print(json.dumps(s["overall"], indent=2))


if __name__ == "__main__":
    main()
