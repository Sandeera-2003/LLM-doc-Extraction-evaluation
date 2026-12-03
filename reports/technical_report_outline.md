# Technical report outline (fill in after the real runs)

1. **Business problem** - cost of wrong invoice data (wrong total = wrong payment; guessed due date = missed deadline; PO taken as invoice number = duplicate-payment checks fail).
2. **Objectives and scope** - 10 fields, English invoices, PDF/PNG/JPG, 1-2 pages, one model, baseline vs improved prompt.
3. **Framework design** - extractor -> saved raw response -> re-parse -> evaluator -> metrics -> dashboard; evaluator is independent of the LLM (rescore without API calls).
4. **Dataset** - 10 dev + 60 evaluation cases, 10 categories x 6, synthetic generation, disjoint suppliers/seeds, verification procedure (`verified` flag), expected-null counts.
5. **Experimental setup** - model id, temperature/max_tokens (from `run_config.json`), prompt hashes (`prompts/frozen.json`), freeze date, 120 requests, retries policy.
6. **Metrics** - definitions and normalization rules (copy from README).
7. **Results** - overall table (both runs), per-field, per-category, baseline-vs-improved deltas; use dashboard CSV exports; add figures to `reports/figures/`.
8. **Failure analysis** - one real case per pattern (case ID, what the model returned, why, business consequence). Patterns: identifier confusion, wrong total, guessed missing dates, misread digits, page-two misses, embedded instructions, invalid output.
9. **Limitations** - synthetic data, English only, template regularity, small n per category, one model, image-only PDFs.
10. **Conclusion** - only claims the numbers support; note per-category n=6.
11. **Reproduction guide** - README commands.
