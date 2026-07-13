# AKGAM Run Artifacts

Each benchmark run writes one folder under `results/runs/YYYYMMDDTHHMMSSZ-<strategy>-<model-slug>/`.

Generated artifacts are intentionally split by purpose:

| File | Purpose |
| --- | --- |
| `run_setup.json` | Machine-readable setup: endpoint, generation strategy, grounding layers, model settings, paths, package versions, git commit, metadata hashes, and prompt hashes. |
| `debug_questions.jsonl` | Append-only detailed per-question trace: prompt, retrieved schema, entity grounding, LLM response, tool calls, raw endpoint responses, timings, warnings, and errors. |
| `analysis_results.jsonl` | Append-only compact per-question rows for reporting and statistics. It excludes full prompts, raw result bodies, and full message traces. Includes score metrics plus `duration_seconds`, token totals, reasoning/cached token totals when available, and provider-reported `cost`. |
| `report.json` | Current aggregate report containing setup, metrics, compact results, and debug record count. |
| `metrics.csv` | One metric per row for spreadsheet/statistics workflows. |
| `report.md` | Lightweight human-readable score table. |
| `manifest.json` | Status, update time, file paths, byte sizes, and SHA-256 hashes for produced files. |

Writes are conservative:

- JSON summary files are written through a temporary file and then replaced atomically.
- JSONL files are append-only during question execution so interrupted runs keep completed question records.
- `--resume` skips question IDs already present in `analysis_results.jsonl`.
- Secrets are never written. `run_setup.json` records only whether `OPENROUTER_API_KEY` was present.

Use `debug_questions.jsonl` for qualitative trace analysis and UI exploration. Use `analysis_results.jsonl`, `metrics.csv`, and `report.json` for paper tables and statistical analysis.

Manual reviews made in the log explorer leave those automatic artifacts unchanged and create
`manual_analysis_results.jsonl`, `manual_report.json`, and `manual_metrics.csv` beside them. These
have the same shapes as their automatic counterparts; reviewed result rows also include the
original `automatic_scoring` values and a `manual_review` decision, note, and timestamp. Existing
log-explorer views prefer the manual report when it exists and fall back to the automatic report
otherwise. Clearing the final review removes the manual files.

## Matrix Artifacts

`akgam-eval matrix` writes a parent folder under `results/matrices/YYYYMMDDTHHMMSSZ-matrix/` and one normal child run folder per `(model, strategy, grounding, repeat)`.

| File | Purpose |
| --- | --- |
| `matrix_setup.json` | Resolved matrix inputs: models, strategies, grounding conditions, repeat count, worker count, common config overrides, paths, package versions, git commit, and reference-cache warmup stats. |
| `matrix_results.jsonl` | One row per child run. Fields include `model`, `strategy`, `grounding`, `repeat_index`, `run_dir`, `status`, headline score metrics, total time/tokens/cost, and `error` when a child fails. |
| `matrix_report.json` | Machine-readable parent report with `setup`, `summary`, and sorted child `results`. |
| `matrix_report.md` | Compact model-by-mode score table. |
| `matrix_metrics.csv` | Spreadsheet-friendly child-run rows. |
| `manifest.json` | Parent artifact hashes and byte sizes. |

Model-list env format:

```bash
AKGAM_MODELS=deepseek/deepseek-v4-flash,minimax/minimax-m3,xiaomi/mimo-v2.5
AKGAM_STRATEGIES=direct_generation,agentic_exploration
AKGAM_GROUNDING=full
AKGAM_REPEAT=1
AKGAM_MATRIX_WORKERS=3
```
