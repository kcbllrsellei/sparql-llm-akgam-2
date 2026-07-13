# AKGAM Log Explorer

A self-contained, dependency-free web tool for **exploring, debugging, and comparing** AKGAM
Text2SPARQL experiment runs written under `results/runs/`. It reads `debug_questions.jsonl`
(and `report.json` / `run_setup.json`) and gives you:

- A searchable / filterable / sortable **question browser** with per-question scores.
- A per-question **inspector**: scores, generated query (syntax-highlighted), retrieved context,
  and the full LLM trace (`attempts` or `tool_calls`).
- A **query diff** (gold vs generated) and an **answer-row diff** vs gold that visualizes
  TP / FP / FN — i.e. precision and recall, made literal.
- A **two-run compare** mode showing **Gold | Run A | Run B** side by side for queries and answer
  rows, plus aggregate metric deltas and a per-question regressions/improvements list.
- A **matrix overview** for `akgam-eval matrix`: model x mode x repeat rows, time/tokens/cost,
  per-question heatmap, and drilldown into child run traces.
- A dedicated **grounding-ablation** view: ontology-primer, schema-retrieval, and entity-grounding
  toggles; exploration metrics; per-condition F1 heatmaps; and question-level trace drilldown.

## Run it

### Option A — launcher (recommended)

Auto-discovers every run in `results/runs/`, matrices in `results/matrices/`, and can load gold `.rq`
query text for diffing.

```bash
cd tools/log-explorer
uv run python serve.py                 # opens http://127.0.0.1:8137 in your browser
uv run python serve.py --port 9000
uv run python serve.py --runs-dir /abs/path/to/results/runs
uv run python serve.py --matrices-dir /abs/path/to/results/matrices
uv run python serve.py --no-browser
```

Standard library only — no `pip install`.

### Option B — open the file directly (offline)

Open `index.html` in a browser (double-click or `file://`). Click **Open runs folder** and pick your
`results/runs/` directory (the browser reads it locally; nothing is uploaded), or drag-and-drop
individual `debug_questions.jsonl` files onto the drop zone.

> In this mode the browser cannot read the gold `.rq` files, so gold **query text** is unavailable
> (a hash is shown instead). Answer-row diffs still work fully. Use the launcher if you want gold
> query text in the diff viewer.

## Using it

- **Matrix / Ablation / Single / Compare** in the top bar switches between general matrices,
  grounding-factor experiments, one run, and two-run comparison. Ablation appears only when a
  grounding matrix is available and accepts partial/running matrices.
- **Sidebar**: filter by group/status, search by id or question text, sort by F1/time/order. In
  compare mode each row shows A-vs-B F1 with a ▲/▼ delta. In matrix mode it filters model/mode and
  sorts by score, cost, tokens, or time. Ablation adds grounding/model filters and sorting by quality,
  tool calls, failed/empty/blocked calls, submission rate, prompt size, tokens, or cost.
- **Inspector tabs**: Overview · Query · Answer rows (Scoring diff / Full rows) · Context · Trace.
  Trace starts with attempted/executed/failed/empty/blocked/submission totals, classifies every tool
  call, and exposes the recorded truncated response in an expandable section.
- **Manual review**: in server mode, open a question's Overview tab to mark it correct or incorrect,
  add an optional audit note, or restore its automatic score. Manual metrics are saved as separate
  `manual_*` artifacts and are preferred throughout single, compare, and matrix views.
- Theme toggle (◐) switches light/dark. Browser keyboard behavior, including copy, remains native.

## Notes

- The gold **query text** is not stored in `debug_questions.jsonl` (only `gold_query_hash`,
  `gold_columns`, and the gold rows). The launcher recovers it by reading each record's source
  `.rq` `path`; otherwise the explorer falls back to row-level diffing.
- Color convention everywhere: **green = match / TP / addition**, **red = missing / FN /
  deletion**, **amber = extra / FP**.
- No build step, no JS dependencies; the UI is a single `index.html`.
