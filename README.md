# AKGAM Text2SPARQL

Research code and result artifacts for the thesis *Text2SPARQL for Aircraft Maintenance: Evaluating Context and Interaction Strategies for Retrieval-Augmented LLMs over AKGAM*.

## Repository map

| Location | Contents |
| --- | --- |
| `src/akgam_text2sparql/` | Experiment, retrieval, prompting, endpoint, scoring, and matrix source code |
| `src/akgam_text2sparql/query_overrides/` | The seven curated reference-query/question overrides used by the final benchmark |
| `scripts/reload_zorro_latest.py` | Recreates the seven-file GraphDB import and records hashes in a manifest |
| `scripts/thesis_results.py` | Standard-library aggregation, statistics, and thesis-value checks |
| `results/matrices/20260708T105208Z-matrix/` |  30-run interaction-strategy experiment (3 models x 2 strategies x 5 repeats) |
| `results/matrices/20260708T172021Z-matrix/` |  24-run grounding ablation (8 conditions x 3 repeats) |
| `notebooks/thesis_results.ipynb` | Recomputes the thesis result tables, paired statistics, and numerical audit |
| `docs/run-artifacts.md` | Run and matrix artifact schemas |
| `docs/methodology.md` | Experiment contract and scoring details |

The source AKGAM/ZORRO RDF and competency-query collection is maintained in the [ZORRO repository](https://github.com/kai-vu/zorro). This reconstruction pins [`03624550737439e93d58c81a2ff04c7129feb6b4`](https://github.com/kai-vu/zorro/tree/03624550737439e93d58c81a2ff04c7129feb6b4), the clean revision containing the imported RDF files; the final runs did not record the sibling repository commit. ZORRO is not duplicated here. The local loader excludes two defective/duplicate questions and applies the tracked overrides that reproduce the final 26-item benchmark.

## 1. Install the software

Requirements: Git, Python 3.12, [uv](https://docs.astral.sh/uv/), and GraphDB Free 10.8.14.

```bash
git clone https://github.com/kcbllrsellei/sparql-llm-akgam.git
cd sparql-llm-akgam
uv sync --group dev

git clone https://github.com/kai-vu/zorro.git ../zorro
git -C ../zorro checkout 03624550737439e93d58c81a2ff04c7129feb6b4

cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. It is required only for new LLM runs; table/statistics reproduction uses the committed matrices and does not require a key. If ZORRO is elsewhere, set `AKGAM_QUERY_ROOT` or pass `--query-root`.

## 2. Recreate GraphDB

Start GraphDB 10.8.14 and create a repository named `zorro-latest` with these settings:

- Ruleset: `RDFS-Plus (Optimized)`
- Disable `owl:sameAs`: enabled
- Consistency checks and SHACL validation: disabled
- Entity ID size: 32-bit
- Context index: disabled
- Predicate-list index: enabled
- Full-text index: disabled
- Query timeout and result limit: `0`

The endpoint must be:

```text
http://localhost:7200/repositories/zorro-latest
```

The evaluated graph was built from exactly these files under `zorro/generated-rdf/`:

```text
FinalAircraftOntology.ttl
extractions_regex.trig
troubleshooting.trig
parts.trig
functions.trig
parts-catalog.ttl
part-links-regex.ttl
```

The four TriG files create the `extractions-regex`, `troubleshooting`, `parts`, and `functions` named graphs; the three TTL files populate the default graph. Do not additionally upload `functions.ttl` or `troubleshooting.ttl`: the live Workbench history shows that they duplicate named-graph content. The loader normalizes `https://w3id.org/zorro` to `https://w3id.org/ZorroOntology`, clears only a repository named `zorro-latest`, uploads these seven files with the correct media types, and writes source/file hashes.

```bash
uv run python scripts/reload_zorro_latest.py \
  --source-root ../zorro \
  --replace

uv run akgam-eval preflight
uv run akgam-eval metadata
uv run akgam-eval gold
uv run python -c 'from akgam_text2sparql.sparql import load_competency_questions; print(len(load_competency_questions()))'
```

Before any paid run, confirm that preflight reports the same query-visible endpoint count recorded by the matrices (`80707`) and that the benchmark loader returns 26 questions. With inference enabled, the named-graph counts are `73567` (`extractions-regex`), `1307` (`functions`), `1856` (`parts`), and `299` (`troubleshooting`). A different count means the endpoint or inference configuration differs; stop rather than mixing conditions.

## 3. Re-run the experiments

The commands below resolve every setting that affected the final matrices. Hosted model revisions, routing, and prices can change, so new stochastic outputs will not be byte-identical to the July 2026 runs.

Experiment 1 — interaction strategy, 30 runs:

```bash
uv run akgam-eval matrix \
  --models deepseek/deepseek-v4-flash,xiaomi/mimo-v2.5,z-ai/glm-5.2 \
  --strategies direct_generation,agentic_exploration \
  --grounding full \
  --repeat 5 \
  --workers 3 \
  --temperature 1.0 \
  --reasoning-effort high \
  --max-tokens 4096 \
  --tool-call-limit 20 \
  --schema-docs 8 \
  --entity-matches 8 \
  --check-model
```

Experiment 2 — grounding ablation, 24 runs:

```bash
uv run akgam-eval matrix \
  --models xiaomi/mimo-v2.5 \
  --strategies agentic_exploration \
  --grounding none,ontology_primer,schema_retrieval,entity_grounding,ontology_schema,ontology_entities,schema_entities,full \
  --repeat 3 \
  --workers 3 \
  --temperature 1.0 \
  --reasoning-effort high \
  --max-tokens 4096 \
  --tool-call-limit 20 \
  --schema-docs 8 \
  --entity-matches 8 \
  --check-model
```

New run artifacts are written to `results/runs/` and matrix summaries to `results/matrices/`. Only the two thesis matrices are committed; exploratory and incomplete runs are intentionally excluded.

## 4. Reproduce thesis tables and statistics

Execute the notebook from the repository root:

```bash
uv run --with jupyter jupyter nbconvert \
  --to notebook \
  --execute notebooks/thesis_results.ipynb \
  --output thesis_results.executed.ipynb
```

Notebook-to-thesis mapping:

| Thesis item | Source |
| --- | --- |
| Evaluation pipeline figure | Conceptual TikZ figure authored in the thesis; it contains no computed values |
| Initial grounding layers table | Notebook constants checked against the tracked configuration and metadata counts |
| Interaction-strategy results table | Experiment 1 `matrix_metrics.csv` |
| Paired strategy statistics table | Experiment 1 `matrix_questions.csv` |
| Grounding-ablation table and statistics | Experiment 2 `matrix_metrics.csv` and `matrix_questions.csv` |

The notebook uses only the Python standard library for analysis. It fixes the Monte Carlo seed, validates matrix dimensions and manifests, uses population standard deviations across runs, averages repetitions within question before inference, and reproduces the paired sign-flip tests, bootstrap intervals, Holm correction, subgroup checks, and the curated 21-question sensitivity.

## Reproducibility boundary

The two committed matrices are sufficient to reproduce every displayed result and statistical claim without GraphDB or OpenRouter. End-to-end regeneration has two unavoidable qualifications:

- The matrices record code commit `63fd13dde782737bd9533f7f3f3c7698fc7ff008`, a 26-question benchmark, and `80707` query-visible triples. The current repository adds the previously uncommitted question exclusions and query overrides required to reconstruct that benchmark.
- The final runs did not record the ZORRO worktree revision or dirty diff. The pinned clean revision plus this repository's tracked overrides is the closest auditable reconstruction, not proof of the original sibling worktree byte state.
- The run artifacts did not capture an RDF export of the final repository. The live Workbench supplies the missing server/ruleset settings and its queryable union still returns `80707`, but exact endpoint parity should also be checked against the loader's per-file hashes. A count alone is not a cryptographic dataset fingerprint.
- OpenRouter is a hosted, changing service. The matrices preserve the reported evidence; reruns test the current provider/model state.

These limitations are reported explicitly rather than claiming byte-for-byte end-to-end reproducibility that the saved provenance cannot establish.

## Checks

```bash
uv run pytest -q
uv run ruff check .
uv run python scripts/reload_zorro_latest.py --source-root ../zorro
```

To inspect question-level traces from locally retained runs, use `uv run python tools/log-explorer/serve.py`.
