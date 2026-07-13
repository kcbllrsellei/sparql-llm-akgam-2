# Experiment contract

This repository supports the experiments described in the paper draft. The research questions compare generation strategy and grounding context while holding the dataset, endpoint, prompts, scoring, and run-artifact contract fixed.

## Generation strategies

### Direct generation

`direct_generation` gives the model the system prompt, question, endpoint, prefixes, and enabled grounding layers. The model has no endpoint access during generation and produces one SPARQL query in one model call. That query is executed once and scored.

### Agentic exploration

`agentic_exploration` exposes two tools:

- `run_sparql_query`: explore or verify queries against GraphDB, up to `tool_call_limit` calls. Results are truncated to 30 rows before entering model context; the full response remains in the run trace.
- `submit_final_query`: submit the final query. Only the first submission is accepted and scored. Exploration queries are never used as fallback answers.

## Context environment

Every question receives the fixed system prompt. Three grounding layers can be independently enabled:

1. **Ontology primer** — hand-written, question-independent core classes, predicates, directions, and recurring query conventions.
2. **Schema retrieval** — the top endpoint-derived schema and predicate documents selected by deterministic lexical retrieval.
3. **Entity grounding** — the top endpoint-derived entity records selected from labels, CURIEs, part numbers, and search text.

The eight grounding conditions form the complete 2×2×2 ablation:

| Condition | Ontology primer | Schema retrieval | Entity grounding |
| --- | --- | --- | --- |
| `none` | no | no | no |
| `ontology_primer` | yes | no | no |
| `schema_retrieval` | no | yes | no |
| `entity_grounding` | no | no | yes |
| `ontology_schema` | yes | yes | no |
| `ontology_entities` | yes | no | yes |
| `schema_entities` | no | yes | yes |
| `full` | yes | yes | yes |

## Metadata

`akgam-eval metadata` introspects GraphDB to create:

- a class–predicate schema with observed ranges and frequencies;
- retrievable class and predicate documents;
- entity records with IRI, CURIE, label, type, part number, description, and search text.

The old VoID export was removed because no experiment consumed it.

## Scoring

The generated and reference queries are executed against the same endpoint. Result bindings are canonicalized and compared as sets of row tuples. The reference projection selects entity-valued and numeric answer columns while ignoring helper labels and fixed context columns. Prediction projection supports label-to-CURIE bridging and reconstruction of aggregated entity lists.

Each question records precision, recall, F1, projected exact match, and strict raw-table exact match. Exact-match accuracy and macro F1 are primary condition-level outcomes; micro F1 is secondary because high-cardinality questions can dominate it.

Reference queries and reference results are evaluator inputs only. Prompt construction receives only the question, fixed system prompt, enabled grounding layers, and—in agentic exploration—tool responses.

## Reproducibility

Every run records the resolved configuration, model ID, endpoint, git commit, package versions, metadata hashes, prompt hashes, timestamps, token usage, provider cost, compact scores, and full traces. JSONL writes are append-only so interrupted runs can resume. Matrix runs warm the shared reference-answer cache before launching child conditions.
