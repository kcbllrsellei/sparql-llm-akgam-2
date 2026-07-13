from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .artifacts import RunArtifacts, base_setup, make_run_dir, sha256_file, sha256_text
from .config import (
    DEFAULT_DOCS_PATH,
    DEFAULT_ENTITIES_PATH,
    DEFAULT_GOLD_CACHE_PATH,
    DEFAULT_QUERY_ROOT,
    ExperimentConfig,
)
from .io import read_json, read_jsonl, utc_now, write_json
from .prompts import render_system_prompt
from .retrieval import build_prompt, class_entity_records, core_schema_docs, retrieve_records
from .sparql import (
    CompetencyQuestion,
    aggregate,
    load_competency_questions,
    preflight_endpoint,
    project_prediction,
    query_hash,
    rows_from_sparql_response,
    score_rows,
    scoring_projection,
    sorted_unique_rows,
    timed_execute_gold,
)
from .usage import summarize_generation_usage


def load_gold_cache(path: Path, fingerprint: str | None = None) -> dict[str, Any]:
    cache = read_json(path)
    if fingerprint is not None and cache.get("_dataset_fingerprint") != fingerprint:
        # ponytail: endpoint triple count as dataset fingerprint — a same-size re-import
        # slips through; hash the import manifest if that ever matters.
        return {"_dataset_fingerprint": fingerprint}
    return cache


def gold_cache_key(endpoint: str, question: CompetencyQuestion) -> str:
    return f"{endpoint}::{question.id}::{query_hash(question.gold_query)}"


def get_gold_response(
    question: CompetencyQuestion,
    *,
    endpoint: str,
    timeout: float,
    cache: dict[str, Any],
) -> dict[str, Any]:
    key = gold_cache_key(endpoint, question)
    if key not in cache:
        entry = timed_execute_gold(question, endpoint, timeout)
        if not entry["response"].get("ok"):
            return entry["response"]  # never cache a failed gold execution
        cache[key] = entry
    return cache[key]["response"]


def require_inputs(
    *,
    config: ExperimentConfig,
    docs: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    questions: list[CompetencyQuestion],
    dry_run_gold: bool,
) -> None:
    if dry_run_gold or not questions:
        return
    if config.use_schema_retrieval and not docs:
        raise RuntimeError("No schema retrieval docs found. Run `akgam-eval metadata` first.")
    if config.use_entity_grounding and not entities:
        raise RuntimeError("No entity records found. Run `akgam-eval metadata` first.")


def is_empty_tool_response(call: dict[str, Any]) -> bool:
    response = call.get("response") or {}
    result = response.get("result")
    rows = result.get("results") if isinstance(result, dict) else None
    bindings = rows.get("bindings") if isinstance(rows, dict) else None
    return response.get("ok") is True and bindings == []


def evaluate_question(
    question: CompetencyQuestion,
    *,
    config: ExperimentConfig,
    docs: list[dict[str, Any]],
    entities_index: list[dict[str, Any]],
    gold_response: dict[str, Any],
    timeout: float,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    schema_docs = (
        retrieve_records(docs, question.question, k=config.retrieved_schema_docs, text_fields=["question", "answer"])
        if config.use_schema_retrieval
        else []
    )
    if config.use_schema_retrieval and not schema_docs:
        schema_docs = core_schema_docs(docs, k=config.retrieved_schema_docs)
    entity_matches = (
        retrieve_records(
            entities_index,
            question.question,
            k=config.retrieved_entity_matches,
            text_fields=["label", "curie", "part_number", "search_text"],
        )
        if config.use_entity_grounding
        else []
    )
    prompt = build_prompt(question, config=config, schema_docs=schema_docs, entities=entity_matches)

    started = time.perf_counter()
    if config.use_agentic_exploration:
        from .llm import run_agentic_exploration

        generation = run_agentic_exploration(config=config, prompt=prompt, timeout=timeout)
    else:
        from .llm import run_direct_generation

        generation = run_direct_generation(config=config, prompt=prompt, timeout=timeout)
    duration = time.perf_counter() - started
    usage = summarize_generation_usage(generation)

    gold_columns, gold_rows = rows_from_sparql_response(gold_response)
    pred_columns, pred_rows = rows_from_sparql_response(generation["execution_response"])
    gold_score_rows = scoring_projection(gold_rows)
    pred_score_rows = project_prediction(pred_rows, gold_score_rows)
    score = score_rows(gold_score_rows, pred_score_rows)
    strict_exact_match = set(gold_rows) == set(pred_rows)
    tool_calls = generation.get("tool_calls", [])
    executed_calls = [call for call in tool_calls if call.get("executed", True)]
    blocked_calls = [call for call in tool_calls if not call.get("executed", True)]
    failed_calls = [call for call in executed_calls if not (call.get("response") or {}).get("ok")]
    empty_calls = [call for call in executed_calls if is_empty_tool_response(call)]
    final_submissions = generation.get("final_submissions", [])

    analysis_record = {
        "id": question.id,
        "path": str(question.path),
        "group": question.group,
        "question": question.question,
        "gold_query_hash": query_hash(question.gold_query),
        "gold_ok": gold_response.get("ok", False),
        "gold_error": gold_response.get("error"),
        "gold_columns": gold_columns,
        "gold_row_count": len(gold_rows),
        "generated_query": generation.get("generated_query"),
        "generated_endpoint": generation.get("generated_endpoint"),
        "generated_ok": generation["execution_response"].get("ok", False),
        "generated_error": generation["execution_response"].get("error"),
        "generated_columns": pred_columns,
        "generated_row_count": len(pred_rows),
        "prompt_chars": len(prompt),
        "retrieved_schema_doc_count": len(schema_docs),
        "retrieved_entity_match_count": len(entity_matches),
        "tool_call_count": len(tool_calls),
        "executed_tool_call_count": len(executed_calls),
        "failed_tool_call_count": len(failed_calls),
        "empty_tool_call_count": len(empty_calls),
        "blocked_tool_call_count": len(blocked_calls),
        "final_submission_count": len(final_submissions),
        "agent_error": bool(generation.get("agent_error")),
        "duration_seconds": duration,
        **usage,
        "strict_exact_match": strict_exact_match,
        **asdict(score),
    }
    debug_record = {
        **analysis_record,
        "gold_rows": sorted_unique_rows(gold_rows),
        "gold_scoring_rows": sorted_unique_rows(gold_score_rows),
        "generated_rows": sorted_unique_rows(pred_rows),
        "generated_scoring_rows": sorted_unique_rows(pred_score_rows),
        "retrieved_schema_docs": schema_docs,
        "retrieved_schema_doc_ids": [doc.get("iri") or doc.get("question") for doc in schema_docs],
        "retrieved_entity_matches": entity_matches,
        "retrieved_entity_ids": [entity.get("curie") or entity.get("iri") for entity in entity_matches],
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "system_prompt_sha256": sha256_text(render_system_prompt(config.endpoint_url)),
        "generated_response_text": generation.get("response_text"),
        "execution_response": generation.get("execution_response"),
        "attempts": generation.get("attempts", []),
        "tool_calls": tool_calls,
        "final_submissions": final_submissions,
        "agent_messages": generation.get("agent_messages", []),
        "agent_error": generation.get("agent_error"),
    }
    return debug_record, analysis_record, prompt


def gold_dry_record(question: CompetencyQuestion, gold_response: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    columns, rows = rows_from_sparql_response(gold_response)
    analysis_record = {
        "id": question.id,
        "path": str(question.path),
        "group": question.group,
        "question": question.question,
        "gold_query_hash": query_hash(question.gold_query),
        "gold_ok": gold_response.get("ok", False),
        "gold_error": gold_response.get("error"),
        "gold_columns": columns,
        "gold_row_count": len(rows),
        "generated_query": None,
        "generated_endpoint": None,
        "generated_ok": None,
        "generated_error": None,
        "generated_columns": [],
        "generated_row_count": 0,
        "duration_seconds": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "exact_match": False,
        "strict_exact_match": False,
    }
    debug_record = {**analysis_record, "gold_rows": sorted_unique_rows(rows), "gold_response": gold_response}
    return debug_record, analysis_record


def run_benchmark(
    *,
    strategy: str,
    grounding: str | None = None,
    repeat_index: int | None = None,
    config: ExperimentConfig,
    query_root: Path = DEFAULT_QUERY_ROOT,
    output_dir: Path | None = None,
    docs_path: Path = DEFAULT_DOCS_PATH,
    entities_path: Path = DEFAULT_ENTITIES_PATH,
    gold_cache_path: Path = DEFAULT_GOLD_CACHE_PATH,
    max_questions: int | None = None,
    timeout: float = 30.0,
    dry_run_gold: bool = False,
    resume: bool = False,
    check_openrouter_model: bool = False,
) -> dict[str, Any]:
    questions = load_competency_questions(query_root)
    if max_questions is not None:
        questions = questions[:max_questions]

    preflight = preflight_endpoint(config.endpoint_url, timeout=timeout)
    if not preflight.get("ok"):
        raise RuntimeError(f"GraphDB preflight failed for {config.endpoint_url}: {preflight.get('response')}")
    if not dry_run_gold and questions:
        from .llm import preflight_openrouter

        preflight_openrouter(config, check_model=check_openrouter_model)

    docs = read_jsonl(docs_path)
    entities = read_jsonl(entities_path)
    require_inputs(config=config, docs=docs, entities=entities, questions=questions, dry_run_gold=dry_run_gold)
    # Index ontology classes alongside instances so class-named questions can resolve to a CURIE.
    entities = entities + class_entity_records(docs)

    run_dir = make_run_dir(strategy, config.model, output_dir)
    artifacts = RunArtifacts(run_dir)
    setup = base_setup(
        strategy=strategy,
        config=config,
        run_dir=run_dir,
        query_root=query_root,
        question_count=len(questions),
        triple_count=preflight.get("triple_count"),
        paths={
            "docs": docs_path,
            "entities": entities_path,
            "gold_cache": gold_cache_path,
        },
        extra={"grounding": grounding, "repeat_index": repeat_index},
    )
    previous_duration = 0.0
    if resume:
        existing_setup = read_json(artifacts.setup_json_path)
        setup["created_at"] = existing_setup.get("created_at", setup["created_at"])
        setup["prompt_hashes"] = existing_setup.get("prompt_hashes", {})
        previous_duration = float(existing_setup.get("duration_seconds") or 0.0)
    setup["system_prompt_sha256"] = sha256_text(render_system_prompt(config.endpoint_url))
    setup["status"] = "running"
    setup["updated_at"] = utc_now()
    artifacts.write_setup(setup)

    gold_cache = load_gold_cache(gold_cache_path, fingerprint=str(preflight.get("triple_count")))
    debug_results = read_jsonl(artifacts.debug_path) if resume else []
    analysis_results = read_jsonl(artifacts.analysis_path) if resume else []
    done_ids = {result["id"] for result in analysis_results}
    started = time.perf_counter()

    for index, question in enumerate(questions, start=1):
        if question.id in done_ids:
            continue
        gold_key = gold_cache_key(config.endpoint_url, question)
        had_gold = gold_key in gold_cache
        gold_response = get_gold_response(question, endpoint=config.endpoint_url, timeout=timeout, cache=gold_cache)
        if not had_gold:
            write_json(gold_cache_path, gold_cache)
        if dry_run_gold:
            debug_record, analysis_record = gold_dry_record(question, gold_response)
            prompt = ""
        else:
            debug_record, analysis_record, prompt = evaluate_question(
                question,
                config=config,
                docs=docs,
                entities_index=entities,
                gold_response=gold_response,
                timeout=timeout,
            )
        debug_record["index"] = index
        analysis_record["index"] = index
        for record in (debug_record, analysis_record):
            record.update({"model": config.model, "strategy": strategy, "grounding": grounding, "repeat_index": repeat_index})
        debug_results.append(debug_record)
        analysis_results.append(analysis_record)
        if prompt:
            setup["prompt_hashes"][question.id] = sha256_text(prompt)
        setup["status"] = "running"
        setup["updated_at"] = utc_now()
        setup["duration_seconds"] = previous_duration + time.perf_counter() - started
        # ponytail: per-question durability comes from the appended JSONL + setup;
        # the aggregate report (which re-hashes every artifact) is written once at the end.
        artifacts.append_question(debug_record, analysis_record)
        artifacts.write_setup(setup)
        print(f"[{index}/{len(questions)}] {question.id}")

    finished_at = utc_now()
    setup["status"] = "completed"
    setup["updated_at"] = finished_at
    setup["completed_at"] = finished_at
    setup["duration_seconds"] = previous_duration + time.perf_counter() - started
    setup["metadata_hashes"] = {
        "docs": sha256_file(docs_path),
        "entities": sha256_file(entities_path),
        "gold_cache": sha256_file(gold_cache_path),
    }
    setup["metrics"] = aggregate(analysis_results) if not dry_run_gold else {}
    artifacts.write_setup(setup)
    artifacts.write_report(setup, analysis_results, debug_results)
    return {"run_dir": str(run_dir), "setup": setup, "metrics": setup["metrics"]}
