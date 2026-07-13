from __future__ import annotations

import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import model_slug, provenance, write_manifest
from .config import (
    DEFAULT_DOCS_PATH,
    DEFAULT_ENTITIES_PATH,
    DEFAULT_GOLD_CACHE_PATH,
    DEFAULT_MATRICES_DIR,
    DEFAULT_QUERY_ROOT,
    DEFAULT_RESULTS_DIR,
    grounding_overrides,
    normalize_model_id,
    resolve_config,
)
from .evaluation import get_gold_response, gold_cache_key, load_gold_cache, run_benchmark
from .io import read_jsonl, timestamp_slug, utc_now, write_json, write_jsonl
from .sparql import load_competency_questions, preflight_endpoint

# The experiment's independent variables, stamped onto every matrix row and question record.
CONDITION_COLUMNS = (
    "use_ontology_primer",
    "use_schema_retrieval",
    "use_entity_grounding",
    "temperature",
    "reasoning_effort",
    "max_tool_calls",
    "retrieved_schema_docs",
    "retrieved_entity_matches",
)


def split_csv(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    parts = value if isinstance(value, list) else value.split(",")
    return [str(part).strip() for part in parts if str(part).strip()]


def parse_models(value: str | list[str]) -> list[str]:
    return [normalize_model_id(model) for model in split_csv(value)]


@dataclass(frozen=True)
class MatrixJob:
    model: str
    strategy: str
    grounding: str
    repeat_index: int
    output_dir: Path


def build_matrix_jobs(
    *,
    matrix_id: str,
    models: list[str],
    strategies: list[str],
    repeat: int,
    grounding: list[str] | None = None,
    runs_dir: Path = DEFAULT_RESULTS_DIR,
) -> list[MatrixJob]:
    jobs = []
    grounding = grounding or ["full"]
    for model in models:
        for strategy in strategies:
            for grounding_condition in grounding:
                for repeat_index in range(1, repeat + 1):
                    jobs.append(
                        MatrixJob(
                            model=model,
                            strategy=strategy,
                            grounding=grounding_condition,
                            repeat_index=repeat_index,
                            output_dir=runs_dir / f"{matrix_id}-{strategy}-{grounding_condition}-{model_slug(model)}-rep{repeat_index}",
                        )
                    )
    return jobs


def warm_gold_cache(*, endpoint: str, query_root: Path, gold_cache_path: Path, max_questions: int | None, timeout: float) -> dict[str, Any]:
    questions = load_competency_questions(query_root)
    if max_questions is not None:
        questions = questions[:max_questions]
    preflight = preflight_endpoint(endpoint, timeout=timeout)
    if not preflight.get("ok"):
        raise RuntimeError(f"GraphDB preflight failed for {endpoint}: {preflight.get('response')}")
    cache = load_gold_cache(gold_cache_path, fingerprint=str(preflight.get("triple_count")))
    updated = 0
    for question in questions:
        if gold_cache_key(endpoint, question) not in cache:
            get_gold_response(question, endpoint=endpoint, timeout=timeout, cache=cache)
            updated += 1
    if updated:
        write_json(gold_cache_path, cache)
    return {"question_count": len(questions), "updated_gold_answers": updated, "triple_count": preflight.get("triple_count")}


def run_matrix(
    *,
    models: list[str],
    strategies: list[str],
    repeat: int,
    workers: int,
    config_overrides: dict[str, Any],
    grounding: list[str] | None = None,
    query_root: Path = DEFAULT_QUERY_ROOT,
    output_dir: Path | None = None,
    docs_path: Path = DEFAULT_DOCS_PATH,
    entities_path: Path = DEFAULT_ENTITIES_PATH,
    gold_cache_path: Path = DEFAULT_GOLD_CACHE_PATH,
    max_questions: int | None = None,
    timeout: float = 30.0,
    resume: bool = False,
    check_model: bool = False,
) -> dict[str, Any]:
    models = parse_models(models)
    strategies = split_csv(strategies)
    grounding = split_csv(grounding) or ["full"]
    for grounding_condition in grounding:
        grounding_overrides(grounding_condition)
    repeat = max(1, repeat)
    workers = max(1, workers)
    matrix_dir = output_dir or DEFAULT_MATRICES_DIR / f"{timestamp_slug()}-matrix"
    matrix_id = matrix_dir.name.removesuffix("-matrix")
    matrix_dir.mkdir(parents=True, exist_ok=True)
    setup = {
        "created_at": utc_now(),
        "status": "running",
        "matrix_id": matrix_id,
        "matrix_dir": str(matrix_dir),
        "models": models,
        "strategies": strategies,
        "grounding": grounding,
        "grounding_conditions": {name: grounding_overrides(name) for name in grounding},
        "repeat": repeat,
        "workers": workers,
        "config_overrides": config_overrides,
        "query_root": str(query_root),
        "paths": {
            "docs": str(docs_path),
            "entities": str(entities_path),
            "gold_cache": str(gold_cache_path),
        },
        **provenance(),
    }
    paths = matrix_paths(matrix_dir)
    write_json(paths["setup"], setup)
    warmup = warm_gold_cache(
        endpoint=str(config_overrides["endpoint_url"]),
        query_root=query_root,
        gold_cache_path=gold_cache_path,
        max_questions=max_questions,
        timeout=timeout,
    )
    setup["gold_warmup"] = warmup
    write_json(paths["setup"], setup)

    jobs = build_matrix_jobs(matrix_id=matrix_id, models=models, strategies=strategies, grounding=grounding, repeat=repeat)
    results = read_jsonl(paths["results"]) if resume else []
    completed_jobs = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs) or 1)) as executor:
        futures = {
            executor.submit(
                run_matrix_job,
                job=job,
                config_overrides=config_overrides,
                query_root=query_root,
                docs_path=docs_path,
                entities_path=entities_path,
                gold_cache_path=gold_cache_path,
                max_questions=max_questions,
                timeout=timeout,
                resume=resume,
                check_model=check_model,
            ): job
            for job in jobs
        }
        for future in as_completed(futures):
            row = future.result()
            key = (row["model"], row["strategy"], row["grounding"], row["repeat_index"])
            results = [
                previous
                for previous in results
                if (previous["model"], previous["strategy"], previous.get("grounding", "full"), previous["repeat_index"]) != key
            ]
            results.append(row)
            # ponytail: the appended results JSONL is the crash-safe record; the full
            # report (which re-reads every run dir) is written once after the loop.
            write_jsonl(paths["results"], results)
            completed_jobs += 1
            print(f"[{completed_jobs}/{len(jobs)}] {row['strategy']} {row['grounding']} {row['model']} rep{row['repeat_index']} {row['status']}")

    finished_at = utc_now()
    setup["status"] = "completed" if all(row["status"] == "completed" for row in results) else "completed_with_errors"
    setup["updated_at"] = finished_at
    setup["completed_at"] = finished_at
    setup["duration_seconds"] = time.perf_counter() - started
    write_json(paths["setup"], setup)
    write_matrix_report(matrix_dir, setup, results)
    return {"matrix_dir": str(matrix_dir), "setup": setup, "results": results, "summary": summarize_matrix(results)}


def run_matrix_job(
    *,
    job: MatrixJob,
    config_overrides: dict[str, Any],
    query_root: Path,
    docs_path: Path,
    entities_path: Path,
    gold_cache_path: Path,
    max_questions: int | None,
    timeout: float,
    resume: bool,
    check_model: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    row = {
        "model": job.model,
        "strategy": job.strategy,
        "grounding": job.grounding,
        "repeat_index": job.repeat_index,
        "run_dir": str(job.output_dir),
        "started_at": utc_now(),
    }
    try:
        config = resolve_config(job.strategy, job.grounding, {**config_overrides, "model": job.model})
        row.update({column: getattr(config, column) for column in CONDITION_COLUMNS})
        result = run_benchmark(
            strategy=job.strategy,
            grounding=job.grounding,
            repeat_index=job.repeat_index,
            config=config,
            query_root=query_root,
            output_dir=job.output_dir,
            docs_path=docs_path,
            entities_path=entities_path,
            gold_cache_path=gold_cache_path,
            max_questions=max_questions,
            timeout=timeout,
            dry_run_gold=False,
            resume=resume,
            check_openrouter_model=check_model,
        )
        metrics = result.get("metrics") or {}
        row.update({"status": result.get("setup", {}).get("status", "completed"), "metrics": metrics, **headline_metrics(metrics)})
    except Exception as exc:
        row.update({"status": "failed", "error": str(exc), "metrics": {}})
    row["completed_at"] = utc_now()
    row["duration_seconds"] = time.perf_counter() - started
    return row


def matrix_paths(matrix_dir: Path) -> dict[str, Path]:
    return {
        "setup": matrix_dir / "matrix_setup.json",
        "results": matrix_dir / "matrix_results.jsonl",
        "report": matrix_dir / "matrix_report.json",
        "markdown": matrix_dir / "matrix_report.md",
        "csv": matrix_dir / "matrix_metrics.csv",
        "questions_jsonl": matrix_dir / "matrix_questions.jsonl",
        "questions_csv": matrix_dir / "matrix_questions.csv",
        "manifest": matrix_dir / "manifest.json",
    }


def headline_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "questions_evaluated",
        "exact_matches",
        "accuracy",
        "macro_f1",
        "micro_f1",
        "strict_accuracy",
        "total_duration_seconds",
        "total_tokens",
        "total_input_tokens",
        "total_output_tokens",
        "total_reasoning_tokens",
        "total_cached_tokens",
        "total_cost",
        "final_submission_rate",
        "total_tool_calls",
        "mean_tool_calls",
        "executed_tool_calls",
        "failed_tool_calls",
        "empty_tool_calls",
        "blocked_tool_calls",
    )
    return {key: metrics.get(key) for key in keys if key in metrics}


def summarize_matrix(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runs": len(results),
        "completed": sum(1 for row in results if row.get("status") == "completed"),
        "failed": sum(1 for row in results if row.get("status") == "failed"),
        "total_duration_seconds": sum(float(row.get("duration_seconds") or 0.0) for row in results),
        "total_tokens": sum(float((row.get("metrics") or {}).get("total_tokens") or 0.0) for row in results),
        "total_cost": sum(float((row.get("metrics") or {}).get("total_cost") or 0.0) for row in results),
    }


def write_matrix_report(matrix_dir: Path, setup: dict[str, Any], results: list[dict[str, Any]]) -> None:
    paths = matrix_paths(matrix_dir)
    report = {
        "setup": setup,
        "summary": summarize_matrix(results),
        "results": sorted(results, key=lambda r: (r["model"], r["strategy"], r.get("grounding", "full"), r["repeat_index"])),
    }
    write_json(paths["report"], report)
    write_matrix_markdown(paths["markdown"], report)
    write_matrix_csv(paths["csv"], report["results"])
    question_results = collect_question_results(report["results"])
    write_jsonl(paths["questions_jsonl"], question_results)
    write_matrix_questions_csv(paths["questions_csv"], question_results)
    write_matrix_manifest(matrix_dir, setup.get("status", "running"))


JOB_KEY_COLUMNS = ("model", "strategy", "grounding", "repeat_index")


def write_dict_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def write_matrix_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        *JOB_KEY_COLUMNS, *CONDITION_COLUMNS,
        "status", "accuracy", "macro_f1", "micro_f1", "exact_matches",
        "total_tool_calls", "mean_tool_calls", "executed_tool_calls", "failed_tool_calls", "empty_tool_calls", "blocked_tool_calls",
        "final_submission_rate", "total_duration_seconds", "total_tokens", "total_cost", "run_dir", "error",
    ]
    write_dict_csv(path, fields, results)


def collect_question_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for run in results:
        for question in read_jsonl(Path(run["run_dir"]) / "analysis_results.jsonl"):
            records.append(
                {
                    **question,
                    "model": run["model"],
                    "strategy": run["strategy"],
                    "grounding": run.get("grounding", "full"),
                    "repeat_index": run["repeat_index"],
                    **{column: run.get(column) for column in CONDITION_COLUMNS},
                }
            )
    return sorted(records, key=lambda row: (row["model"], row["strategy"], row["grounding"], row["repeat_index"], row["index"]))


def write_matrix_questions_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        *JOB_KEY_COLUMNS, *CONDITION_COLUMNS,
        "index", "id", "group", "question", "exact_match", "strict_exact_match", "precision", "recall", "f1",
        "gold_row_count", "generated_row_count", "generated_ok", "prompt_chars", "retrieved_schema_doc_count",
        "retrieved_entity_match_count", "tool_call_count", "executed_tool_call_count", "failed_tool_call_count",
        "empty_tool_call_count", "blocked_tool_call_count", "final_submission_count", "agent_error", "duration_seconds",
        "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "total_tokens", "cost",
    ]
    write_dict_csv(path, fields, results)


def write_matrix_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# AKGAM Matrix Report",
        "",
        f"- Runs: {report['summary']['runs']}",
        f"- Completed: {report['summary']['completed']}",
        f"- Failed: {report['summary']['failed']}",
        f"- Total cost: {report['summary']['total_cost']:.6f}",
        "",
        "| Model | Strategy | Grounding | K | Status | Exact | Macro F1 | Tool calls | Failed/empty | Submitted | Tokens | Cost |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        lines.append(
            f"| `{row.get('model')}` | `{row.get('strategy')}` | `{row.get('grounding')}` | {row.get('repeat_index')} | {row.get('status')} | "
            f"{row.get('exact_matches') or 0} | {float(row.get('macro_f1') or 0.0):.3f} | "
            f"{int(float(row.get('total_tool_calls') or 0.0))} | "
            f"{int(float(row.get('failed_tool_calls') or 0.0))}/{int(float(row.get('empty_tool_calls') or 0.0))} | "
            f"{float(row.get('final_submission_rate') or 0.0):.3f} | {int(float(row.get('total_tokens') or 0.0))} | "
            f"{float(row.get('total_cost') or 0.0):.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_matrix_manifest(matrix_dir: Path, status: str) -> None:
    paths = matrix_paths(matrix_dir)
    files = [path for name, path in paths.items() if name != "manifest"]
    write_manifest(paths["manifest"], root_key="matrix_dir", root_dir=matrix_dir, files=files, status=status)
