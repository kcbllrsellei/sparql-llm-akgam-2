#!/usr/bin/env python3
"""Serve the AKGAM log explorer and its local run artifacts.

Serves ``index.html`` and a small JSON API over the local ``results/runs``
directory so the explorer can auto-discover runs (no manual folder picking) and
read gold ``.rq`` query text (which is not stored in the debug logs).

Usage:
    uv run python serve.py                 # auto-detect results/runs, open browser
    uv run python serve.py --port 8123
    uv run python serve.py --runs-dir /path/to/results/runs
    uv run python serve.py --no-browser

"""
from __future__ import annotations

import argparse
import csv
import io
import json
import threading
import webbrowser
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

HERE = Path(__file__).resolve().parent
INDEX_HTML = HERE / "index.html"

# Files that make up a single run folder.
DEBUG_FILE = "debug_questions.jsonl"
REPORT_FILE = "report.json"
SETUP_FILE = "run_setup.json"
ANALYSIS_FILE = "analysis_results.jsonl"
MANUAL_ANALYSIS_FILE = "manual_analysis_results.jsonl"
MANUAL_REPORT_FILE = "manual_report.json"
MANUAL_METRICS_FILE = "manual_metrics.csv"
MATRIX_SETUP_FILE = "matrix_setup.json"
MATRIX_RESULTS_FILE = "matrix_results.jsonl"
MATRIX_REPORT_FILE = "matrix_report.json"
MATRIX_QUESTIONS_FILE = "matrix_questions.jsonl"
MAX_REVIEW_BODY = 16_384
MAX_REVIEW_NOTE = 4_000
SCORE_FIELDS = ("precision", "recall", "f1", "tp", "fp", "fn", "exact_match", "strict_exact_match")
manual_write_lock = threading.Lock()


class ManualReview(BaseModel):
    question_id: str
    decision: str = Field(pattern="^(correct|incorrect|auto)$")
    note: str = Field(default="", max_length=MAX_REVIEW_NOTE)

    @field_validator("question_id")
    @classmethod
    def non_empty_question_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question_id must be a non-empty string")
        return value.strip()


def find_runs_dir(explicit: str | None) -> Path | None:
    """Locate the ``results/runs`` directory.

    Search order: explicit flag, then walk upward from the script location
    looking for ``results/runs``, then the current working directory.
    """
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_dir() else None

    candidates: list[Path] = []
    for base in [HERE, *HERE.parents, Path.cwd()]:
        candidates.append(base / "results" / "runs")
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def find_matrices_dir(explicit: str | None, runs_dir: Path | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_dir() else None
    candidates: list[Path] = []
    if runs_dir is not None:
        candidates.append(runs_dir.parent / "matrices")
    for base in [HERE, *HERE.parents, Path.cwd()]:
        candidates.append(base / "results" / "matrices")
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def read_json(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return records


def preferred_report(run_path: Path) -> tuple[dict, bool]:
    manual = read_json(run_path / MANUAL_REPORT_FILE)
    return (manual, True) if manual is not None else (read_json(run_path / REPORT_FILE) or {}, False)


def resolve_run_path(runs_dir: Path, run_id: str) -> Path | None:
    run_path = (runs_dir / run_id).resolve()
    return run_path if run_path.parent == runs_dir and run_path.is_dir() else None


def aggregate(results: list[dict]) -> dict:
    evaluated = len(results)
    exact_matches = sum(bool(row.get("exact_match")) for row in results)
    strict_exact_matches = sum(bool(row.get("strict_exact_match")) for row in results)
    tp = sum(int(row.get("tp", 0)) for row in results)
    fp = sum(int(row.get("fp", 0)) for row in results)
    fn = sum(int(row.get("fn", 0)) for row in results)
    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if micro_precision + micro_recall else 0.0
    totals = {
        "duration_seconds": sum(float(row.get("duration_seconds", 0) or 0) for row in results),
        "input_tokens": sum(float(row.get("input_tokens", 0) or 0) for row in results),
        "output_tokens": sum(float(row.get("output_tokens", 0) or 0) for row in results),
        "tokens": sum(float(row.get("total_tokens", 0) or 0) for row in results),
        "reasoning_tokens": sum(float(row.get("reasoning_tokens", 0) or 0) for row in results),
        "cached_tokens": sum(float(row.get("cached_tokens", 0) or 0) for row in results),
        "cost": sum(float(row.get("cost", 0) or 0) for row in results),
        "prompt_chars": sum(float(row.get("prompt_chars", 0) or 0) for row in results),
    }
    call_totals = {
        key: sum(int(row.get(key, 0) or 0) for row in results)
        for key in (
            "tool_call_count",
            "executed_tool_call_count",
            "failed_tool_call_count",
            "empty_tool_call_count",
            "blocked_tool_call_count",
            "final_submission_count",
        )
    }
    def mean(key: str) -> float:
        return sum(float(row.get(key, 0) or 0) for row in results) / evaluated if evaluated else 0.0
    return {
        "questions_evaluated": evaluated,
        "exact_matches": exact_matches,
        "accuracy": exact_matches / evaluated if evaluated else 0.0,
        "strict_exact_matches": strict_exact_matches,
        "strict_accuracy": strict_exact_matches / evaluated if evaluated else 0.0,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision": mean("precision"),
        "macro_recall": mean("recall"),
        "macro_f1": mean("f1"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_duration_seconds": totals["duration_seconds"],
        "mean_duration_seconds": totals["duration_seconds"] / evaluated if evaluated else 0.0,
        "total_input_tokens": totals["input_tokens"],
        "total_output_tokens": totals["output_tokens"],
        "total_tokens": totals["tokens"],
        "total_reasoning_tokens": totals["reasoning_tokens"],
        "total_cached_tokens": totals["cached_tokens"],
        "mean_tokens": totals["tokens"] / evaluated if evaluated else 0.0,
        "total_cost": totals["cost"],
        "mean_cost": totals["cost"] / evaluated if evaluated else 0.0,
        "total_prompt_chars": totals["prompt_chars"],
        "mean_prompt_chars": totals["prompt_chars"] / evaluated if evaluated else 0.0,
        "total_tool_calls": call_totals["tool_call_count"],
        "mean_tool_calls": call_totals["tool_call_count"] / evaluated if evaluated else 0.0,
        "executed_tool_calls": call_totals["executed_tool_call_count"],
        "failed_tool_calls": call_totals["failed_tool_call_count"],
        "empty_tool_calls": call_totals["empty_tool_call_count"],
        "blocked_tool_calls": call_totals["blocked_tool_call_count"],
        "total_final_submissions": call_totals["final_submission_count"],
        "final_submission_rate": sum(bool(row.get("final_submission_count")) for row in results) / evaluated if evaluated else 0.0,
    }


def headline_metrics(metrics: dict) -> dict:
    keys = (
        "questions_evaluated", "exact_matches", "accuracy", "macro_f1", "micro_f1", "strict_accuracy",
        "total_duration_seconds", "total_tokens", "total_input_tokens", "total_output_tokens",
        "total_reasoning_tokens", "total_cached_tokens", "total_cost",
        "total_prompt_chars", "mean_prompt_chars", "total_tool_calls", "mean_tool_calls",
        "executed_tool_calls", "failed_tool_calls", "empty_tool_calls", "blocked_tool_calls",
        "total_final_submissions", "final_submission_rate",
    )
    return {key: metrics.get(key) for key in keys if key in metrics}


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_manual_artifacts(run_path: Path, rows: list[dict]) -> None:
    metrics = aggregate(rows)
    original_report = read_json(run_path / REPORT_FILE) or {}
    setup = dict(original_report.get("setup") or read_json(run_path / SETUP_FILE) or {})
    setup["metrics"] = metrics
    report = {**original_report, "setup": setup, "metrics": metrics, "results": rows, "metrics_source": "manual"}
    jsonl = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow(["metric", "value"])
    writer.writerows(sorted(metrics.items()))
    atomic_write(run_path / MANUAL_ANALYSIS_FILE, jsonl)
    atomic_write(run_path / MANUAL_REPORT_FILE, json.dumps(report, indent=2, sort_keys=True) + "\n")
    atomic_write(run_path / MANUAL_METRICS_FILE, csv_buffer.getvalue())


def validate_manual_review(payload: object) -> tuple[str, str, str]:
    try:
        review = ManualReview.model_validate(payload)
    except Exception as exc:
        raise ValueError(str(exc)) from exc
    return review.question_id, review.decision, review.note.strip()


def save_manual_review(run_path: Path, question_id: str, decision: str, note: str) -> None:
    automatic_rows = read_jsonl(run_path / ANALYSIS_FILE)
    if not automatic_rows:
        automatic_rows = (read_json(run_path / REPORT_FILE) or {}).get("results") or []
    if question_id not in {row.get("id") for row in automatic_rows}:
        raise KeyError("question not found")

    reviews = {
        row["id"]: row["manual_review"]
        for row in read_jsonl(run_path / MANUAL_ANALYSIS_FILE)
        if row.get("id") and isinstance(row.get("manual_review"), dict)
    }
    if decision == "auto":
        reviews.pop(question_id, None)
    else:
        reviews[question_id] = {
            "decision": decision,
            "note": note,
            "reviewed_at": datetime.now(UTC).isoformat(),
        }

    manual_paths = [run_path / MANUAL_ANALYSIS_FILE, run_path / MANUAL_REPORT_FILE, run_path / MANUAL_METRICS_FILE]
    if not reviews:
        for path in manual_paths:
            path.unlink(missing_ok=True)
        return

    rows = []
    for automatic in automatic_rows:
        row = dict(automatic)
        review = reviews.get(row.get("id"))
        if review:
            row["automatic_scoring"] = {field: automatic.get(field) for field in SCORE_FIELDS}
            auto_tp, auto_fp, auto_fn = (int(automatic.get(key, 0) or 0) for key in ("tp", "fp", "fn"))
            if review["decision"] == "correct":
                row.update(precision=1.0, recall=1.0, f1=1.0, tp=auto_tp + auto_fn, fp=0, fn=0, exact_match=True, strict_exact_match=True)
            else:
                row.update(precision=0.0, recall=0.0, f1=0.0, tp=0, fp=auto_tp + auto_fp, fn=auto_tp + auto_fn, exact_match=False, strict_exact_match=False)
            row["manual_review"] = review
        rows.append(row)
    write_manual_artifacts(run_path, rows)


def list_runs(runs_dir: Path) -> list[dict]:
    """Return lightweight metadata for every run folder (no heavy records)."""
    runs: list[dict] = []
    for entry in runs_dir.iterdir():
        if not entry.is_dir():
            continue
        report, is_manual = preferred_report(entry)
        setup = read_json(entry / SETUP_FILE) or report.get("setup") or {}
        config = setup.get("config", {})
        metrics = report.get("metrics") or setup.get("metrics") or {}
        runs.append(
            {
                "id": entry.name,
                "profile": setup.get("strategy") or setup.get("profile"),
                "context": setup.get("grounding") or setup.get("context"),
                "repeat_index": setup.get("repeat_index"),
                "model": config.get("model"),
                "status": setup.get("status"),
                "created_at": setup.get("created_at"),
                "question_count": setup.get("question_count"),
                "metrics": metrics,
                "metrics_source": "manual" if is_manual else "automatic",
                "config": config,
                "has_debug": (entry / DEBUG_FILE).exists(),
            }
        )
    # Real timestamped runs (id starts with a digit) first, newest first.
    runs.sort(key=lambda r: (r["id"][:1].isdigit(), r["id"]), reverse=True)
    return runs


def list_matrices(matrices_dir: Path | None) -> list[dict]:
    if matrices_dir is None:
        return []
    matrices: list[dict] = []
    for entry in matrices_dir.iterdir():
        if not entry.is_dir():
            continue
        report = read_json(entry / MATRIX_REPORT_FILE) or {}
        setup = read_json(entry / MATRIX_SETUP_FILE) or report.get("setup") or {}
        summary = report.get("summary") or {}
        matrices.append(
            {
                "id": entry.name,
                "status": setup.get("status"),
                "created_at": setup.get("created_at"),
                "models": setup.get("models") or [],
                "profiles": setup.get("strategies") or setup.get("profiles") or [],
                "contexts": setup.get("grounding") or setup.get("contexts") or [],
                "context_variants": setup.get("grounding_conditions") or setup.get("context_variants") or {},
                "is_ablation": len(setup.get("grounding") or setup.get("contexts") or []) > 1
                or bool(setup.get("grounding_conditions") or setup.get("context_variants")),
                "repeat": setup.get("repeat"),
                "workers": setup.get("workers"),
                "summary": summary,
            }
        )
    matrices.sort(key=lambda r: r["id"], reverse=True)
    return matrices


def load_run(runs_dir: Path, run_id: str) -> dict | None:
    """Return the full payload for one run: setup, report, records, gold queries."""
    run_path = resolve_run_path(runs_dir, run_id)
    if run_path is None:
        return None

    setup = read_json(run_path / SETUP_FILE) or {}
    report, is_manual = preferred_report(run_path)
    records = read_jsonl(run_path / DEBUG_FILE)
    if not records:
        # Fall back to compact rows so zero/dry runs still show something.
        records = read_jsonl(run_path / (MANUAL_ANALYSIS_FILE if is_manual else ANALYSIS_FILE))
    score_rows = {row.get("id"): row for row in report.get("results") or []}
    records = [{**record, **score_rows.get(record.get("id"), {})} for record in records]

    # Pull gold query text from each record's source .rq path when available.
    gold_queries: dict[str, str] = {}
    for rec in records:
        rid = rec.get("id")
        path = rec.get("path")
        if not rid or rid in gold_queries or not path:
            continue
        rq = Path(path)
        if rq.is_file():
            with suppress(OSError):
                gold_queries[rid] = rq.read_text(encoding="utf-8")

    return {
        "id": run_id,
        "setup": setup,
        "report": report,
        "records": records,
        "goldQueries": gold_queries,
        "metricsSource": "manual" if is_manual else "automatic",
    }


def resolve_matrix_run_path(runs_dir: Path, run_dir: str | None) -> Path | None:
    if not run_dir:
        return None
    path = Path(run_dir)
    if not path.is_absolute():
        path = runs_dir / path.name
    path = path.resolve()
    if path.parent != runs_dir or not path.is_dir():
        return None
    return path


def load_matrix(matrices_dir: Path | None, runs_dir: Path, matrix_id: str) -> dict | None:
    if matrices_dir is None:
        return None
    matrix_path = (matrices_dir / matrix_id).resolve()
    if matrix_path.parent != matrices_dir or not matrix_path.is_dir():
        return None
    setup = read_json(matrix_path / MATRIX_SETUP_FILE) or {}
    report = read_json(matrix_path / MATRIX_REPORT_FILE) or {}
    rows = read_jsonl(matrix_path / MATRIX_RESULTS_FILE) or report.get("results") or []
    effective_rows = []
    score_rows: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        run_path = resolve_matrix_run_path(runs_dir, row.get("run_dir"))
        child_report, _is_manual = preferred_report(run_path) if run_path else ({}, False)
        metrics = child_report.get("metrics") or row.get("metrics") or {}
        child_setup = read_json(run_path / SETUP_FILE) if run_path else {}
        effective = {
            **row,
            "profile": row.get("strategy") or row.get("profile") or (child_setup or {}).get("strategy") or (child_setup or {}).get("profile"),
            "context": row.get("grounding") or row.get("context") or (child_setup or {}).get("grounding") or (child_setup or {}).get("context") or "full",
            "use_core_schema": row.get("use_ontology_primer", row.get("use_core_schema")),
            "use_entity_indexing": row.get("use_entity_grounding", row.get("use_entity_indexing")),
            "metrics": metrics,
            **headline_metrics(metrics),
        }
        effective_rows.append(effective)
        key = (effective.get("model"), effective.get("profile"), effective.get("context"), effective.get("repeat_index"))
        score_rows[key] = {rec.get("id"): rec for rec in child_report.get("results") or [] if rec.get("id")}

    rich_questions = read_jsonl(matrix_path / MATRIX_QUESTIONS_FILE)
    question_results: list[dict] = []
    if rich_questions:
        runs_by_key = {
            (row.get("model"), row.get("strategy") or row.get("profile"), row.get("grounding") or row.get("context"), row.get("repeat_index")): row
            for row in effective_rows
        }
        for rec in rich_questions:
            key = (rec.get("model"), rec.get("strategy") or rec.get("profile"), rec.get("grounding") or rec.get("context"), rec.get("repeat_index"))
            row = runs_by_key.get(key, {})
            run_path = resolve_matrix_run_path(runs_dir, row.get("run_dir"))
            question_results.append(
                {
                    **rec,
                    **score_rows.get(key, {}).get(rec.get("id"), {}),
                    "run_id": run_path.name if run_path else None,
                }
            )
    else:
        for row in effective_rows:
            run_path = resolve_matrix_run_path(runs_dir, row.get("run_dir"))
            if run_path is None:
                continue
            child_report, _is_manual = preferred_report(run_path)
            for rec in child_report.get("results") or read_jsonl(run_path / ANALYSIS_FILE):
                question_results.append(
                    {
                        **rec,
                        "run_id": run_path.name,
                        "model": row.get("model"),
                        "profile": row.get("strategy") or row.get("profile"),
                        "context": row.get("grounding") or row.get("context"),
                        "repeat_index": row.get("repeat_index"),
                    }
                )
    return {
        "id": matrix_id,
        "setup": setup,
        "report": report,
        "rows": effective_rows,
        "questionResults": question_results,
    }


def create_app(runs_dir: Path, matrices_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="AKGAM Log Explorer", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def no_cache_and_limit_reviews(request: Request, call_next):
        if request.method == "POST":
            try:
                length = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"error": "invalid request size"}, status_code=400)
            if length <= 0 or length > MAX_REVIEW_BODY:
                return JSONResponse(
                    {"error": "invalid request size"},
                    status_code=413 if length > MAX_REVIEW_BODY else 400,
                )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    @app.get("/index.html", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(INDEX_HTML)

    @app.get("/api/runs")
    def runs() -> dict:
        return {"runs": list_runs(runs_dir)}

    @app.get("/api/matrices")
    def matrices() -> dict:
        return {"matrices": list_matrices(matrices_dir)}

    @app.get("/api/run/{run_id}")
    def run(run_id: str) -> dict:
        payload = load_run(runs_dir, run_id)
        if payload is None:
            raise HTTPException(404, "run not found")
        return payload

    @app.get("/api/matrix/{matrix_id}")
    def matrix(matrix_id: str) -> dict:
        payload = load_matrix(matrices_dir, runs_dir, matrix_id)
        if payload is None:
            raise HTTPException(404, "matrix not found")
        return payload

    @app.post("/api/run/{run_id}/manual-score")
    def manual_score(run_id: str, review: ManualReview) -> dict:
        run_path = resolve_run_path(runs_dir, run_id)
        if run_path is None:
            raise HTTPException(404, "run not found")
        try:
            with manual_write_lock:
                save_manual_review(run_path, review.question_id, review.decision, review.note.strip())
        except KeyError as exc:
            raise HTTPException(404, exc.args[0]) from exc
        return load_run(runs_dir, run_id) or {}

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve the AKGAM log explorer.")
    parser.add_argument("--port", type=int, default=8137)
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--matrices-dir", default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    runs_dir = find_runs_dir(args.runs_dir)
    if runs_dir is None:
        raise SystemExit(
            "Could not locate a results/runs directory. "
            "Pass --runs-dir /path/to/results/runs."
        )

    matrices_dir = find_matrices_dir(args.matrices_dir, runs_dir)
    url = f"http://127.0.0.1:{args.port}/"

    print("AKGAM log explorer")
    print(f"  runs:   {runs_dir}")
    print(f"  matrices: {matrices_dir or '(none found)'}")
    print(f"  serving {url}")
    print("  Ctrl-C to stop")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    uvicorn.run(create_app(runs_dir, matrices_dir), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
