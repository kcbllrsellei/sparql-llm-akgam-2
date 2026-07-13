import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SPEC = importlib.util.spec_from_file_location("akgam_log_explorer", Path(__file__).parents[1] / "tools/log-explorer/serve.py")
assert SPEC and SPEC.loader
log_explorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(log_explorer)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def make_run(runs_dir: Path) -> tuple[Path, list[dict]]:
    run = runs_dir / "run-1"
    run.mkdir(parents=True)
    rows = [
        {"id": "q1", "question": "One?", "precision": 0.5, "recall": 0.5, "f1": 0.5, "tp": 1, "fp": 1, "fn": 1, "exact_match": False, "strict_exact_match": False},
        {"id": "q2", "question": "Two?", "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 1, "fn": 2, "exact_match": False, "strict_exact_match": False},
    ]
    setup = {"strategy": "direct_generation", "grounding": "full", "config": {"model": "test/model"}, "status": "completed", "question_count": 2}
    write_json(run / "run_setup.json", setup)
    write_jsonl(run / "analysis_results.jsonl", rows)
    write_jsonl(run / "debug_questions.jsonl", [{**row, "generated_query": "SELECT * WHERE {}", "generated_ok": True} for row in rows])
    write_json(run / "report.json", {"setup": setup, "metrics": log_explorer.aggregate(rows), "results": rows, "debug_record_count": 2})
    (run / "metrics.csv").write_text("metric,value\n", encoding="utf-8")
    return run, rows


def test_manual_review_writes_separate_preferred_artifacts_and_clears(tmp_path) -> None:
    run, automatic_rows = make_run(tmp_path)
    automatic_before = {name: (run / name).read_bytes() for name in ("analysis_results.jsonl", "report.json", "metrics.csv")}

    log_explorer.save_manual_review(run, "q1", "correct", "Semantically equivalent answer")
    manual = log_explorer.read_json(run / "manual_report.json")
    assert manual["metrics_source"] == "manual"
    assert manual["results"][0]["f1"] == 1.0
    assert manual["results"][0]["automatic_scoring"]["f1"] == 0.5
    assert manual["results"][0]["manual_review"]["note"] == "Semantically equivalent answer"
    assert manual["results"][1] == automatic_rows[1]
    assert (run / "manual_metrics.csv").read_text().startswith("metric,value")
    assert log_explorer.preferred_report(run)[1] is True

    log_explorer.save_manual_review(run, "q1", "incorrect", "Reviewed again")
    assert log_explorer.read_json(run / "manual_report.json")["results"][0]["f1"] == 0.0
    log_explorer.save_manual_review(run, "q2", "correct", "False negative")
    log_explorer.save_manual_review(run, "q1", "auto", "")
    assert log_explorer.read_json(run / "manual_report.json")["results"][1]["manual_review"]["decision"] == "correct"
    log_explorer.save_manual_review(run, "q2", "auto", "")

    assert not any((run / name).exists() for name in ("manual_analysis_results.jsonl", "manual_report.json", "manual_metrics.csv"))
    assert log_explorer.preferred_report(run)[1] is False
    assert {name: (run / name).read_bytes() for name in automatic_before} == automatic_before


def test_manual_metrics_are_preferred_by_run_and_matrix_views(tmp_path) -> None:
    runs = tmp_path / "runs"
    run, _rows = make_run(runs)
    log_explorer.save_manual_review(run, "q1", "correct", "Accepted")

    listed = log_explorer.list_runs(runs)[0]
    loaded = log_explorer.load_run(runs.resolve(), run.name)
    assert listed["metrics_source"] == "manual"
    assert loaded["metricsSource"] == "manual"
    assert loaded["records"][0]["manual_review"]["decision"] == "correct"

    matrices = tmp_path / "matrices"
    matrix = matrices / "matrix-1"
    matrix.mkdir(parents=True)
    row = {"model": "test/model", "strategy": "direct_generation", "grounding": "full", "repeat_index": 1, "run_dir": str(run), "metrics": {"macro_f1": 0.0}}
    write_jsonl(matrix / "matrix_results.jsonl", [row])
    write_json(matrix / "matrix_setup.json", {})
    write_json(matrix / "matrix_report.json", {"summary": {}, "results": [row]})
    loaded_matrix = log_explorer.load_matrix(matrices, runs.resolve(), matrix.name)
    assert loaded_matrix["rows"][0]["macro_f1"] == log_explorer.read_json(run / "manual_report.json")["metrics"]["macro_f1"]
    assert loaded_matrix["questionResults"][0]["f1"] == 1.0


def test_ablation_matrix_discovery_and_rich_question_loading(tmp_path) -> None:
    runs = tmp_path / "runs"
    run, _rows = make_run(runs)
    setup = log_explorer.read_json(run / "run_setup.json")
    setup["grounding"] = "none"
    setup["config"].update(
        {
            "max_tool_calls": 30,
            "use_ontology_primer": False,
            "use_schema_retrieval": False,
            "use_entity_grounding": False,
        }
    )
    write_json(run / "run_setup.json", setup)

    matrices = tmp_path / "matrices"
    matrix = matrices / "ablation"
    matrix.mkdir(parents=True)
    matrix_setup = {
        "status": "completed",
        "models": ["test/model"],
        "strategies": ["agentic_exploration"],
        "grounding": ["none", "full"],
        "grounding_conditions": {
            "none": {
                "use_ontology_primer": False,
                "use_schema_retrieval": False,
                "use_entity_grounding": False,
            },
            "full": {
                "use_ontology_primer": True,
                "use_schema_retrieval": True,
                "use_entity_grounding": True,
            },
        },
        "config_overrides": {"max_tool_calls": 30},
    }
    row = {
        "model": "test/model",
        "strategy": "agentic_exploration",
        "grounding": "none",
        "repeat_index": 1,
        "run_dir": str(run),
        "status": "completed",
        "use_ontology_primer": False,
        "use_schema_retrieval": False,
        "use_entity_grounding": False,
    }
    rich = {
        "id": "q1",
        "question": "One?",
        "model": "test/model",
        "strategy": "agentic_exploration",
        "grounding": "none",
        "repeat_index": 1,
        "prompt_chars": 1234,
        "retrieved_schema_doc_count": 0,
        "retrieved_entity_match_count": 0,
        "tool_call_count": 6,
        "executed_tool_call_count": 6,
        "failed_tool_call_count": 0,
        "empty_tool_call_count": 1,
        "blocked_tool_call_count": 0,
        "final_submission_count": 1,
        "total_tokens": 456,
        "cost": 0.001,
        "agent_error": None,
    }
    write_json(matrix / "matrix_setup.json", matrix_setup)
    write_jsonl(matrix / "matrix_results.jsonl", [row])
    write_jsonl(matrix / "matrix_questions.jsonl", [rich])

    listed = log_explorer.list_matrices(matrices)[0]
    assert listed["is_ablation"] is True
    assert listed["contexts"] == ["none", "full"]
    assert log_explorer.list_runs(runs)[0]["context"] == "none"
    loaded = log_explorer.load_matrix(matrices.resolve(), runs.resolve(), matrix.name)
    question = loaded["questionResults"][0]
    assert question["run_id"] == run.name
    assert question["grounding"] == "none"
    assert question["prompt_chars"] == 1234
    assert question["tool_call_count"] == 6
    assert question["empty_tool_call_count"] == 1
    assert question["final_submission_count"] == 1


def test_aggregate_preserves_exploration_metrics() -> None:
    rows = [
        {
            "precision": 1,
            "recall": 1,
            "f1": 1,
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "exact_match": True,
            "strict_exact_match": True,
            "prompt_chars": 100,
            "tool_call_count": 6,
            "executed_tool_call_count": 5,
            "failed_tool_call_count": 1,
            "empty_tool_call_count": 2,
            "blocked_tool_call_count": 1,
            "final_submission_count": 1,
        },
        {
            "precision": 0,
            "recall": 0,
            "f1": 0,
            "tp": 0,
            "fp": 0,
            "fn": 1,
            "exact_match": False,
            "strict_exact_match": False,
            "prompt_chars": 200,
            "tool_call_count": 2,
            "executed_tool_call_count": 2,
            "failed_tool_call_count": 0,
            "empty_tool_call_count": 0,
            "blocked_tool_call_count": 0,
            "final_submission_count": 0,
        },
    ]
    metrics = log_explorer.aggregate(rows)
    assert metrics["total_tool_calls"] == 8
    assert metrics["mean_tool_calls"] == 4
    assert metrics["failed_tool_calls"] == 1
    assert metrics["empty_tool_calls"] == 2
    assert metrics["blocked_tool_calls"] == 1
    assert metrics["final_submission_rate"] == 0.5
    assert metrics["mean_prompt_chars"] == 150


def test_manual_review_rejects_invalid_input_and_oversized_requests(tmp_path) -> None:
    run, _rows = make_run(tmp_path)
    with pytest.raises(ValueError, match="decision"):
        log_explorer.validate_manual_review({"question_id": "q1", "decision": "maybe"})
    with pytest.raises(ValueError, match="at most"):
        log_explorer.validate_manual_review({"question_id": "q1", "decision": "correct", "note": "x" * 4001})
    with pytest.raises(KeyError, match="question not found"):
        log_explorer.save_manual_review(run, "missing", "correct", "")
    assert log_explorer.resolve_run_path(tmp_path.resolve(), "../outside") is None

    client = TestClient(log_explorer.create_app(tmp_path.resolve()))
    saved = client.post(
        "/api/run/run-1/manual-score",
        json={"question_id": "q1", "decision": "correct", "note": "Reviewed"},
    )
    assert saved.status_code == 200
    assert saved.json()["records"][0]["manual_review"]["decision"] == "correct"

    response = client.post(
        "/api/run/run-1/manual-score",
        content=b"x" * (log_explorer.MAX_REVIEW_BODY + 1),
        headers={"Content-Length": str(log_explorer.MAX_REVIEW_BODY + 1)},
    )
    assert response.status_code == 413
