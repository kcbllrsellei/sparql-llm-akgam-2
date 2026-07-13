from pathlib import Path

from akgam_text2sparql.artifacts import RunArtifacts, base_setup
from akgam_text2sparql.config import config_for_strategy
from akgam_text2sparql.evaluation import run_benchmark
from akgam_text2sparql.io import load_env_file, read_json, read_jsonl, write_json, write_jsonl
from akgam_text2sparql.sparql import CompetencyQuestion


def test_env_file_loads_missing_values_without_overwriting(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=file-key\nEXISTING=file-value\n", encoding="utf-8")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("EXISTING", "shell-value")

    load_env_file(env_file)

    assert __import__("os").environ["OPENROUTER_API_KEY"] == "file-key"
    assert __import__("os").environ["EXISTING"] == "shell-value"


def test_artifacts_write_setup_report_and_manifest(tmp_path) -> None:
    artifacts = RunArtifacts(tmp_path)
    config = config_for_strategy("direct_generation")
    setup = base_setup(
        strategy="direct_generation",
        config=config,
        run_dir=tmp_path,
        query_root=Path("/queries"),
        question_count=1,
        triple_count=550061,
        paths={"schema": None},
        extra={"openrouter_api_key_present": False},
    )
    setup["status"] = "completed"
    artifacts.write_setup(setup)
    artifacts.append_question(
        {"id": "q1", "prompt": "debug"},
        {
            "id": "q1",
            "exact_match": True,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "gold_row_count": 1,
            "generated_row_count": 1,
        },
    )
    analysis = read_jsonl(artifacts.analysis_path)
    debug = read_jsonl(artifacts.debug_path)
    artifacts.write_report(setup, analysis, debug)

    assert artifacts.setup_json_path.exists()
    assert artifacts.report_json_path.exists()
    assert artifacts.metrics_csv_path.exists()
    assert artifacts.manifest_path.exists()


def test_gold_resume_skips_completed_question(tmp_path, monkeypatch) -> None:
    q1 = CompetencyQuestion("documentation/q1", Path("q1.rq"), "documentation", "Question 1?", "SELECT ?x WHERE { ?x ?p ?o }")
    q2 = CompetencyQuestion("documentation/q2", Path("q2.rq"), "documentation", "Question 2?", "SELECT ?x WHERE { ?x ?p ?o }")
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    write_jsonl(output_dir / "analysis_results.jsonl", [{"id": q1.id}])
    write_jsonl(output_dir / "debug_questions.jsonl", [{"id": q1.id}])
    write_json(output_dir / "run_setup.json", {"prompt_hashes": {q1.id: "hash-1"}, "duration_seconds": 12.0})

    monkeypatch.setattr("akgam_text2sparql.evaluation.load_competency_questions", lambda _root: [q1, q2])
    monkeypatch.setattr("akgam_text2sparql.evaluation.preflight_endpoint", lambda endpoint, timeout: {"ok": True, "triple_count": 550061})
    monkeypatch.setattr(
        "akgam_text2sparql.evaluation.get_gold_response",
        lambda question, endpoint, timeout, cache: {
            "ok": True,
            "result": {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"value": "https://w3id.org/ZorroOntology#A"}}]}},
        },
    )

    result = run_benchmark(
        strategy="direct_generation",
        config=config_for_strategy("direct_generation"),
        query_root=Path("/unused"),
        output_dir=output_dir,
        gold_cache_path=tmp_path / "gold_cache.json",
        max_questions=None,
        dry_run_gold=True,
        resume=True,
    )

    assert result["setup"]["question_count"] == 2
    assert [row["id"] for row in read_jsonl(output_dir / "analysis_results.jsonl")] == [q1.id, q2.id]
    assert read_json(output_dir / "run_setup.json")["prompt_hashes"][q1.id] == "hash-1"
