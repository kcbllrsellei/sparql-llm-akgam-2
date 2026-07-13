from pathlib import Path

from akgam_text2sparql.config import GROUNDING_CONDITIONS, config_for_strategy
from akgam_text2sparql.evaluation import gold_cache_key, is_empty_tool_response, run_benchmark
from akgam_text2sparql.io import read_jsonl, write_json, write_jsonl
from akgam_text2sparql.matrix import build_matrix_jobs, parse_models, run_matrix, split_csv
from akgam_text2sparql.sparql import CompetencyQuestion, aggregate
from akgam_text2sparql.usage import summarize_generation_usage


def test_model_list_parsing_normalizes_openrouter_ids() -> None:
    assert split_csv(" a, b ,, c ") == ["a", "b", "c"]
    assert parse_models("deepseek/deepseek-v4-flash,openrouter/minimax/minimax-m3") == [
        "openrouter/deepseek/deepseek-v4-flash",
        "openrouter/minimax/minimax-m3",
    ]
    assert config_for_strategy("direct_generation", model="xiaomi/mimo-v2.5").model == "openrouter/xiaomi/mimo-v2.5"


def test_empty_tool_metric_ignores_non_select_results() -> None:
    assert is_empty_tool_response({"response": {"ok": True, "result": {"results": {"bindings": []}}}})
    assert not is_empty_tool_response({"response": {"ok": True, "result": "ASK result"}})


def test_matrix_job_expansion_names_runs() -> None:
    jobs = build_matrix_jobs(
        matrix_id="20260101T000000Z",
        models=["openrouter/deepseek/deepseek-v4-flash"],
        strategies=["agentic_exploration"],
        grounding=list(GROUNDING_CONDITIONS),
        repeat=1,
        runs_dir=Path("runs"),
    )

    assert len(jobs) == 8
    assert jobs[0].output_dir == Path("runs/20260101T000000Z-agentic_exploration-none-openrouter-deepseek-deepseek-v4-flash-rep1")
    assert jobs[-1].grounding == "full"

    scaled = build_matrix_jobs(
        matrix_id="x",
        models=["model-a", "model-b"],
        strategies=["agentic_exploration"],
        grounding=list(GROUNDING_CONDITIONS),
        repeat=2,
    )
    assert len(scaled) == 32


def test_usage_summarizer_reads_direct_and_iterative_messages() -> None:
    generation = {
        "attempts": [
            {
                "message": {
                    "usage_metadata": {
                        "input_tokens": 10,
                        "output_tokens": 4,
                        "total_tokens": 14,
                        "output_token_details": {"reasoning": 2},
                    },
                    "response_metadata": {"token_usage": {"cost": 0.03, "prompt_tokens_details": {"cached_tokens": 3}}},
                }
            }
        ],
        "agent_messages": [
            {
                "usage_metadata": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
                "response_metadata": {"token_usage": {"cost": 0.07}},
            }
        ],
    }

    usage = summarize_generation_usage(generation)

    assert usage["input_tokens"] == 30
    assert usage["output_tokens"] == 9
    assert usage["total_tokens"] == 39
    assert usage["reasoning_tokens"] == 2
    assert usage["cached_tokens"] == 3
    assert usage["cost"] == 0.1


def test_aggregate_includes_time_tokens_and_cost() -> None:
    metrics = aggregate(
        [
            {"exact_match": True, "strict_exact_match": True, "precision": 1, "recall": 1, "f1": 1, "tp": 1, "duration_seconds": 2, "total_tokens": 10, "cost": 0.5, "tool_call_count": 1, "executed_tool_call_count": 1, "final_submission_count": 1},
            {"exact_match": False, "precision": 0, "recall": 0, "f1": 0, "fn": 1, "duration_seconds": 4, "total_tokens": 20, "cost": 0.25, "tool_call_count": 5, "executed_tool_call_count": 3, "failed_tool_call_count": 1, "empty_tool_call_count": 2, "blocked_tool_call_count": 2},
        ]
    )

    assert metrics["accuracy"] == 0.5
    assert metrics["total_duration_seconds"] == 6
    assert metrics["mean_duration_seconds"] == 3
    assert metrics["total_tokens"] == 30
    assert metrics["total_cost"] == 0.75
    assert metrics["final_submission_rate"] == 0.5
    assert metrics["total_tool_calls"] == 6
    assert metrics["executed_tool_calls"] == 4
    assert metrics["failed_tool_calls"] == 1
    assert metrics["empty_tool_calls"] == 2
    assert metrics["blocked_tool_calls"] == 2


def test_matrix_writes_parent_artifacts(tmp_path, monkeypatch) -> None:
    from akgam_text2sparql import matrix as matrix_module

    monkeypatch.setattr(matrix_module, "warm_gold_cache", lambda **_kwargs: {"question_count": 1, "updated_gold_answers": 0, "triple_count": 1})

    def fake_job(**kwargs):
        job = kwargs["job"]
        write_jsonl(
            job.output_dir / "analysis_results.jsonl",
            [{"index": 1, "id": "q1", "group": "test", "question": "Question?", "exact_match": True, "f1": 1.0}],
        )
        return {
            "model": job.model,
            "strategy": job.strategy,
            "grounding": job.grounding,
            "repeat_index": job.repeat_index,
            "run_dir": str(job.output_dir),
            "status": "completed",
            "metrics": {"accuracy": 1.0, "macro_f1": 1.0, "micro_f1": 1.0, "total_tokens": 12, "total_cost": 0.01},
            "accuracy": 1.0,
            "macro_f1": 1.0,
            "micro_f1": 1.0,
            "total_tokens": 12,
            "total_cost": 0.01,
        }

    monkeypatch.setattr(matrix_module, "run_matrix_job", fake_job)
    matrix_dir = tmp_path / "matrix"

    result = run_matrix(
        models=["deepseek/deepseek-v4-flash"],
        strategies=["direct_generation", "agentic_exploration"],
        grounding=["full"],
        repeat=2,
        workers=3,
        config_overrides={"endpoint_url": "http://endpoint"},
        output_dir=matrix_dir,
        docs_path=tmp_path / "docs.jsonl",
        entities_path=tmp_path / "entities.jsonl",
        gold_cache_path=tmp_path / "gold.json",
    )

    assert len(result["results"]) == 4
    assert result["summary"]["completed"] == 4
    assert (matrix_dir / "matrix_setup.json").exists()
    assert (matrix_dir / "matrix_results.jsonl").exists()
    assert (matrix_dir / "matrix_report.json").exists()
    assert (matrix_dir / "matrix_questions.csv").exists()
    question_rows = read_jsonl(matrix_dir / "matrix_questions.jsonl")
    assert len(question_rows) == 4
    assert {row["grounding"] for row in question_rows} == {"full"}


def test_gold_cache_is_not_rewritten_when_answer_exists(tmp_path, monkeypatch) -> None:
    q1 = CompetencyQuestion("group/q1", Path("q1.rq"), "group", "Question?", "SELECT ?x WHERE { ?x ?p ?o }")
    gold_cache_path = tmp_path / "gold.json"
    write_json(
        gold_cache_path,
        {
            "_dataset_fingerprint": "1",
            gold_cache_key("http://endpoint", q1): {
                "response": {"ok": True, "result": {"head": {"vars": ["x"]}, "results": {"bindings": []}}}
            },
        },
    )

    monkeypatch.setattr("akgam_text2sparql.evaluation.load_competency_questions", lambda _root: [q1])
    monkeypatch.setattr("akgam_text2sparql.evaluation.preflight_endpoint", lambda endpoint, timeout: {"ok": True, "triple_count": 1})
    monkeypatch.setattr(
        "akgam_text2sparql.evaluation.write_json",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("gold cache should not be rewritten")),
    )

    result = run_benchmark(
        strategy="direct_generation",
        config=config_for_strategy("direct_generation", endpoint_url="http://endpoint"),
        query_root=tmp_path,
        output_dir=tmp_path / "run",
        gold_cache_path=gold_cache_path,
        dry_run_gold=True,
    )

    assert result["setup"]["metrics"] == {}
