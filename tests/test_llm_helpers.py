from akgam_text2sparql.config import config_for_strategy
from akgam_text2sparql.llm import (
    agentic_exploration_prompt,
    run_agentic_exploration,
    run_direct_generation,
    truncate_tool_response,
)


def test_tool_results_are_truncated_without_changing_the_total() -> None:
    response = {
        "ok": True,
        "result": {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"value": str(i)}} for i in range(35)]}},
    }

    result = truncate_tool_response(response)

    assert len(result["result"]["results"]["bindings"]) == 30
    assert result["result"]["total_result_count"] == 35
    assert "Display cap only" in result["result"]["truncation_note"]


def test_agentic_exploration_scores_only_the_first_final_submission(monkeypatch) -> None:
    class FakeAgent:
        def __init__(self, tools):
            self.tools = {tool.__name__: tool for tool in tools}

        def invoke(self, *_args, **_kwargs):
            self.tools["run_sparql_query"]("SELECT * WHERE { ?s ?p ?o }")
            self.tools["submit_final_query"]("SELECT * WHERE { ?s a :Final }")
            assert not self.tools["submit_final_query"]("SELECT * WHERE { ?s a :Ignored }")["ok"]
            return {"messages": []}

    monkeypatch.setattr("akgam_text2sparql.llm.create_agent", lambda **kwargs: FakeAgent(kwargs["tools"]))
    monkeypatch.setattr("akgam_text2sparql.llm.load_chat_model", lambda _config: object())
    monkeypatch.setattr(
        "akgam_text2sparql.llm.execute_sparql",
        lambda query, **_kwargs: {"ok": True, "query": query, "result": {"head": {"vars": []}, "results": {"bindings": []}}},
    )

    result = run_agentic_exploration(config=config_for_strategy("agentic_exploration"), prompt="prompt", timeout=1)

    assert result["generated_query"] == "SELECT * WHERE { ?s a :Final }"
    assert len(result["final_submissions"]) == 1


def test_agentic_exploration_requires_final_submission(monkeypatch) -> None:
    class FakeAgent:
        def invoke(self, *_args, **_kwargs):
            return {"messages": []}

    monkeypatch.setattr("akgam_text2sparql.llm.create_agent", lambda **_kwargs: FakeAgent())
    monkeypatch.setattr("akgam_text2sparql.llm.load_chat_model", lambda _config: object())

    result = run_agentic_exploration(config=config_for_strategy("agentic_exploration"), prompt="prompt", timeout=1)

    assert result["generated_query"] is None
    assert result["execution_response"]["error"] == "No final query submitted"
    assert "submit_final_query" in agentic_exploration_prompt(config_for_strategy("agentic_exploration"))


def test_direct_generation_records_model_errors(monkeypatch) -> None:
    class FailingModel:
        def invoke(self, _messages):
            raise TimeoutError("model timed out")

    monkeypatch.setattr("akgam_text2sparql.llm.load_chat_model", lambda _config: FailingModel())
    result = run_direct_generation(config=config_for_strategy("direct_generation"), prompt="prompt", timeout=1)

    assert result["generated_query"] is None
    assert "model timed out" in result["attempts"][0]["error"]
