from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import requests
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from pydantic import SecretStr

from .config import ExperimentConfig
from .io import to_jsonable
from .prompts import render_system_prompt
from .sparql import ensure_endpoint_comment, execute_sparql, extract_candidate_sparql


def preflight_openrouter(config: ExperimentConfig, *, check_model: bool) -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY must be set to run an OpenRouter-backed AKGAM benchmark.")
    if not check_model:
        return
    model_id = config.model.removeprefix("openrouter/")
    response = requests.get("https://openrouter.ai/api/v1/models", timeout=20)
    response.raise_for_status()
    payload = response.json()
    known_ids = {item.get("id") for item in payload.get("data", []) if isinstance(item, dict)}
    if model_id not in known_ids:
        raise RuntimeError(f"OpenRouter model {model_id!r} was not found in /api/v1/models.")


def load_chat_model(config: ExperimentConfig) -> Any:
    headers = {}
    if os.getenv("OPENROUTER_HTTP_REFERER"):
        headers["HTTP-Referer"] = os.getenv("OPENROUTER_HTTP_REFERER")
    if os.getenv("OPENROUTER_TITLE"):
        headers["X-Title"] = os.getenv("OPENROUTER_TITLE")
    return ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        model=config.model.removeprefix("openrouter/"),
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        api_key=SecretStr(os.getenv("OPENROUTER_API_KEY") or ""),
        timeout=config.llm_timeout,
        default_headers=headers or None,
        # OpenRouter reasoning control. effort="high" forces thinking ON for every
        # model, overriding each model's divergent default (DeepSeek/MiMo off, GLM on).
        extra_body={"reasoning": {"effort": config.reasoning_effort}},
    )


def run_direct_generation(
    *,
    config: ExperimentConfig,
    prompt: str,
    timeout: float,
) -> dict[str, Any]:
    llm = load_chat_model(config)
    messages: list[Any] = [
        SystemMessage(content=render_system_prompt(config.endpoint_url)),
        HumanMessage(content=prompt),
    ]
    started = time.perf_counter()
    try:
        response = llm.invoke(messages)
    except Exception as exc:
        return {
            "response_text": None,
            "generated_query": None,
            "generated_endpoint": config.endpoint_url,
            "execution_response": {"ok": False, "error": "No SPARQL query was generated"},
            "attempts": [{"error": str(exc), "duration_seconds": time.perf_counter() - started}],
        }
    response_text = message_text(response)
    candidate = extract_candidate_sparql(response_text, config.endpoint_url)
    query = candidate["query"]
    endpoint = candidate["endpoint_url"] or config.endpoint_url
    warning = None
    if query and "#+ endpoint:" not in query:
        warning = "generated query omitted endpoint comment; evaluator used configured AKGAM endpoint"
        query = ensure_endpoint_comment(query, endpoint)
    execution_response = (
        execute_sparql(query, endpoint=endpoint, timeout=timeout)
        if query
        else {"ok": False, "error": "No SPARQL query could be extracted from the model response."}
    )

    return {
        "response_text": response_text,
        "generated_query": query,
        "generated_endpoint": endpoint,
        "execution_response": execution_response,
        "attempts": [{
            "response_text": response_text,
            "candidate_query": query,
            "endpoint": endpoint,
            "warnings": [warning] if warning else [],
            "duration_seconds": time.perf_counter() - started,
            "token_usage": token_usage(response),
            "message": serialize_message(response),
        }],
    }


def run_agentic_exploration(
    *,
    config: ExperimentConfig,
    prompt: str,
    timeout: float,
) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    final_submissions: list[dict[str, Any]] = []

    def run_sparql_query(query: str) -> dict[str, Any]:
        """Explore or verify an AKGAM SPARQL query against GraphDB and return truncated results."""
        if len(tool_calls) >= config.max_tool_calls:
            response = {
                "ok": False,
                "endpoint": config.endpoint_url,
                "error": f"Maximum tool calls reached ({config.max_tool_calls}). Do not call tools again.",
                "tool_call_limit": config.max_tool_calls,
                "tool_calls_used": len(tool_calls),
                "tool_calls_remaining": 0,
            }
            tool_calls.append(
                {"query": query, "response": response, "full_response": response, "executed": False}
            )
            return response

        full_response = execute_sparql(query, endpoint=config.endpoint_url, timeout=timeout)
        response = truncate_tool_response(full_response)
        calls_used = len(tool_calls) + 1
        remaining = max(config.max_tool_calls - calls_used, 0)
        response.update({"tool_call_limit": config.max_tool_calls, "tool_calls_used": calls_used, "tool_calls_remaining": remaining})
        warning = tool_call_warning(remaining)
        if warning:
            response["tool_call_warning"] = warning
        tool_calls.append({"query": query, "response": response, "full_response": full_response, "executed": True})
        return response

    def submit_final_query(query: str) -> dict[str, Any]:
        """Submit the final AKGAM SPARQL answer query to be evaluated."""
        if final_submissions:
            return {"ok": False, "error": "The final query was already submitted."}
        full_response = execute_sparql(query, endpoint=config.endpoint_url, timeout=timeout)
        response = truncate_tool_response(full_response)
        response["submitted_final_query"] = True
        final_submissions.append({"query": query, "response": response, "full_response": full_response})
        return response

    llm = load_chat_model(config)
    system_prompt = render_system_prompt(config.endpoint_url) + agentic_exploration_prompt(config)
    agent = create_agent(model=llm, tools=[run_sparql_query, submit_final_query], system_prompt=system_prompt)
    recursion_error = None
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"recursion_limit": max((config.max_tool_calls * 4) + 10, 50)},
        )
    except GraphRecursionError as exc:
        recursion_error = str(exc)
        response = {"messages": []}
    except Exception as exc:
        recursion_error = str(exc)
        response = {"messages": []}
    final_query_call = final_submissions[0] if final_submissions else None
    return {
        "response_text": final_message_text(response),
        "generated_query": final_query_call["query"] if final_query_call else None,
        "generated_endpoint": config.endpoint_url,
        "execution_response": final_query_call["full_response"] if final_query_call else {"ok": False, "error": "No final query submitted"},
        "attempts": [],
        "tool_calls": tool_calls,
        "final_submissions": final_submissions,
        "agent_error": recursion_error,
        "agent_messages": [serialize_message(message) for message in response.get("messages", [])],
    }


def agentic_exploration_prompt(config: ExperimentConfig) -> str:
    return f"""

Agentic exploration mode is enabled.
- Use `run_sparql_query` only for exploration, verification, or query improvement. You may call it up to {config.max_tool_calls} times.
- Keep exploring and verifying as needed: inspect available classes, predicates, labels, counts, example rows, and intermediate result shapes.
- Balance exploration with iterative improvement: after each result, decide whether to verify, revise, or finalize the query.
- If verification confirms the answer, stop exploring.
- Call `submit_final_query` exactly once with the final SPARQL query that should be evaluated.
- After `submit_final_query`, stop calling tools and provide no prose beyond the final query if a text response is required.
"""


def tool_call_warning(remaining: int) -> str | None:
    # Stay quiet while there is plenty of budget so exploration/iteration is not discouraged;
    # only nudge toward finalizing as the budget runs low. submit_final_query is not counted here.
    if remaining == 3:
        return "3 run_sparql_query calls left — keep exploring or verifying, then finalize when confident."
    if remaining == 1:
        return "1 run_sparql_query call left — use it to confirm, then call submit_final_query."
    return None


def truncate_tool_response(response: dict[str, Any], row_limit: int = 30) -> dict[str, Any]:
    result = response.get("result")
    if not response.get("ok") or not isinstance(result, dict):
        return response
    bindings = result.get("results", {}).get("bindings")
    if not isinstance(bindings, list):
        return response
    total = len(bindings)
    truncated = {**response, "result": {**result, "results": {**result.get("results", {})}}}
    truncated["result"]["results"]["bindings"] = bindings[:row_limit]
    truncated["result"]["results_truncated"] = total > row_limit
    truncated["result"]["total_result_count"] = total
    truncated["result"]["returned_result_count"] = min(total, row_limit)
    if total > row_limit:
        truncated["result"]["truncation_note"] = (
            f"Display cap only: showing {row_limit} of {total} rows so the context stays small. "
            f"The query actually returns all {total} rows. Do NOT add LIMIT to your final query "
            "unless the question explicitly asks for a top-N."
        )
    return truncated


def token_usage(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return to_jsonable(usage)
    metadata = getattr(response, "response_metadata", None) or {}
    return to_jsonable(metadata.get("token_usage"))


def final_message_text(agent_response: dict[str, Any] | None) -> str | None:
    if not agent_response:
        return None
    messages = agent_response.get("messages") or []
    if not messages:
        return None
    return message_text(messages[-1])


def message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return "".join(str(item if isinstance(item, str) else item.get("text", "")) for item in content).strip()
    return "" if content is None else str(content)


def serialize_message(message: Any) -> dict[str, Any]:
    payload = {
        "type": getattr(message, "type", message.__class__.__name__),
        "name": getattr(message, "name", None),
        "content": getattr(message, "content", None),
        "tool_calls": getattr(message, "tool_calls", None),
        "additional_kwargs": getattr(message, "additional_kwargs", None),
        "response_metadata": getattr(message, "response_metadata", None),
        "usage_metadata": getattr(message, "usage_metadata", None),
    }
    return {key: to_jsonable(value) for key, value in payload.items() if value}
