from __future__ import annotations

from typing import Any

USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens", "cached_tokens", "cost")


def empty_usage() -> dict[str, float]:
    return {key: 0.0 for key in USAGE_KEYS}


def summarize_generation_usage(generation: dict[str, Any]) -> dict[str, float]:
    usage = empty_usage()
    for attempt in generation.get("attempts") or []:
        message = attempt.get("message")
        if message:
            add_message_usage(usage, message)
        elif attempt.get("token_usage"):
            add_token_usage(usage, attempt["token_usage"])
    for message in generation.get("agent_messages") or []:
        add_message_usage(usage, message)
    return usage


def add_message_usage(total: dict[str, float], message: dict[str, Any]) -> None:
    usage = message.get("usage_metadata") or {}
    provider_usage = (message.get("response_metadata") or {}).get("token_usage") or {}
    add_token_usage(total, usage or provider_usage)
    total["cost"] += number(provider_usage.get("cost") or (provider_usage.get("cost_details") or {}).get("upstream_inference_cost"))
    prompt_details = provider_usage.get("prompt_tokens_details") or {}
    total["cached_tokens"] += number(prompt_details.get("cached_tokens"))


def add_token_usage(total: dict[str, float], usage: dict[str, Any]) -> None:
    total["input_tokens"] += number(usage.get("input_tokens") or usage.get("prompt_tokens"))
    total["output_tokens"] += number(usage.get("output_tokens") or usage.get("completion_tokens"))
    total["total_tokens"] += number(usage.get("total_tokens"))
    output_details = usage.get("output_token_details") or usage.get("completion_tokens_details") or {}
    input_details = usage.get("input_token_details") or usage.get("prompt_tokens_details") or {}
    total["reasoning_tokens"] += number(output_details.get("reasoning") or output_details.get("reasoning_tokens"))
    total["cached_tokens"] += number(input_details.get("cache_read") or input_details.get("cached_tokens"))


def number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
