from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from SPARQLWrapper import JSON, POST, TURTLE, SPARQLWrapper

from .config import DEFAULT_ENDPOINT_URL, DEFAULT_QUERY_ROOT, PREFIXES, ZORRO_NS

EXCLUDED_QUESTION_IDS = {
    "documentation/15-Problem types that occur in part X",
    "logbook/11-top10-problematic-part-types",
}
QUERY_OVERRIDES = Path(__file__).with_name("query_overrides")


@dataclass(frozen=True)
class CompetencyQuestion:
    id: str
    path: Path
    group: str
    question: str
    gold_query: str


@dataclass(frozen=True)
class Score:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    exact_match: bool


def load_competency_questions(query_root: Path = DEFAULT_QUERY_ROOT) -> list[CompetencyQuestion]:
    questions: list[CompetencyQuestion] = []
    for group in ("documentation", "logbook"):
        group_dir = query_root / group
        if not group_dir.exists():
            raise FileNotFoundError(f"Missing competency query directory: {group_dir}")
        for path in sorted(group_dir.glob("*.rq")):
            question_id = f"{group}/{path.stem}"
            if question_id in EXCLUDED_QUESTION_IDS:
                continue
            override = QUERY_OVERRIDES / group / path.name
            query_text = (override if override.exists() else path).read_text(encoding="utf-8")
            questions.append(
                CompetencyQuestion(
                    id=question_id,
                    path=path,
                    group=group,
                    question=extract_question(query_text, path),
                    gold_query=query_text,
                )
            )
    return questions


def extract_question(query_text: str, path: Path) -> str:
    for line in query_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            question = stripped.lstrip("#").strip()
            if question:
                return question
    raise ValueError(f"No leading question comment found in {path}")


def execute_sparql(query: str, *, endpoint: str = DEFAULT_ENDPOINT_URL, timeout: float = 30.0) -> dict[str, Any]:
    try:
        client = SPARQLWrapper(endpoint)
        client.setQuery(query)
        client.setMethod(POST)
        client.setTimeout(timeout)
        client.setReturnFormat(TURTLE if client.queryType in {"CONSTRUCT", "DESCRIBE"} else JSON)
        response = client.query()
        result = response.convert()
        if isinstance(result, bytes):
            result = result.decode("utf-8", errors="replace")
        return {
            "ok": True,
            "endpoint": endpoint,
            "content_type": response.info().get("content-type", ""),
            "result": result,
        }
    except Exception as exc:
        return {"ok": False, "endpoint": endpoint, "error": str(exc)}


def query_sparql(query: str, endpoint: str, *, timeout: float) -> dict[str, Any]:
    response = execute_sparql(query, endpoint=endpoint, timeout=timeout)
    if not response["ok"]:
        raise RuntimeError(response["error"])
    return response["result"]


def preflight_endpoint(endpoint: str = DEFAULT_ENDPOINT_URL, timeout: float = 20.0) -> dict[str, Any]:
    query = "SELECT (COUNT(*) AS ?triples) WHERE { ?s ?p ?o }"
    response = execute_sparql(query, endpoint=endpoint, timeout=timeout)
    columns, rows = rows_from_sparql_response(response)
    triple_count = int(rows[0][0]) if response.get("ok") and columns == ["triples"] and rows else None
    return {"ok": response.get("ok", False), "endpoint": endpoint, "triple_count": triple_count, "response": response}


def rows_from_sparql_response(response: dict[str, Any]) -> tuple[list[str], list[tuple[str, ...]]]:
    if not response.get("ok"):
        return [], []
    result = response.get("result")
    if not isinstance(result, dict):
        return [], []
    if "boolean" in result:
        return ["boolean"], [(str(result["boolean"]).lower(),)]
    columns = [str(var) for var in result.get("head", {}).get("vars", [])]
    rows: list[tuple[str, ...]] = []
    for binding in result.get("results", {}).get("bindings", []):
        rows.append(tuple(canonical_value(binding.get(column, {}).get("value", "")) for column in columns))
    return columns, rows


def canonical_value(value: Any) -> str:
    text = "" if value is None else str(value)
    entity_list = canonical_entity_list(text)
    if entity_list is not None:
        return entity_list
    return canonical_single_value(text)


def canonical_single_value(text: str) -> str:
    if text.startswith(ZORRO_NS):
        return ":" + text.removeprefix(ZORRO_NS)
    return text


def canonical_entity_list(text: str) -> str | None:
    parts = [part.strip() for part in re.split(r"\s*[,;|]\s*", text) if part.strip()]
    if len(parts) < 2:
        return None
    values = [canonical_single_value(part) for part in parts]
    if not all(is_curie_or_iri(value) for value in values):
        return None
    return ", ".join(sorted(set(values)))


def is_curie_or_iri(value: str) -> bool:
    return value.startswith((":", "http://", "https://"))


def scoring_projection(rows: Sequence[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Project rows to the answer key for scoring.

    Drops constant entity columns (fixed question context like a repeated subject), then
    prefers entity-valued columns plus numeric answer columns over helper labels.
    Falls back to all candidate columns for literal-only answers.
    """
    if not rows:
        return []
    width = max(len(row) for row in rows)
    varying = [i for i in range(width) if len({row[i] for row in rows if len(row) > i}) > 1]
    numeric_constants = [
        i
        for i in range(width)
        if i not in varying and all(is_number_value(row[i]) for row in rows if len(row) > i and row[i])
    ]
    cols = sorted(set(varying + numeric_constants)) if varying else list(range(width))
    entity_cols = [i for i in cols if all(is_curie_or_iri(row[i]) for row in rows if len(row) > i and row[i])]
    numeric_cols = [i for i in cols if all(is_number_value(row[i]) for row in rows if len(row) > i and row[i])]
    key = sorted(set(entity_cols + numeric_cols)) if entity_cols else cols
    return [tuple(row[i] for i in key if len(row) > i) for row in rows]


def is_number_value(value: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", value))


def project_prediction(
    pred_rows: Sequence[tuple[str, ...]],
    gold_score_rows: Sequence[tuple[str, ...]],
) -> list[tuple[str, ...]]:
    """Match the prediction to gold's answer key by value overlap.

    Gold decides the key (entity IRI vs literal label/count); each predicted row is
    reduced to the cells whose values appear in gold's projected answer set. Entity labels
    that unambiguously name a gold CURIE/IRI are treated as aliases. This lets a prediction
    carry extra helper columns, and bridges the case where gold identifies the answer by
    label while the prediction also returns that label alongside the IRI.
    """
    gold_values = {value for row in gold_score_rows for value in row}
    if not gold_values:
        return list(pred_rows)
    aliases = gold_entity_label_aliases(gold_values)
    gold_by_values = {frozenset(row): row for row in gold_score_rows}
    gold_widths = sorted({len(row) for row in gold_score_rows}, reverse=True)
    projected: list[tuple[str, ...]] = []
    for row in pred_rows:
        present = set(row)
        matching_gold_rows = matching_rows_by_values(present, gold_by_values, gold_widths)
        if len(matching_gold_rows) == 1:
            projected.append(matching_gold_rows[0])
            continue
        values = [aliases.get(entity_label_key(value), value) for value in row]
        present = set(values)
        matching_gold_rows = matching_rows_by_values(present, gold_by_values, gold_widths)
        if len(matching_gold_rows) == 1:
            projected.append(matching_gold_rows[0])
            continue
        kept = tuple(dict.fromkeys(value for value in values if value in gold_values))
        projected.append(kept if kept else row)
    grouped = project_grouped_prediction(pred_rows, gold_score_rows, aliases)
    if grouped is not None and set(grouped) == set(gold_score_rows):
        return grouped
    return projected


def project_grouped_prediction(
    pred_rows: Sequence[tuple[str, ...]],
    gold_score_rows: Sequence[tuple[str, ...]],
    aliases: dict[str, str],
) -> list[tuple[str, ...]] | None:
    group_specs = [gold_group_spec(row) for row in gold_score_rows]
    if not group_specs or any(spec is None for spec in group_specs):
        return None
    specs = [spec for spec in group_specs if spec is not None]
    keys = [frozenset(spec[0]) for spec in specs]
    if len(set(keys)) != len(keys):
        return None
    pred_value_rows = [row_group_values(row, aliases) for row in pred_rows]
    grouped = []
    for key_entities, member_entities, gold_row in specs:
        collected = set()
        for entity_values, numeric_values in pred_value_rows:
            if key_entities <= entity_values:
                if numeric_values and any(int(float(value)) != len(member_entities) for value in numeric_values):
                    return None
                row_members = entity_values - key_entities
                if not row_members or row_members - member_entities:
                    return None
                collected.update(row_members)
        if collected != member_entities:
            return None
        grouped.append(gold_row)
    return grouped


def gold_group_spec(row: tuple[str, ...]) -> tuple[set[str], set[str], tuple[str, ...]] | None:
    list_cells = [entity_list_values(value) for value in row]
    member_sets = [values for values in list_cells if values]
    if len(member_sets) != 1:
        return None
    member_entities = member_sets[0]
    numeric_values = [value for value in row if is_number_value(value)]
    if numeric_values and any(int(float(value)) != len(member_entities) for value in numeric_values):
        return None
    key_entities = {
        value
        for value in row
        if is_curie_or_iri(value) and not entity_list_values(value)
    }
    return (key_entities, member_entities, row) if key_entities else None


def row_entity_values(row: tuple[str, ...], aliases: dict[str, str]) -> set[str]:
    values = set()
    for raw_value in row:
        value = aliases.get(entity_label_key(raw_value), raw_value)
        members = entity_list_values(value)
        if members:
            values.update(members)
        elif is_curie_or_iri(value):
            values.add(value)
    return values


def row_group_values(row: tuple[str, ...], aliases: dict[str, str]) -> tuple[set[str], list[str]]:
    return row_entity_values(row, aliases), [value for value in row if is_number_value(value)]


def entity_list_values(value: str) -> set[str] | None:
    parts = [part.strip() for part in re.split(r"\s*[,;|]\s*", value) if part.strip()]
    if len(parts) < 2:
        return None
    values = {canonical_single_value(part) for part in parts}
    return values if all(is_curie_or_iri(part) for part in values) else None


def matching_rows_by_values(
    present: set[str],
    gold_by_values: dict[frozenset[str], tuple[str, ...]],
    gold_widths: Sequence[int],
) -> list[tuple[str, ...]]:
    return [
        gold_by_values[key]
        for width in gold_widths
        if len(present) >= width
        for key in (frozenset(combo) for combo in combinations(present, width))
        if key in gold_by_values
    ]


def gold_entity_label_aliases(gold_values: set[str]) -> dict[str, str]:
    aliases: dict[str, str | None] = {}
    for value in gold_values:
        if not is_curie_or_iri(value):
            continue
        for label in {value, local_name(value).lstrip(":"), humanize_local_name(local_name(value).lstrip(":"))}:
            key = entity_label_key(label)
            if key:
                aliases[key] = value if key not in aliases or aliases[key] == value else None
    return {label: value for label, value in aliases.items() if value}


def entity_label_key(value: str) -> str:
    text = humanize_local_name(local_name(value).lstrip(":")) if is_curie_or_iri(value) else value
    return "".join(re.findall(r"[A-Za-z0-9]+", text)).lower()


def score_rows(gold_rows: Sequence[tuple[str, ...]], pred_rows: Sequence[tuple[str, ...]]) -> Score:
    gold_set = set(gold_rows)
    pred_set = set(pred_rows)
    if not gold_set and not pred_set:
        return Score(1.0, 1.0, 1.0, 0, 0, 0, True)
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(precision, recall, f1, tp, fp, fn, fp == 0 and fn == 0)


def sorted_unique_rows(rows: Sequence[tuple[str, ...]]) -> list[list[str]]:
    return [list(row) for row in sorted(set(rows))]


def aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evaluated = len(results)
    exact_matches = sum(1 for result in results if result.get("exact_match"))
    strict_exact_matches = sum(1 for result in results if result.get("strict_exact_match"))
    tp = sum(int(result.get("tp", 0)) for result in results)
    fp = sum(int(result.get("fp", 0)) for result in results)
    fn = sum(int(result.get("fn", 0)) for result in results)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    duration = sum(float(result.get("duration_seconds", 0.0) or 0.0) for result in results)
    input_tokens = sum(float(result.get("input_tokens", 0.0) or 0.0) for result in results)
    output_tokens = sum(float(result.get("output_tokens", 0.0) or 0.0) for result in results)
    total_tokens = sum(float(result.get("total_tokens", 0.0) or 0.0) for result in results)
    reasoning_tokens = sum(float(result.get("reasoning_tokens", 0.0) or 0.0) for result in results)
    cached_tokens = sum(float(result.get("cached_tokens", 0.0) or 0.0) for result in results)
    cost = sum(float(result.get("cost", 0.0) or 0.0) for result in results)
    prompt_chars = sum(int(result.get("prompt_chars", 0) or 0) for result in results)
    final_submissions = sum(int(result.get("final_submission_count", 0) or 0) for result in results)
    questions_with_final_submission = sum(1 for result in results if result.get("final_submission_count", 0))
    tool_calls = sum(int(result.get("tool_call_count", 0) or 0) for result in results)
    executed_tool_calls = sum(int(result.get("executed_tool_call_count", 0) or 0) for result in results)
    failed_tool_calls = sum(int(result.get("failed_tool_call_count", 0) or 0) for result in results)
    empty_tool_calls = sum(int(result.get("empty_tool_call_count", 0) or 0) for result in results)
    blocked_tool_calls = sum(int(result.get("blocked_tool_call_count", 0) or 0) for result in results)
    return {
        "questions_evaluated": evaluated,
        "exact_matches": exact_matches,
        "accuracy": exact_matches / evaluated if evaluated else 0.0,
        "strict_exact_matches": strict_exact_matches,
        "strict_accuracy": strict_exact_matches / evaluated if evaluated else 0.0,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "macro_precision": sum(float(result.get("precision", 0.0)) for result in results) / evaluated
        if evaluated
        else 0.0,
        "macro_recall": sum(float(result.get("recall", 0.0)) for result in results) / evaluated if evaluated else 0.0,
        "macro_f1": sum(float(result.get("f1", 0.0)) for result in results) / evaluated if evaluated else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_duration_seconds": duration,
        "mean_duration_seconds": duration / evaluated if evaluated else 0.0,
        "total_input_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "total_reasoning_tokens": reasoning_tokens,
        "total_cached_tokens": cached_tokens,
        "mean_tokens": total_tokens / evaluated if evaluated else 0.0,
        "total_cost": cost,
        "mean_cost": cost / evaluated if evaluated else 0.0,
        "total_prompt_chars": prompt_chars,
        "mean_prompt_chars": prompt_chars / evaluated if evaluated else 0.0,
        "total_final_submissions": final_submissions,
        "final_submission_rate": questions_with_final_submission / evaluated if evaluated else 0.0,
        "agent_errors": sum(1 for result in results if result.get("agent_error")),
        "total_tool_calls": tool_calls,
        "mean_tool_calls": tool_calls / evaluated if evaluated else 0.0,
        "executed_tool_calls": executed_tool_calls,
        "failed_tool_calls": failed_tool_calls,
        "empty_tool_calls": empty_tool_calls,
        "blocked_tool_calls": blocked_tool_calls,
    }


def extract_candidate_sparql(text: str, default_endpoint: str) -> dict[str, str | None]:
    from sparql_llm.validate_sparql import extract_sparql_queries

    extracted = extract_sparql_queries(text)
    if extracted:
        candidate = extracted[-1]
        return {"query": candidate["query"], "endpoint_url": candidate["endpoint_url"] or default_endpoint}
    stripped = text.strip()
    if re.search(r"\bSELECT\b|\bASK\b|\bCONSTRUCT\b|\bDESCRIBE\b", stripped, flags=re.IGNORECASE):
        return {"query": stripped, "endpoint_url": default_endpoint}
    return {"query": None, "endpoint_url": None}


def ensure_endpoint_comment(query: str, endpoint: str) -> str:
    if re.search(r"^#\+ endpoint:\s*https?://\S+", query, flags=re.MULTILINE):
        return query
    return f"#+ endpoint: {endpoint}\n{query}"


def normalize_query(text: str) -> str:
    structural_lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#") or stripped.upper().startswith("PREFIX "):
            continue
        structural_lines.append(line)
    return re.sub(r"\s+", " ", "\n".join(structural_lines)).strip().lower()


def query_hash(query: str) -> str:
    return hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()


def timed_execute_gold(question: CompetencyQuestion, endpoint: str, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    response = execute_sparql(question.gold_query, endpoint=endpoint, timeout=timeout)
    return {"response": response, "duration_seconds": time.perf_counter() - started, "query_hash": query_hash(question.gold_query)}


PROMPT_PREFIXES = ("", "dc", "rdf", "rdfs")  # only prefixes the gold queries use; PREFIXES keeps the rest for IRI compression


def prefix_text() -> str:
    return "\n".join(
        f"PREFIX {prefix}: <{namespace}>" if prefix else f"PREFIX : <{namespace}>"
        for prefix, namespace in PREFIXES.items()
        if prefix in PROMPT_PREFIXES
    )


def token_set(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]*|\d+", text)}


def local_name(iri: str) -> str:
    return iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def humanize_local_name(name: str) -> str:
    text = re.sub(r"[_-]+", " ", name)
    text = re.sub(r"(?<!^)(?=[A-Z][a-z])", " ", text)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return re.sub(r"\s+", " ", text).strip()
