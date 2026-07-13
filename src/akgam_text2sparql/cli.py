from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .config import (
    DEFAULT_DOCS_PATH,
    DEFAULT_ENDPOINT_URL,
    DEFAULT_ENTITIES_PATH,
    DEFAULT_GOLD_CACHE_PATH,
    DEFAULT_MODEL,
    DEFAULT_QUERY_ROOT,
    METADATA_DIR,
    ZORRO_NS,
    grounding_names,
    normalize_model_id,
    resolve_config,
    set_zorro_namespace,
    strategy_names,
)
from .io import load_env_file


def env(name: str, default=None, cast=str):
    value = os.getenv(name)
    return default if value in {None, ""} else cast(value)


def env_file_from_argv(argv: list[str] | None) -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    return parser.parse_known_args(argv)[0].env_file


def add_data_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--endpoint", default=env("AKGAM_ENDPOINT_URL", DEFAULT_ENDPOINT_URL))
    parser.add_argument("--query-root", type=Path, default=env("AKGAM_QUERY_ROOT", DEFAULT_QUERY_ROOT, Path))
    parser.add_argument("--docs-path", type=Path, default=env("AKGAM_DOCS_PATH", DEFAULT_DOCS_PATH, Path))
    parser.add_argument("--entities-path", type=Path, default=env("AKGAM_ENTITIES_PATH", DEFAULT_ENTITIES_PATH, Path))
    parser.add_argument("--gold-cache-path", type=Path, default=env("AKGAM_GOLD_CACHE_PATH", DEFAULT_GOLD_CACHE_PATH, Path))
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--timeout", type=float, default=env("AKGAM_QUERY_TIMEOUT", 30.0, float))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")


def add_generation_options(parser: argparse.ArgumentParser, *, model: bool = True) -> None:
    if model:
        parser.add_argument("--model", default=env("AKGAM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--temperature", type=float, default=env("AKGAM_TEMPERATURE", None, float))
    parser.add_argument("--reasoning-effort", default=env("AKGAM_REASONING_EFFORT", None))
    parser.add_argument("--max-tokens", type=int, default=env("AKGAM_MAX_TOKENS", None, int))
    parser.add_argument("--llm-timeout", type=float, default=env("AKGAM_LLM_TIMEOUT", None, float))
    parser.add_argument("--tool-call-limit", type=int, default=env("AKGAM_TOOL_CALL_LIMIT", None, int))
    parser.add_argument("--schema-docs", type=int, default=env("AKGAM_SCHEMA_DOCS", None, int))
    parser.add_argument("--entity-matches", type=int, default=env("AKGAM_ENTITY_MATCHES", None, int))
    parser.add_argument("--ontology-primer", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--schema-retrieval", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--entity-grounding", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--check-model", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AKGAM Text2SPARQL experiments.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--namespace", default=env("AKGAM_NAMESPACE", ZORRO_NS))
    commands = parser.add_subparsers(dest="command", required=True)

    preflight = commands.add_parser("preflight", help="Check the GraphDB endpoint.")
    preflight.add_argument("--endpoint", default=env("AKGAM_ENDPOINT_URL", DEFAULT_ENDPOINT_URL))
    preflight.add_argument("--timeout", type=float, default=env("AKGAM_PREFLIGHT_TIMEOUT", 20.0, float))

    metadata = commands.add_parser("metadata", help="Build endpoint-derived grounding data.")
    metadata.add_argument("--endpoint", default=env("AKGAM_ENDPOINT_URL", DEFAULT_ENDPOINT_URL))
    metadata.add_argument("--output-dir", type=Path, default=env("AKGAM_METADATA_DIR", METADATA_DIR, Path))
    metadata.add_argument("--schema-limit", type=int, default=env("AKGAM_SCHEMA_LIMIT", 2500, int))
    metadata.add_argument("--top-predicates-per-class", type=int, default=env("AKGAM_TOP_PREDICATES_PER_CLASS", 30, int))
    metadata.add_argument("--top-ranges", type=int, default=env("AKGAM_TOP_RANGES", 5, int))
    metadata.add_argument("--entity-limit", type=int, default=env("AKGAM_ENTITY_LIMIT", 50000, int))
    metadata.add_argument("--predicate-doc-limit", type=int, default=env("AKGAM_PREDICATE_DOC_LIMIT", 50, int))
    metadata.add_argument("--predicate-example-limit", type=int, default=env("AKGAM_PREDICATE_EXAMPLE_LIMIT", 8, int))
    metadata.add_argument("--timeout", type=int, default=env("AKGAM_METADATA_TIMEOUT", 60, int))

    run = commands.add_parser("run", help="Run one generation strategy.")
    run.add_argument("--strategy", choices=strategy_names(), default="direct_generation")
    run.add_argument("--grounding", choices=grounding_names(), default="full",
                     help="Named grounding condition; the individual context-layer flags override it.")
    add_data_options(run)
    add_generation_options(run)

    gold = commands.add_parser("gold", help="Execute and cache reference answers.")
    add_data_options(gold)

    matrix = commands.add_parser("matrix", help="Run models × strategies × grounding conditions.")
    matrix.add_argument("--models", default=env("AKGAM_MODELS", DEFAULT_MODEL))
    matrix.add_argument("--strategies", default=env("AKGAM_STRATEGIES", ",".join(strategy_names())))
    matrix.add_argument("--grounding", default=env("AKGAM_GROUNDING", "full"), help=f"Comma-separated: {', '.join(grounding_names())}")
    matrix.add_argument("--workers", type=int, default=env("AKGAM_MATRIX_WORKERS", 3, int))
    matrix.add_argument("--repeat", type=int, default=env("AKGAM_REPEAT", 1, int))
    add_data_options(matrix)
    add_generation_options(matrix, model=False)
    return parser


def config_overrides(args: argparse.Namespace, *, model: str | None = None) -> dict[str, object]:
    return {
        "endpoint_url": args.endpoint,
        "namespace": args.namespace,
        "model": normalize_model_id(model or getattr(args, "model", DEFAULT_MODEL)),
        "temperature": getattr(args, "temperature", None),
        "reasoning_effort": getattr(args, "reasoning_effort", None),
        "max_tokens": getattr(args, "max_tokens", None),
        "llm_timeout": getattr(args, "llm_timeout", None),
        "max_tool_calls": getattr(args, "tool_call_limit", None),
        "retrieved_schema_docs": getattr(args, "schema_docs", None),
        "retrieved_entity_matches": getattr(args, "entity_matches", None),
        "use_ontology_primer": getattr(args, "ontology_primer", None),
        "use_schema_retrieval": getattr(args, "schema_retrieval", None),
        "use_entity_grounding": getattr(args, "entity_grounding", None),
    }


def main(argv: list[str] | None = None) -> int:
    load_env_file(env_file_from_argv(argv))
    args = build_parser().parse_args(argv)
    set_zorro_namespace(args.namespace)

    if args.command == "preflight":
        from .sparql import preflight_endpoint

        result = preflight_endpoint(args.endpoint, timeout=args.timeout)
        print(json.dumps(result, indent=2))
        return 0 if result.get("ok") else 1

    if args.command == "metadata":
        from .metadata import build_metadata

        result = build_metadata(
            endpoint=args.endpoint,
            output_dir=args.output_dir,
            schema_limit=args.schema_limit,
            top_predicates_per_class=args.top_predicates_per_class,
            top_ranges=args.top_ranges,
            entity_limit=args.entity_limit,
            predicate_doc_limit=args.predicate_doc_limit,
            predicate_example_limit=args.predicate_example_limit,
            timeout=args.timeout,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "matrix":
        from .matrix import run_matrix

        result = run_matrix(
            models=args.models,
            strategies=args.strategies,
            grounding=args.grounding,
            repeat=args.repeat,
            workers=args.workers,
            config_overrides=config_overrides(args),
            query_root=args.query_root,
            output_dir=args.output_dir,
            docs_path=args.docs_path,
            entities_path=args.entities_path,
            gold_cache_path=args.gold_cache_path,
            max_questions=args.max_questions,
            timeout=args.timeout,
            resume=args.resume,
            check_model=args.check_model,
        )
        print(json.dumps(result, indent=2))
        return 0

    from .evaluation import run_benchmark

    strategy = getattr(args, "strategy", "direct_generation")
    grounding = getattr(args, "grounding", "full")
    config = resolve_config(strategy, grounding, config_overrides(args))
    result = run_benchmark(
        strategy=strategy,
        grounding=grounding,
        config=config,
        query_root=args.query_root,
        output_dir=args.output_dir,
        docs_path=args.docs_path,
        entities_path=args.entities_path,
        gold_cache_path=args.gold_cache_path,
        max_questions=args.max_questions,
        timeout=args.timeout,
        dry_run_gold=args.command == "gold",
        resume=args.resume,
        check_openrouter_model=getattr(args, "check_model", False),
    )
    print(json.dumps(result, indent=2))
    return 0
