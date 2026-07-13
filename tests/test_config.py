from pathlib import Path

from akgam_text2sparql import config
from akgam_text2sparql.cli import build_parser
from akgam_text2sparql.config import GROUNDING_CONDITIONS, config_for_strategy, resolve_config
from akgam_text2sparql.sparql import load_competency_questions


def test_generation_strategies_and_grounding_conditions() -> None:
    direct = config_for_strategy("direct_generation")
    agentic = resolve_config("agentic_exploration", "ontology_entities", {})

    assert not direct.use_agentic_exploration
    assert agentic.use_agentic_exploration
    assert (agentic.use_ontology_primer, agentic.use_schema_retrieval, agentic.use_entity_grounding) == (True, False, True)
    assert len(GROUNDING_CONDITIONS) == 8


def test_cli_exposes_only_paper_variables() -> None:
    args = build_parser().parse_args([
        "run", "--strategy", "agentic_exploration", "--model", "openrouter/test/model",
        "--no-ontology-primer", "--no-schema-retrieval", "--no-entity-grounding", "--tool-call-limit", "4",
    ])

    assert args.strategy == "agentic_exploration"
    assert args.model == "openrouter/test/model"
    assert (args.ontology_primer, args.schema_retrieval, args.entity_grounding) == (False, False, False)
    assert args.tool_call_limit == 4


def test_namespace_follows_the_dataset() -> None:
    original = config.ZORRO_NS
    try:
        config.set_zorro_namespace("https://w3id.org/zorro#")
        assert config.PREFIXES[""] == "https://w3id.org/zorro#"
        assert config.ExperimentConfig().namespace == "https://w3id.org/zorro#"
    finally:
        config.set_zorro_namespace(original)


def test_competency_questions_are_loaded_from_both_groups(tmp_path: Path) -> None:
    for group in ("documentation", "logbook"):
        folder = tmp_path / group
        folder.mkdir()
        (folder / "01.rq").write_text("# Question?\nSELECT * WHERE {}", encoding="utf-8")
    (tmp_path / "logbook" / "11-top10-problematic-part-types.rq").write_text(
        "# Excluded?\nSELECT * WHERE {}", encoding="utf-8"
    )
    (tmp_path / "documentation" / "15-Problem types that occur in part X.rq").write_text(
        "# Excluded?\nSELECT * WHERE {}", encoding="utf-8"
    )

    assert [question.id for question in load_competency_questions(tmp_path)] == ["documentation/01", "logbook/01"]


def test_local_query_corrections_override_upstream(tmp_path: Path) -> None:
    for group in ("documentation", "logbook"):
        (tmp_path / group).mkdir()
    (tmp_path / "documentation" / "02-solution-low-oil-pressure.rq").write_text(
        "# Upstream question?\nSELECT * WHERE {}", encoding="utf-8"
    )

    question = load_competency_questions(tmp_path)[0]

    assert question.question == 'Which solutions address the problem "Low Oil Pressure"?'
    assert ":addresses ?problem" in question.gold_query
