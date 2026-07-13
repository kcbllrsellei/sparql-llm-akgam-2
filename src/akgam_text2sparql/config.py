from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

DEFAULT_ENDPOINT_URL = "http://localhost:7200/repositories/zorro-latest"
DEFAULT_QUERY_ROOT = Path("/Users/kevcs/Development/zorro/queries")
DEFAULT_MODEL = "openrouter/deepseek/deepseek-v4-flash"
ZORRO_NS = "https://w3id.org/ZorroOntology#"

DATA_DIR = Path("data/akgam/latest")
METADATA_DIR = DATA_DIR / "metadata"
DEFAULT_DOCS_PATH = METADATA_DIR / "docs.jsonl"
DEFAULT_ENTITIES_PATH = METADATA_DIR / "entities.jsonl"
DEFAULT_GOLD_CACHE_PATH = DATA_DIR / "gold_cache.json"
DEFAULT_RESULTS_DIR = Path("results/runs")
DEFAULT_MATRICES_DIR = Path("results/matrices")

PREFIXES: dict[str, str] = {
    "": ZORRO_NS,
    "dc": "http://purl.org/dc/elements/1.1/",
    "owl": "http://www.w3.org/2002/07/owl#",
    "prov": "http://www.w3.org/ns/prov#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "sh": "http://www.w3.org/ns/shacl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}


def set_zorro_namespace(namespace: str) -> None:
    global ZORRO_NS
    ZORRO_NS = namespace
    PREFIXES[""] = namespace


@dataclass(frozen=True)
class ExperimentConfig:
    endpoint_url: str = DEFAULT_ENDPOINT_URL
    namespace: str = field(default_factory=lambda: ZORRO_NS)
    model: str = DEFAULT_MODEL
    temperature: float = 1.0
    reasoning_effort: str = "high"
    max_tokens: int = 4096
    llm_timeout: float = 120.0
    use_ontology_primer: bool = True
    use_schema_retrieval: bool = True
    use_entity_grounding: bool = True
    use_agentic_exploration: bool = False
    max_tool_calls: int = 10
    retrieved_schema_docs: int = 8
    retrieved_entity_matches: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


GENERATION_STRATEGIES = ("direct_generation", "agentic_exploration")

GROUNDING_CONDITIONS: dict[str, dict[str, bool]] = {
    "none": {"use_ontology_primer": False, "use_schema_retrieval": False, "use_entity_grounding": False},
    "ontology_primer": {"use_ontology_primer": True, "use_schema_retrieval": False, "use_entity_grounding": False},
    "schema_retrieval": {"use_ontology_primer": False, "use_schema_retrieval": True, "use_entity_grounding": False},
    "entity_grounding": {"use_ontology_primer": False, "use_schema_retrieval": False, "use_entity_grounding": True},
    "ontology_schema": {"use_ontology_primer": True, "use_schema_retrieval": True, "use_entity_grounding": False},
    "ontology_entities": {"use_ontology_primer": True, "use_schema_retrieval": False, "use_entity_grounding": True},
    "schema_entities": {"use_ontology_primer": False, "use_schema_retrieval": True, "use_entity_grounding": True},
    "full": {"use_ontology_primer": True, "use_schema_retrieval": True, "use_entity_grounding": True},
}

def strategy_names() -> list[str]:
    return list(GENERATION_STRATEGIES)


def grounding_names() -> list[str]:
    return list(GROUNDING_CONDITIONS)


def grounding_overrides(name: str) -> dict[str, bool]:
    if name not in GROUNDING_CONDITIONS:
        raise ValueError(f"Unknown grounding condition {name!r}. Choose from: {', '.join(grounding_names())}")
    return GROUNDING_CONDITIONS[name]


def normalize_model_id(model: str) -> str:
    return model if model.startswith("openrouter/") else f"openrouter/{model}"


def config_for_strategy(strategy: str, **overrides: Any) -> ExperimentConfig:
    if strategy not in GENERATION_STRATEGIES:
        raise ValueError(f"Unknown generation strategy {strategy!r}. Choose from: {', '.join(strategy_names())}")
    config = ExperimentConfig(use_agentic_exploration=strategy == "agentic_exploration")
    clean_overrides = {key: value for key, value in overrides.items() if value is not None}
    if "model" in clean_overrides:
        clean_overrides["model"] = normalize_model_id(str(clean_overrides["model"]))
    if clean_overrides:
        config = replace(config, **clean_overrides)
    return config


def resolve_config(strategy: str, grounding: str, overrides: dict[str, Any]) -> ExperimentConfig:
    """Build a run config: grounding condition sets the context-layer toggles, explicit overrides win."""
    explicit = {key: value for key, value in overrides.items() if value is not None}
    return config_for_strategy(strategy, **{**grounding_overrides(grounding), **explicit})
