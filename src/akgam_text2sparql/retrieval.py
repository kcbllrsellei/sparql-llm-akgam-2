from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .config import ZORRO_NS, ExperimentConfig
from .prompts import ONTOLOGY_PRIMER
from .sparql import CompetencyQuestion, humanize_local_name, local_name, prefix_text, token_set

RETRIEVAL_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "which",
    "with",
}
SCHEMA_BOILERPLATE_TOKENS = {"akgam", "class", "endpoint", "endpoints", "schema", "shape", "sparql"}
# "problem"/"problems" used to be dropped as too-generic, but they are the central domain
# word in the logbook questions; dropping them made the :Problem shape unretrievable.
GENERIC_DOMAIN_TOKENS = {"documented", "documents"}
# Top-of-ontology classes nearly every question needs; used as a never-empty fallback so the
# agent always sees the load-bearing shapes even when lexical scoring matches nothing.
CORE_SCHEMA_CLASSES = ("Problem", "Action", "Part", "Component", "System", "Function", "Cause", "Location")
SCHEMA_INTENT_RULES = {
    "cause": {
        "triggers": {"cause", "causes", "caused", "causing"},
        "class_curies": {":Problem", ":Cause"},
        "predicate_terms": {":hasCause"},
    },
    "solution": {
        "triggers": {"solution", "solutions", "remedy", "remedies", "address", "addresses"},
        "class_curies": {":Problem", ":Cause", ":Remedy"},
        "predicate_terms": {":hasCause", ":solves", ":addresses"},
    },
    "part": {
        "triggers": {"part", "parts", "partnr", "number"},
        "class_curies": {":Part", ":PartInstance", ":Assembly"},
        "predicate_terms": {":partOf", ":partNumber"},
    },
    "assembly": {
        "triggers": {"assembly", "assemblies"},
        "class_curies": {":Assembly", ":Part", ":PartInstance", ":Component"},
        "predicate_terms": {":partOf"},
    },
    "system": {
        "triggers": {"system", "systems", "contains", "contain"},
        "class_curies": {":System", ":Assembly", ":Component", ":Part"},
        "predicate_terms": {":partOf"},
    },
    "function": {
        "triggers": {"function", "functions", "responsible", "depends", "dependency", "dependencies"},
        "class_curies": {":Function", ":Component", ":Part", ":Problem"},
        "predicate_terms": {":hasFunction", ":defines", ":addressesProblem", ":dependsOn"},
    },
    "action": {
        "triggers": {"action", "actions"},
        "class_curies": {":Action", ":Problem", ":Part", ":Component"},
        "predicate_terms": {":dealsWith", ":involves"},
    },
    "location": {
        "triggers": {"location", "locations", "where"},
        "class_curies": {":Location"},
        "predicate_terms": {":location", ":atLocation"},
    },
}


FULL_LABEL_BONUS = 8.0
# Labels made only of core-class words ("Problem", "Problem Problem") are generic, not specific
# named entities, so they should not get the precision boost — only distinctive names like "Baffle".
CORE_CLASS_WORDS = {"problem", "cause", "action", "part", "component", "assembly", "system", "function", "location", "instance"}


def quoted_phrases(text: str) -> list[str]:
    return [match.strip().lower() for match in re.findall(r'"([^"]+)"', text) if match.strip()]


def meaningful_tokens(text: str) -> set[str]:
    return token_set(text) - RETRIEVAL_STOPWORDS - SCHEMA_BOILERPLATE_TOKENS


def singularize(tokens: set[str]) -> set[str]:
    # Cheap plural folding so "problems" in a question matches the "Problem" class label.
    return {token[:-1] if len(token) > 3 and token.endswith("s") else token for token in tokens}


def full_label_bonus(record: dict[str, Any], question_singular: set[str]) -> float:
    """Promote an entity whose whole label is named in the question (e.g. "Baffle", "cracked").

    This is what lets the indexed ontology *classes* win over alphabetically-adjacent
    instance/subclass noise: a class is only boosted when the question actually contains
    every significant word of its label, so it stays precise and generalises to any class.
    """
    label = record.get("label")
    if not label:
        return 0.0
    name_tokens = meaningful_tokens(label) - GENERIC_DOMAIN_TOKENS
    name_singular = singularize(name_tokens)
    if not name_singular or name_singular <= CORE_CLASS_WORDS:
        return 0.0
    return FULL_LABEL_BONUS if name_singular <= question_singular else 0.0


def class_entity_records(docs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn ontology class shapes into retrievable entity records.

    The generated entity index is instance-only (its query keeps only zorro-typed subjects),
    so class-named questions ("cracked baffle", "leaking") had nothing to resolve against.
    Classes are ontology vocabulary, so indexing them makes class-level questions retrievable.
    Trivial label-only shells (e.g. :Low) are skipped as noise.
    """
    records: list[dict[str, Any]] = []
    for doc in docs:
        if doc.get("doc_type") != "SPARQL endpoints classes schema":
            continue
        iri = str(doc.get("iri") or "")
        if not iri:
            continue
        answer = str(doc.get("answer") or "")
        property_lines = [line for line in answer.splitlines() if "[" in line]
        if len(property_lines) <= 2:  # only `a [..]` and `rdfs:label [..]` -> a label-fragment shell
            continue
        name = local_name(iri)
        label = humanize_local_name(name)
        records.append(
            {
                "iri": iri,
                "curie": ":" + name,
                "label": label,
                "type": "http://www.w3.org/2000/01/rdf-schema#Class",
                "type_curie": ":Class",
                "search_text": f"{label} {name} class",
                "is_class": True,
            }
        )
    return records


def schema_class_curie(record: dict[str, Any]) -> str | None:
    doc_type = str(record.get("doc_type") or "")
    iri = str(record.get("iri") or "")
    if doc_type != "SPARQL endpoints classes schema" or not iri:
        return None
    return ":" + local_name(iri)


def schema_intent_score(record: dict[str, Any], question_tokens: set[str], text: str) -> float:
    class_curie = schema_class_curie(record)
    if class_curie is None:
        return 0.0
    score = 0.0
    for rule in SCHEMA_INTENT_RULES.values():
        if not question_tokens & rule["triggers"]:
            continue
        if class_curie in rule["class_curies"]:
            score += 6.0
        for predicate in rule["predicate_terms"]:
            if predicate in text:
                score += 5.0
    return score


def schema_distraction_penalty(record: dict[str, Any], question_tokens: set[str]) -> float:
    class_curie = schema_class_curie(record)
    if class_curie is None:
        return 0.0
    class_tokens = meaningful_tokens(humanize_local_name(local_name(class_curie).lstrip(":")))
    class_tokens -= GENERIC_DOMAIN_TOKENS
    if not class_tokens:
        return 0.0
    unmatched = class_tokens - question_tokens
    matched = class_tokens & question_tokens
    if not matched:
        return 0.0
    return min(len(unmatched) * 0.75, 3.0)


def retrieve_records(records: Sequence[dict[str, Any]], question: str, *, k: int, text_fields: Sequence[str]) -> list[dict[str, Any]]:
    if k <= 0:
        return []
    raw_question_tokens = token_set(question)
    question_tokens = meaningful_tokens(question) - GENERIC_DOMAIN_TOKENS
    question_singular = singularize(question_tokens)
    phrases = quoted_phrases(question)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    question_lower = question.lower()
    for index, record in enumerate(records):
        text = " ".join(str(record.get(field) or "") for field in text_fields)
        record_tokens = meaningful_tokens(text)
        overlap_tokens = question_tokens & record_tokens
        phrase_bonus = 0
        for field in text_fields:
            field_text = str(record.get(field) or "").lower()
            if field_text and field_text in question_lower:
                phrase_bonus += 3
            for phrase in phrases:
                if phrase and phrase in field_text:
                    phrase_bonus += 8
        score = (
            len(overlap_tokens)
            + phrase_bonus
            + full_label_bonus(record, question_singular)
            + schema_intent_score(record, raw_question_tokens, text)
            + (0.01 * len(overlap_tokens))
            - schema_distraction_penalty(record, question_tokens)
        )
        if score > 0:
            scored.append((score, -index, record))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [record for _score, _index, record in scored[:k]]


def core_schema_docs(docs: Sequence[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Top-of-ontology class shapes, used when lexical retrieval finds nothing."""
    wanted = {ZORRO_NS + name for name in CORE_SCHEMA_CLASSES}
    matches = [doc for doc in docs if str(doc.get("iri") or "") in wanted]
    return matches[:k]


def format_schema_context(docs: Sequence[dict[str, Any]]) -> str:
    if not docs:
        return "No schema documents were retrieved for this question."
    sections = [f"{doc.get('question', '')}\n```shex\n{doc.get('answer', '')}\n```" for doc in docs]
    return "\n\n---\n\n".join(sections)


def format_entity_context(entities: Sequence[dict[str, Any]]) -> str:
    if not entities:
        return "No entity matches were supplied."
    lines = []
    for entity in entities:
        details = [entity.get("label"), entity.get("curie")]
        if entity.get("part_number"):
            details.append(f"part number {entity['part_number']}")
        if entity.get("type_curie"):
            details.append(f"type {entity['type_curie']}")
        lines.append("- " + "; ".join(str(item) for item in details if item))
    return "\n".join(lines)


def build_prompt(
    question: CompetencyQuestion,
    *,
    config: ExperimentConfig,
    schema_docs: Sequence[dict[str, Any]],
    entities: Sequence[dict[str, Any]],
) -> str:
    final_instruction = (
        "Use `run_sparql_query` for exploration if needed, then call `submit_final_query` exactly once with the final SPARQL query."
        if config.use_agentic_exploration
        else "Return exactly one `sparql` markdown code block and no prose outside the code block."
    )
    context_sections = []
    if config.use_ontology_primer:
        context_sections.append(ONTOLOGY_PRIMER)
    if config.use_schema_retrieval and schema_docs:
        context_sections.append(f"Retrieved schema and domain context:\n{format_schema_context(schema_docs)}")
    if config.use_entity_grounding and entities:
        context_sections.append(f"Entity matches:\n{format_entity_context(entities)}")
    knowledge_context = "\n\n".join(context_sections)
    return f"""Generate one SPARQL query that answers this AKGAM competency question.

Question:
{question.question}

Endpoint:
{config.endpoint_url}

Required prefixes:
```sparql
{prefix_text()}
```

{knowledge_context}

{final_instruction}
"""
