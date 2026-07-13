from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import DEFAULT_ENDPOINT_URL, METADATA_DIR, PREFIXES, ZORRO_NS
from .io import write_json, write_jsonl
from .sparql import humanize_local_name, local_name, query_sparql

CLASS_PREDICATE_QUERY = f"""
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
SELECT ?class ?predicate (COUNT(*) AS ?count)
WHERE {{
  ?s a ?class ;
     ?predicate ?o .
  FILTER(STRSTARTS(STR(?class), "{ZORRO_NS}"))
  FILTER(?predicate != rdf:type)
}}
GROUP BY ?class ?predicate
ORDER BY DESC(?count)
LIMIT {{limit}}
"""

RANGE_QUERY = f"""
SELECT ?range (COUNT(*) AS ?count)
WHERE {{
  ?s a <{{class_iri}}> ;
     <{{predicate_iri}}> ?o .
  OPTIONAL {{
    FILTER(isIRI(?o))
    ?o a ?objectClass .
    FILTER(STRSTARTS(STR(?objectClass), "{ZORRO_NS}"))
  }}
  BIND(IF(BOUND(?objectClass), ?objectClass, IF(isLiteral(?o), DATATYPE(?o), IRI("http://www.w3.org/2002/07/owl#Thing"))) AS ?range)
}}
GROUP BY ?range
ORDER BY DESC(?count)
LIMIT {{limit}}
"""

ENTITIES_QUERY = f"""
PREFIX : <{ZORRO_NS}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?iri ?type ?label ?partNumber ?description ?localName
WHERE {{
  ?iri a ?type .
  FILTER(STRSTARTS(STR(?iri), "{ZORRO_NS}"))
  FILTER(STRSTARTS(STR(?type), "{ZORRO_NS}"))
  OPTIONAL {{ ?iri rdfs:label ?label . }}
  OPTIONAL {{ ?iri :partNumber ?partNumber . }}
  OPTIONAL {{ ?iri rdfs:comment ?description . }}
  BIND(REPLACE(STR(?iri), "^.*[#/]", "") AS ?localName)
}}
ORDER BY ?iri
LIMIT {{limit}}
"""

PREDICATE_EXAMPLES_QUERY = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?object ?label (COUNT(*) AS ?count)
WHERE {
  ?subject <{predicate_iri}> ?object .
  OPTIONAL { ?object rdfs:label ?label . }
}
GROUP BY ?object ?label
ORDER BY DESC(?count)
LIMIT {limit}
"""


def binding_value(row: dict[str, Any], key: str, default: str = "") -> str:
    return str(row.get(key, {}).get("value", default))


def fetch_schema(endpoint: str, *, schema_limit: int, top_predicates_per_class: int, top_ranges: int, timeout: int) -> dict[str, Any]:
    rows = query_sparql(
        CLASS_PREDICATE_QUERY.replace("{limit}", str(schema_limit)),
        endpoint,
        timeout=timeout,
    )["results"]["bindings"]
    by_class: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for row in rows:
        by_class[binding_value(row, "class")].append((binding_value(row, "predicate"), int(binding_value(row, "count", "0"))))

    schema: dict[str, dict[str, list[str]]] = {}
    predicate_counts: dict[str, dict[str, int]] = {}
    for class_iri, predicates in by_class.items():
        schema[class_iri] = {}
        predicate_counts[class_iri] = {}
        for predicate_iri, count in sorted(predicates, key=lambda item: item[1], reverse=True)[:top_predicates_per_class]:
            predicate_counts[class_iri][predicate_iri] = count
            range_rows = query_sparql(
                RANGE_QUERY.replace("{class_iri}", class_iri)
                .replace("{predicate_iri}", predicate_iri)
                .replace("{limit}", str(top_ranges)),
                endpoint,
                timeout=timeout,
            )["results"]["bindings"]
            schema[class_iri][predicate_iri] = [
                binding_value(range_row, "range") for range_row in range_rows if binding_value(range_row, "range")
            ]
    return {"classes_schema": {endpoint: schema}, "predicate_counts": predicate_counts}


def fetch_entities(endpoint: str, *, limit: int, timeout: int) -> list[dict[str, Any]]:
    rows = query_sparql(
        ENTITIES_QUERY.replace("{limit}", str(limit)),
        endpoint,
        timeout=timeout,
    )["results"]["bindings"]
    records = []
    seen = set()
    for row in rows:
        iri = binding_value(row, "iri")
        if not iri or iri in seen:
            continue
        seen.add(iri)
        label = binding_value(row, "label") or humanize_local_name(binding_value(row, "localName") or local_name(iri))
        part_number = binding_value(row, "partNumber")
        description = binding_value(row, "description")
        type_iri = binding_value(row, "type")
        search_text = " ".join(
            part
            for part in [label, part_number, local_name(iri), humanize_local_name(local_name(iri)), local_name(type_iri), description]
            if part
        )
        records.append(
            {
                "iri": iri,
                "curie": compress_iri(iri),
                "label": label,
                "type": type_iri,
                "type_curie": compress_iri(type_iri),
                "part_number": part_number or None,
                "description": description or None,
                "search_text": search_text,
            }
        )
    return records


def fetch_predicate_examples(endpoint: str, predicates: list[str], *, limit: int, timeout: int) -> dict[str, list[dict[str, str]]]:
    examples: dict[str, list[dict[str, str]]] = {}
    for predicate_iri in predicates:
        rows = query_sparql(
            PREDICATE_EXAMPLES_QUERY.replace("{predicate_iri}", predicate_iri).replace("{limit}", str(limit)),
            endpoint,
            timeout=timeout,
        )["results"]["bindings"]
        seen: set[str] = set()  # objects with multiple rdfs:labels produce one row per label; keep the first
        deduped = []
        for row in rows:
            object_iri = binding_value(row, "object")
            if not object_iri or object_iri in seen:
                continue
            seen.add(object_iri)
            deduped.append(
                {
                    "object": object_iri,
                    "object_curie": compress_iri(object_iri),
                    "label": binding_value(row, "label") or None,
                    "count": binding_value(row, "count"),
                }
            )
        examples[predicate_iri] = deduped
    return examples


def predicate_summaries(
    schema: dict[str, dict[str, list[str]]],
    predicate_counts: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for class_iri, predicates in schema.items():
        counts = predicate_counts.get(class_iri, {}) if predicate_counts else {}
        for predicate_iri, ranges in predicates.items():
            summary = summaries.setdefault(predicate_iri, {"subject_counts": defaultdict(int), "ranges": set(), "count": 0})
            count = int(counts.get(predicate_iri, 0))
            summary["subject_counts"][class_iri] += count
            summary["count"] += count
            summary["ranges"].update(ranges)
    return summaries


def build_predicate_docs(
    endpoint: str,
    schema: dict[str, dict[str, list[str]]],
    predicate_counts: dict[str, dict[str, int]] | None = None,
    predicate_examples: dict[str, list[dict[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    docs = []
    summaries = predicate_summaries(schema, predicate_counts)
    for predicate_iri, summary in sorted(summaries.items(), key=lambda item: (-item[1]["count"], local_name(item[0]))):
        predicate_curie = compress_iri(predicate_iri)
        subject_counts = sorted(summary["subject_counts"].items(), key=lambda item: (-item[1], local_name(item[0])))
        lines = [
            f"predicate: {predicate_curie}",
            f"local name: {humanize_local_name(local_name(predicate_iri))}",
            "observed subject classes: "
            + ", ".join(f"{compress_iri(class_iri)} ({count})" for class_iri, count in subject_counts[:8]),
        ]
        ranges = sorted(summary["ranges"], key=local_name)
        if ranges:
            lines.append("observed object/range types: " + ", ".join(compress_iri(range_iri) for range_iri in ranges[:8]))
        examples = (predicate_examples or {}).get(predicate_iri, [])
        if examples:
            lines.append("top observed objects:")
            for example in examples[:8]:
                detail = example["object_curie"]
                if example.get("label"):
                    detail += f' label "{example["label"]}"'
                detail += f" ({example['count']})"
                lines.append(f"- {detail}")
        docs.append(
            {
                "question": f"AKGAM predicate schema for {humanize_local_name(local_name(predicate_iri))} ({predicate_curie})",
                "answer": "\n".join(lines),
                "endpoint_url": endpoint,
                "iri": predicate_iri,
                "doc_type": "SPARQL endpoints predicate schema",
            }
        )
    return docs


def build_docs(
    endpoint: str,
    schema: dict[str, dict[str, list[str]]],
    *,
    predicate_counts: dict[str, dict[str, int]] | None = None,
    predicate_examples: dict[str, list[dict[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    docs = [
        {
            "question": "What is the AKGAM knowledge graph about?",
            "answer": (
                "AKGAM is the Annotations and Knowledge Graph for Aircraft Maintenance, "
                "an RDF knowledge graph grounded in the ZORRO ontology for aircraft-maintenance fault diagnosis."
            ),
            "endpoint_url": endpoint,
            "iri": ZORRO_NS,
            "doc_type": "General information",
        },
        {
            "question": "What prefixes should be used for AKGAM SPARQL queries?",
            "answer": "\n".join(f"PREFIX {prefix}: <{namespace}>" if prefix else f"PREFIX : <{namespace}>" for prefix, namespace in PREFIXES.items()),
            "endpoint_url": endpoint,
            "iri": ZORRO_NS,
            "doc_type": "SPARQL prefixes",
        },
    ]
    for class_iri, predicates in sorted(schema.items(), key=lambda item: local_name(item[0])):
        class_curie = compress_iri(class_iri)
        shape_lines = [f"shape:{local_name(class_iri)} {{", f"  a [ {class_curie} ] ;"]
        for predicate_iri, ranges in sorted(predicates.items(), key=lambda item: local_name(item[0])):
            range_text = "IRI" if not ranges else "[ " + " ".join(compress_iri(range_iri) for range_iri in ranges) + " ]"
            shape_lines.append(f"  {compress_iri(predicate_iri)} {range_text} ;")
        shape_lines[-1] = shape_lines[-1].rstrip(" ;")
        shape_lines.append("}")
        class_label = humanize_local_name(local_name(class_iri))
        docs.append(
            {
                "question": f"AKGAM class schema for {class_label} ({class_curie})",
                "answer": "\n".join(shape_lines),
                "endpoint_url": endpoint,
                "iri": class_iri,
                "doc_type": "SPARQL endpoints classes schema",
            }
        )
    docs.extend(build_predicate_docs(endpoint, schema, predicate_counts, predicate_examples))
    return docs


def compress_iri(iri: str) -> str:
    for prefix, namespace in PREFIXES.items():
        if iri.startswith(namespace):
            suffix = iri.removeprefix(namespace)
            return f"{prefix}:{suffix}" if prefix else f":{suffix}"
    return f"<{iri}>"


def build_metadata(
    *,
    endpoint: str = DEFAULT_ENDPOINT_URL,
    output_dir: Path = METADATA_DIR,
    schema_limit: int = 2500,
    top_predicates_per_class: int = 30,
    top_ranges: int = 5,
    entity_limit: int = 50000,
    predicate_doc_limit: int = 50,
    predicate_example_limit: int = 8,
    timeout: int = 60,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    schema_payload = fetch_schema(
        endpoint,
        schema_limit=schema_limit,
        top_predicates_per_class=top_predicates_per_class,
        top_ranges=top_ranges,
        timeout=timeout,
    )
    schema = schema_payload["classes_schema"][endpoint]
    entities = fetch_entities(endpoint, limit=entity_limit, timeout=timeout)
    predicate_counts = schema_payload.get("predicate_counts", {})
    summaries = predicate_summaries(schema, predicate_counts)
    predicates = [
        predicate_iri
        for predicate_iri, _summary in sorted(
            summaries.items(),
            key=lambda item: (-item[1]["count"], local_name(item[0])),
        )[:predicate_doc_limit]
    ]
    predicate_examples = fetch_predicate_examples(endpoint, predicates, limit=predicate_example_limit, timeout=timeout)
    docs = build_docs(
        endpoint,
        schema,
        predicate_counts=predicate_counts,
        predicate_examples=predicate_examples,
    )

    schema_path = output_dir / "schema.json"
    docs_path = output_dir / "docs.jsonl"
    entities_path = output_dir / "entities.jsonl"
    summary_path = output_dir / "summary.json"

    write_json(schema_path, {"prefixes_map": PREFIXES, **schema_payload})
    write_jsonl(docs_path, docs)
    write_jsonl(entities_path, entities)
    summary = {
        "endpoint_url": endpoint,
        "schema_classes": len(schema),
        "schema_predicate_pairs": sum(len(predicates) for predicates in schema.values()),
        "docs": len(docs),
        "predicate_docs": sum(1 for doc in docs if doc.get("doc_type") == "SPARQL endpoints predicate schema"),
        "entities": len(entities),
        "duration_seconds": time.perf_counter() - started,
        "outputs": {
            "schema": str(schema_path),
            "docs": str(docs_path),
            "entities": str(entities_path),
        },
    }
    write_json(summary_path, summary)
    return summary
