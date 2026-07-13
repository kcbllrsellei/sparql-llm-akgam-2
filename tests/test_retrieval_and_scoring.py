from pathlib import Path

from akgam_text2sparql.config import config_for_strategy
from akgam_text2sparql.retrieval import build_prompt, class_entity_records, core_schema_docs, retrieve_records
from akgam_text2sparql.sparql import (
    CompetencyQuestion,
    canonical_value,
    ensure_endpoint_comment,
    extract_candidate_sparql,
    project_prediction,
    score_rows,
    scoring_projection,
)


def score(gold_rows, predicted_rows):
    gold = scoring_projection(gold_rows)
    return score_rows(gold, project_prediction(predicted_rows, gold))


def test_scoring_uses_answer_entities_not_helper_columns() -> None:
    gold = [(':LowOilPressure', ':BlockedOilPassage'), (':LowOilPressure', ':LowOilQuantity')]
    predicted = [(':BlockedOilPassage', 'Blocked oil passage'), (':LowOilQuantity', 'Low oil quantity')]
    assert score(gold, predicted).exact_match

    label_gold = [('Accurate oil pressure reading', '1')]
    with_iri = [(':AccurateOilPressureReading', 'Accurate oil pressure reading', '1')]
    assert score(label_gold, with_iri).exact_match


def test_scoring_reconstructs_aggregated_entity_lists() -> None:
    gold = [(':Wire', canonical_value(':FailureToStart, :LowPower'), '2')]
    long_form = [(':FailureToStart', ':Wire'), (':LowPower', ':Wire')]
    extra = long_form + [(':HighTemperature', ':Wire')]

    assert score(gold, long_form).exact_match
    assert not score(gold, extra).exact_match


def test_scoring_requires_relation_keys() -> None:
    gold = [(':AssemblyA', ':FunctionA'), (':AssemblyB', ':FunctionB')]
    predicted = [(':FunctionA',), (':FunctionB',)]
    assert score(gold, predicted).f1 == 0.0


def test_entity_grounding_matches_names_and_part_numbers() -> None:
    entities = [
        {"label": "Low Oil Pressure", "curie": ":LowOilPressure", "search_text": "Low Oil Pressure Problem"},
        {"label": "partnr STD-475", "curie": ":partnr-STD-475", "part_number": "STD-475", "search_text": "STD-475 Part"},
    ]
    fields = ["label", "curie", "part_number", "search_text"]

    assert retrieve_records(entities, "What causes Low Oil Pressure?", k=1, text_fields=fields)[0]["curie"] == ":LowOilPressure"
    assert retrieve_records(entities, "assemblies for STD-475", k=1, text_fields=fields)[0]["curie"] == ":partnr-STD-475"


def test_prompt_uses_paper_grounding_layers_and_strategy_contracts() -> None:
    question = CompetencyQuestion("q", Path("q.rq"), "group", "Which problems mention Cylinder 2?", "SELECT * WHERE {}")
    direct = build_prompt(
        question,
        config=config_for_strategy("direct_generation"),
        schema_docs=[{"question": "Schema", "answer": ":involves :Part"}],
        entities=[{"label": "Cylinder 2", "curie": ":Cylinder2"}],
    )
    agentic_without_grounding = build_prompt(
        question,
        config=config_for_strategy(
            "agentic_exploration",
            use_ontology_primer=False,
            use_schema_retrieval=False,
            use_entity_grounding=False,
        ),
        schema_docs=[{"question": "SECRET SCHEMA", "answer": ":secret"}],
        entities=[{"label": "SECRET ENTITY", "curie": ":Secret"}],
    )

    assert "AKGAM core schema" in direct and "Retrieved schema" in direct and "Entity matches" in direct
    assert "Return exactly one `sparql` markdown code block" in direct
    assert "SECRET" not in agentic_without_grounding
    assert "submit_final_query" in agentic_without_grounding


def test_schema_retrieval_prefers_question_intent() -> None:
    docs = [
        {"question": "Low Compression Problem", "answer": "shape { :location xsd:string }", "iri": "https://w3id.org/ZorroOntology#LowCompressionProblem", "doc_type": "SPARQL endpoints classes schema"},
        {"question": "Problem", "answer": "shape { :hasCause :Cause }", "iri": "https://w3id.org/ZorroOntology#Problem", "doc_type": "SPARQL endpoints classes schema"},
        {"question": "Cause", "answer": "shape { rdfs:label xsd:string }", "iri": "https://w3id.org/ZorroOntology#Cause", "doc_type": "SPARQL endpoints classes schema"},
    ]
    matches = retrieve_records(docs, 'Which causes are documented for "Low Oil Pressure"?', k=2, text_fields=["question", "answer"])
    assert [item["iri"].rsplit("#", 1)[-1] for item in matches] == ["Problem", "Cause"]


def test_class_entities_support_class_named_questions() -> None:
    docs = [
        {"doc_type": "SPARQL endpoints classes schema", "iri": "https://w3id.org/ZorroOntology#Baffle", "answer": "shape:Baffle {\n a [ :Baffle ] ;\n :atCylinder [ xsd:integer ] ;\n rdfs:label [ xsd:string ]\n}"},
        {"doc_type": "SPARQL endpoints classes schema", "iri": "https://w3id.org/ZorroOntology#Low", "answer": "shape:Low {\n a [ :Low ] ;\n rdfs:label [ xsd:string ]\n}"},
    ]
    records = class_entity_records(docs)
    assert [record["curie"] for record in records] == [":Baffle"]


def test_core_schema_fallback_uses_top_level_classes() -> None:
    docs = [
        {"iri": "https://w3id.org/ZorroOntology#Problem"},
        {"iri": "https://w3id.org/ZorroOntology#Baffle"},
        {"iri": "https://w3id.org/ZorroOntology#Action"},
    ]
    assert [item["iri"].rsplit("#", 1)[-1] for item in core_schema_docs(docs, 8)] == ["Problem", "Action"]


def test_sparql_extraction_and_endpoint_comment() -> None:
    candidate = extract_candidate_sparql("```sparql\nSELECT ?s WHERE { ?s ?p ?o }\n```", "http://example.test/sparql")
    assert ensure_endpoint_comment(candidate["query"], candidate["endpoint_url"]).startswith("#+ endpoint: http://example.test/sparql")
