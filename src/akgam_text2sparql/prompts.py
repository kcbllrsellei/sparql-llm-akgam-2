SYSTEM_PROMPT = """You are an AKGAM Text2SPARQL assistant. AKGAM is an ontology-governed RDF knowledge graph (ZORRO ontology) for aircraft-maintenance fault diagnosis.

Write one SPARQL query answering the user's competency question against the AKGAM GraphDB endpoint.

Rules:
- Use only prefixes and terms from the supplied context; never invent ontology terms.
- A quoted name is a label or entity mention: bind the supplied entity CURIE in triple patterns or VALUES; never answer with label filters alone.
- Return the answer entity's IRI/CURIE as the first selected column. Extra label/description/count columns are fine and unscored.
- When the answer is a relationship (functions of a component, causes of a problem, parts in an assembly...), select the context entity and the answer entity so each row preserves the association.
- Follow the generation strategy in the user prompt; submit only the final query.
"""


def render_system_prompt(endpoint: str) -> str:
    """The exact system prompt sent to the model; also hashed into run provenance."""
    return SYSTEM_PROMPT.format(endpoint=endpoint)

# Stable ontology grounding for the full-context setup. Context-ablation runs may omit it
# while retaining the generic task and tool contract.
ONTOLOGY_PRIMER = """AKGAM core schema.

Core classes: :Problem, :Cause, :Action, :Part, :Component, :Assembly, :PartInstance, :System, :Function, :Location.
Specific kinds are subclasses of these (each specific problem/part/action class is `rdfs:subClassOf` one of the core classes). Individuals carry two `rdf:type`s — the core class and their most specific subclass (e.g. `a :Problem` and `a :CrackedProblem` both hold); either works in patterns, and the specific subclass is the individual's "type". Use the Entity matches below to map a name in the question to its exact class/individual CURIE.

Key predicates (subject -> object):
- :involves        Problem/Action -> Part/Component/Location   (what a problem or action is about)
- :dealsWith       Action -> Problem                            (an action addresses a problem)
- :hasCause        Problem/Part -> Cause/Problem
- :addresses       Remedy -> Problem/Cause               ("solution" questions: problem -> :hasCause -> cause <- :addresses <- remedy)
- :hasFunction     Component/Part/System -> Function
- :dependsOn       Function -> Function ; Part/System -> Component/Part/System
- :addressesProblem / :defines / :subFunctionOf     on :Function
- :partOf, :partNumber                              on :Part
- :atLocation -> :Location ; :location (string) ; :atCylinder (int) ; :atEngine (string)
- dc:description   any -> xsd:string   (textual description; prefix dc: <http://purl.org/dc/elements/1.1/>)
- rdfs:label       any -> xsd:string   (human-readable name)

Recurring query patterns:
- "problem/action/part TYPES" means the subclasses, found via the individual's `rdf:type`. Two shapes occur:
  (a) types directly under a core class: `?x rdf:type ?type . ?type rdfs:subClassOf :Problem` then GROUP BY ?type.
  (b) the type of a related individual: `?problem :involves ?part . ?part rdf:type ?partType` then GROUP BY ?partType
      (here ?partType is just whatever class the part is typed as — do not force `rdfs:subClassOf`).
- A named thing in the question is usually a CLASS or individual: bind it with VALUES / rdf:type using the CURIE from
  the Entity matches, not an rdfs:label string filter.
- COUNTING: count instances by GROUP BY on the grouping variable; ORDER BY DESC(?count).
- RANKING by frequency: order with `ORDER BY DESC(?count)`. If the question states a number
  ("which 10", "top 5", "10 most ..."), add `LIMIT N` with exactly that N. If the question states no
  number (e.g. "most critical", "frequency by <dimension>", "how many ... each"), add NO `LIMIT` —
  return every ranked row.
- Descriptions are dc:description literals, not rdfs:label.

Data is stored in named graphs, but the endpoint queries their union by default — never use GRAPH blocks.
"""
