from akgam_text2sparql import sparql


class FakeResult:
    def __init__(self, value):
        self.value = value

    def convert(self):
        return self.value

    def info(self):
        return {"content-type": "application/sparql-results+json"}


class FakeWrapper:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.queryType = "SELECT"

    def setQuery(self, query):
        self.queryType = query.split()[0].upper()

    def setMethod(self, _method):
        pass

    def setTimeout(self, timeout):
        self.timeout = timeout

    def setReturnFormat(self, return_format):
        self.return_format = return_format

    def query(self):
        value = b"<s> <p> <o> ." if self.queryType == "CONSTRUCT" else {"results": {"bindings": []}}
        return FakeResult(value)


def test_sparqlwrapper_handles_json_and_rdf(monkeypatch) -> None:
    monkeypatch.setattr(sparql, "SPARQLWrapper", FakeWrapper)

    select = sparql.execute_sparql("SELECT * WHERE {}", endpoint="http://example.test", timeout=5)
    construct = sparql.execute_sparql("CONSTRUCT {} WHERE {}", endpoint="http://example.test", timeout=5)

    assert select["result"] == {"results": {"bindings": []}}
    assert construct["result"] == "<s> <p> <o> ."
