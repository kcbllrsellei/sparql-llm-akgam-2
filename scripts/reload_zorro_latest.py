from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import requests
from rdflib import Dataset

OLD_BASE = "https://w3id.org/zorro"
NEW_BASE = "https://w3id.org/ZorroOntology"
DEFAULT_SOURCE = Path("../zorro")
DEFAULT_ENDPOINT = "http://localhost:7200/repositories/zorro-latest"
DEFAULT_FILES = (
    "FinalAircraftOntology.ttl",
    "extractions_regex.trig",
    "troubleshooting.trig",
    "parts.trig",
    "functions.trig",
    "parts-catalog.ttl",
    "part-links-regex.ttl",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize and reload the frozen AKGAM named-graph bundle.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--manifest", type=Path, default=Path("data/akgam/latest/import_manifest.json"))
    parser.add_argument("--files", nargs="+", default=DEFAULT_FILES, help="Files under generated-rdf to import.")
    parser.add_argument("--replace", action="store_true", help="Clear zorro-latest and import; otherwise only validate.")
    args = parser.parse_args()

    if args.endpoint.rstrip("/").rsplit("/", 1)[-1] != "zorro-latest":
        parser.error("Refusing to modify a repository other than zorro-latest.")

    files = [args.source_root / "generated-rdf" / name for name in args.files]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error(f"Missing RDF files: {', '.join(missing)}")

    source_commit = subprocess.check_output(
        ["git", "-C", str(args.source_root), "rev-parse", "HEAD"], text=True
    ).strip()
    manifest = {
        "source_commit": source_commit,
        "source_root": str(args.source_root),
        "endpoint": args.endpoint,
        "normalization": {OLD_BASE: NEW_BASE},
        "files": [],
    }

    with tempfile.TemporaryDirectory(prefix="zorro-latest-") as temp_dir:
        temp_root = Path(temp_dir)
        dataset = Dataset(default_union=True)
        normalized_files = []
        for source in files:
            original = source.read_bytes()
            normalized = original.replace(OLD_BASE.encode(), NEW_BASE.encode())
            target = temp_root / source.name
            target.write_bytes(normalized)
            dataset.parse(target, format="trig" if source.suffix == ".trig" else "turtle")
            normalized_files.append(target)
            manifest["files"].append(
                {
                    "name": source.name,
                    "replacements": original.count(OLD_BASE.encode()),
                    "source_sha256": sha256(original),
                    "normalized_sha256": sha256(normalized),
                }
            )

        manifest["parsed_triples"] = len(dataset)
        if not args.replace:
            print(json.dumps(manifest, indent=2))
            return 0

        response = requests.delete(f"{args.endpoint}/statements", timeout=60)
        response.raise_for_status()
        for path in normalized_files:
            response = requests.post(
                f"{args.endpoint}/statements",
                data=path.read_bytes(),
                headers={"Content-Type": "application/x-trig" if path.suffix == ".trig" else "text/turtle"},
                timeout=300,
            )
            response.raise_for_status()
            print(f"Imported {path.name}")

        response = requests.post(
            args.endpoint,
            data={"query": "SELECT (COUNT(*) AS ?triples) WHERE { ?s ?p ?o }"},
            headers={"Accept": "application/sparql-results+json"},
            timeout=60,
        )
        response.raise_for_status()
        manifest["graphdb_triples_with_inference"] = int(
            response.json()["results"]["bindings"][0]["triples"]["value"]
        )
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"manifest": str(args.manifest), "triples": manifest["graphdb_triples_with_inference"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
