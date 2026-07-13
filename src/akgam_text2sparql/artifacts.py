from __future__ import annotations

import csv
import hashlib
import subprocess
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .config import DEFAULT_RESULTS_DIR, ExperimentConfig
from .io import append_jsonl, platform_metadata, timestamp_slug, utc_now, write_json
from .sparql import aggregate


def model_slug(model: str) -> str:
    return model.replace("/", "-").replace(":", "-").replace(".", "-").lower()


def make_run_dir(strategy: str, model: str, output_dir: Path | None = None) -> Path:
    if output_dir is not None:
        return output_dir
    return DEFAULT_RESULTS_DIR / f"{timestamp_slug()}-{strategy}-{model_slug(model)}"


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        return result.stdout.strip()
    except Exception:
        return None


def package_versions() -> dict[str, str | None]:
    versions = {}
    for package in ("sparql-llm", "langchain", "langchain-openai", "langchain-core", "qdrant-client", "fastembed"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def provenance() -> dict[str, Any]:
    """Environment fingerprint recorded in every run and matrix setup."""
    return {"package_versions": package_versions(), "git_commit": git_commit(), **platform_metadata()}


def write_manifest(manifest_path: Path, *, root_key: str, root_dir: Path, files: list[Path], status: str) -> None:
    """Checksummed inventory of a run or matrix directory."""
    write_json(
        manifest_path,
        {
            "status": status,
            "updated_at": utc_now(),
            root_key: str(root_dir),
            "files": {
                path.name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size if path.exists() else 0}
                for path in files
            },
        },
    )


class RunArtifacts:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.setup_json_path = run_dir / "run_setup.json"
        self.debug_path = run_dir / "debug_questions.jsonl"
        self.analysis_path = run_dir / "analysis_results.jsonl"
        self.report_json_path = run_dir / "report.json"
        self.metrics_csv_path = run_dir / "metrics.csv"
        self.report_md_path = run_dir / "report.md"
        self.manifest_path = run_dir / "manifest.json"

    def append_question(self, debug_record: dict[str, Any], analysis_record: dict[str, Any]) -> None:
        append_jsonl(self.debug_path, debug_record)
        append_jsonl(self.analysis_path, analysis_record)

    def write_setup(self, setup: dict[str, Any]) -> None:
        write_json(self.setup_json_path, setup)

    def write_report(self, setup: dict[str, Any], analysis_results: list[dict[str, Any]], debug_results: list[dict[str, Any]]) -> None:
        metrics = aggregate(analysis_results) if analysis_results else {}
        report = {"setup": setup, "metrics": metrics, "results": analysis_results, "debug_record_count": len(debug_results)}
        write_json(self.report_json_path, report)
        write_metrics_csv(self.metrics_csv_path, metrics)
        write_markdown_report(self.report_md_path, report)
        self.write_manifest(setup.get("status", "unknown"))

    def write_manifest(self, status: str) -> None:
        files = [
            self.setup_json_path,
            self.debug_path,
            self.analysis_path,
            self.report_json_path,
            self.metrics_csv_path,
            self.report_md_path,
        ]
        write_manifest(self.manifest_path, root_key="run_dir", root_dir=self.run_dir, files=files, status=status)


def base_setup(
    *,
    strategy: str,
    config: ExperimentConfig,
    run_dir: Path,
    query_root: Path,
    question_count: int,
    triple_count: int | None,
    paths: dict[str, Path | None],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    setup = {
        "created_at": utc_now(),
        "status": "initialized",
        "strategy": strategy,
        "config": config.to_dict(),
        "run_dir": str(run_dir),
        "query_root": str(query_root),
        "question_count": question_count,
        "endpoint_triple_count": triple_count,
        "paths": {key: str(value) if value else None for key, value in paths.items()},
        "metadata_hashes": {key: sha256_file(value) for key, value in paths.items() if value},
        **provenance(),
        "prompt_hashes": {},
    }
    if extra:
        setup.update(extra)
    return setup


def write_metrics_csv(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        for key, value in sorted(metrics.items()):
            writer.writerow([key, value])


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    metrics = report.get("metrics") or {}
    setup = report.get("setup") or {}
    lines = [
        "# AKGAM Text2SPARQL Benchmark",
        "",
        f"- Generation strategy: `{setup.get('strategy')}`",
        f"- Grounding condition: `{setup.get('grounding')}`",
        f"- Model: `{(setup.get('config') or {}).get('model')}`",
        f"- Questions: {metrics.get('questions_evaluated', 0)}",
        f"- Exact matches: {metrics.get('exact_matches', 0)}",
        f"- Accuracy (answer-key exact): {metrics.get('accuracy', 0.0):.3f}",
        f"- Strict accuracy (full-table exact): {metrics.get('strict_accuracy', 0.0):.3f}",
        f"- Macro F1: {metrics.get('macro_f1', 0.0):.3f}",
        f"- Micro F1: {metrics.get('micro_f1', 0.0):.3f}",
        "",
        "| ID | Exact | F1 | Gold Rows | Generated Rows |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for result in report.get("results", []):
        lines.append(
            f"| `{result.get('id')}` | {result.get('exact_match')} | {float(result.get('f1', 0.0)):.3f} | "
            f"{result.get('gold_row_count', 0)} | {result.get('generated_row_count', 0)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
