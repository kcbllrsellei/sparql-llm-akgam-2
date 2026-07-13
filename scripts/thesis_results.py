from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

SEED = 20260708
BOOTSTRAPS = 10_000
PERMUTATIONS = 100_000
EXPERIMENT_1 = Path("results/matrices/20260708T105208Z-matrix")
EXPERIMENT_2 = Path("results/matrices/20260708T172021Z-matrix")
BAD_GOLD_IDS = {
    "logbook/03-top10-problematic-parts",
    "logbook/05-action-types-cracked-baffle",
    "logbook/06-problem-types-for-baffle",
    "logbook/07-problemtype-frequency-by-location",
    "logbook/12-top10-action-types",
}
MODEL_NAMES = {
    "openrouter/deepseek/deepseek-v4-flash": "DeepSeek V4 Flash",
    "openrouter/xiaomi/mimo-v2.5": "Xiaomi MiMo V2.5",
    "openrouter/z-ai/glm-5.2": "GLM 5.2",
}
GROUNDING_ORDER = (
    "none",
    "ontology_primer",
    "schema_retrieval",
    "entity_grounding",
    "ontology_schema",
    "ontology_entities",
    "schema_entities",
    "full",
)


def repository_root(start: Path | None = None) -> Path:
    path = (start or Path.cwd()).resolve()
    for candidate in (path, *path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Run from the sparql-llm-akgam checkout.")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str) -> float:
    if key in {"exact_match", "strict_exact_match"}:
        return float(row[key] == "True")
    return float(row[key])


def grouped_mean(rows: list[dict[str, str]], keys: tuple[str, ...], value: str) -> dict[tuple[str, ...], float]:
    groups: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(number(row, value))
    return {key: statistics.fmean(values) for key, values in groups.items()}


def mean_sd(rows: list[dict[str, str]], value: str) -> tuple[float, float]:
    values = [number(row, value) for row in rows]
    return statistics.fmean(values), statistics.pstdev(values)


def percentile_ci(values: list[float], *, seed: int = SEED, samples: int = BOOTSTRAPS) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(samples))
    return means[round(0.025 * (samples - 1))], means[round(0.975 * (samples - 1))]


def sign_flip_p(values: list[float], *, seed: int = SEED, samples: int = PERMUTATIONS) -> float:
    rng = random.Random(seed)
    observed = abs(statistics.fmean(values))
    n = len(values)
    exceedances = sum(
        abs(sum(value if rng.getrandbits(1) else -value for value in values) / n) >= observed - 1e-15
        for _ in range(samples)
    )
    return (exceedances + 1) / (samples + 1)


def exact_sign_p(values: list[float]) -> float:
    nonzero = [value for value in values if value]
    positives = sum(value > 0 for value in nonzero)
    n = len(nonzero)
    if not n:
        return 1.0
    lower = sum(math.comb(n, k) for k in range(positives + 1)) / 2**n
    upper = sum(math.comb(n, k) for k in range(positives, n + 1)) / 2**n
    return min(1.0, 2 * min(lower, upper))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    n = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, (n - rank) * p_values[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def paired_differences(
    rows: list[dict[str, str]], value: str, left: tuple[str, str], right: tuple[str, str], model: str
) -> list[float]:
    selected = [row for row in rows if row["model"] == model]
    means = grouped_mean(selected, ("strategy", "grounding", "id"), value)
    ids = sorted({row["id"] for row in selected})
    return [means[(left[0], left[1], item)] - means[(right[0], right[1], item)] for item in ids]


def markdown_table(headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def strategy_results(metrics: list[dict[str, str]]) -> list[tuple[object, ...]]:
    output = []
    for model in MODEL_NAMES:
        for strategy in ("direct_generation", "agentic_exploration"):
            rows = [row for row in metrics if row["model"] == model and row["strategy"] == strategy]
            accuracy = mean_sd(rows, "accuracy")
            f1 = mean_sd(rows, "macro_f1")
            calls = mean_sd(rows, "mean_tool_calls")
            cost = statistics.fmean(number(row, "total_cost") for row in rows)
            output.append(
                (
                    MODEL_NAMES[model],
                    "direct" if strategy == "direct_generation" else "agentic",
                    f"{100 * accuracy[0]:.1f} +/- {100 * accuracy[1]:.1f}",
                    f"{f1[0]:.3f} +/- {f1[1]:.3f}",
                    "--" if strategy == "direct_generation" else f"{calls[0]:.1f} +/- {calls[1]:.1f}",
                    f"{cost:.3f}",
                )
            )
    return output


def strategy_statistics(questions: list[dict[str, str]]) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for metric, value in (("Exact match", "exact_match"), ("Macro-F1", "f1")):
        family: dict[str, float] = {}
        vectors: dict[str, list[float]] = {}
        for model in MODEL_NAMES:
            vector = paired_differences(
                questions, value, ("agentic_exploration", "full"), ("direct_generation", "full"), model
            )
            vectors[model] = vector
            family[model] = sign_flip_p(vector)
        adjusted = holm(family)
        for model in MODEL_NAMES:
            vector = vectors[model]
            results.append(
                {
                    "metric": metric,
                    "model": MODEL_NAMES[model],
                    "difference": statistics.fmean(vector),
                    "ci": percentile_ci(vector),
                    "p": family[model],
                    "holm_p": adjusted[model],
                    "sign_p": exact_sign_p(vector),
                }
            )
        pooled = [statistics.fmean(vectors[model][index] for model in MODEL_NAMES) for index in range(26)]
        results.append(
            {
                "metric": metric,
                "model": "Pooled",
                "difference": statistics.fmean(pooled),
                "ci": percentile_ci(pooled),
                "p": sign_flip_p(pooled),
                "holm_p": None,
                "sign_p": exact_sign_p(pooled),
            }
        )
    return results


def grounding_results(metrics: list[dict[str, str]]) -> list[tuple[object, ...]]:
    output = []
    for grounding in GROUNDING_ORDER:
        rows = [row for row in metrics if row["grounding"] == grounding]
        accuracy = mean_sd(rows, "accuracy")
        f1 = mean_sd(rows, "macro_f1")
        calls = mean_sd(rows, "mean_tool_calls")
        cost = statistics.fmean(number(row, "total_cost") for row in rows)
        output.append(
            (
                grounding,
                f"{100 * accuracy[0]:.1f} +/- {100 * accuracy[1]:.1f}",
                f"{f1[0]:.3f} +/- {f1[1]:.3f}",
                f"{calls[0]:.1f} +/- {calls[1]:.1f}",
                f"{cost:.3f}",
            )
        )
    return output


def grounding_statistics(questions: list[dict[str, str]]) -> dict[str, object]:
    means = {
        value: grouped_mean(questions, ("grounding", "id"), value) for value in ("exact_match", "tool_call_count")
    }
    ids = sorted({row["id"] for row in questions})
    output: dict[str, object] = {}
    for value in means:
        vector = [means[value][("full", item)] - means[value][("none", item)] for item in ids]
        output[value] = {
            "difference": statistics.fmean(vector),
            "ci": percentile_ci(vector),
            "p": sign_flip_p(vector),
            "sign_p": exact_sign_p(vector),
            "decreases": sum(item < 0 for item in vector),
            "unchanged": sum(item == 0 for item in vector),
        }
    marginal = {}
    for flag in ("use_ontology_primer", "use_schema_retrieval", "use_entity_grounding"):
        marginal[flag] = {}
        for value in ("exact_match", "tool_call_count"):
            flag_means = grouped_mean(questions, (flag, "id"), value)
            vector = [flag_means[("True", item)] - flag_means[("False", item)] for item in ids]
            marginal[flag][value] = statistics.fmean(vector)
    output["marginal"] = marginal
    return output


def validate_manifest(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for metadata in manifest["files"].values():
        path = repository_root() / metadata["path"]
        assert path.stat().st_size == metadata["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]


def build_report(root: Path | None = None) -> str:
    root = repository_root(root)
    experiment_1 = root / EXPERIMENT_1
    experiment_2 = root / EXPERIMENT_2
    validate_manifest(experiment_1)
    validate_manifest(experiment_2)
    metrics_1 = read_csv(experiment_1 / "matrix_metrics.csv")
    questions_1 = read_csv(experiment_1 / "matrix_questions.csv")
    metrics_2 = read_csv(experiment_2 / "matrix_metrics.csv")
    questions_2 = read_csv(experiment_2 / "matrix_questions.csv")

    assert len(metrics_1) == 30 and len(questions_1) == 780
    assert len(metrics_2) == 24 and len(questions_2) == 624
    assert len({row["id"] for row in questions_1}) == 26
    assert len({row["id"] for row in questions_2}) == 26

    strategy = strategy_results(metrics_1)
    statistics_rows = strategy_statistics(questions_1)
    grounding = grounding_results(metrics_2)
    grounding_stats = grounding_statistics(questions_2)

    strict = grouped_mean(questions_1, ("model", "strategy"), "strict_exact_match")
    never_solved = sorted(
        item for item in {row["id"] for row in questions_1} if not any(row["exact_match"] == "True" for row in questions_1 if row["id"] == item)
    )
    clean = [row for row in questions_1 if row["id"] not in BAD_GOLD_IDS]
    clean_accuracy = grouped_mean(clean, ("model", "strategy", "repeat_index"), "exact_match")
    sensitivity = []
    for model in MODEL_NAMES:
        for strategy_name in ("direct_generation", "agentic_exploration"):
            values = [value for (m, s, _), value in clean_accuracy.items() if m == model and s == strategy_name]
            sensitivity.append((MODEL_NAMES[model], strategy_name, f"{100 * statistics.fmean(values):.1f}"))

    expected_strategy = {
        ("DeepSeek V4 Flash", "direct"): (55.4, 0.726),
        ("DeepSeek V4 Flash", "agentic"): (60.8, 0.844),
        ("Xiaomi MiMo V2.5", "direct"): (53.1, 0.630),
        ("Xiaomi MiMo V2.5", "agentic"): (60.8, 0.824),
        ("GLM 5.2", "direct"): (47.7, 0.629),
        ("GLM 5.2", "agentic"): (58.5, 0.779),
    }
    for row in strategy:
        accuracy = float(str(row[2]).split()[0])
        f1 = float(str(row[3]).split()[0])
        assert (accuracy, f1) == expected_strategy[(str(row[0]), str(row[1]))]
    assert round(float(grounding_stats["tool_call_count"]["difference"]), 1) == -4.9
    assert never_solved == sorted(BAD_GOLD_IDS | {"documentation/05-part-assemblies-std-475", "documentation/13-function-component-counts"})

    stat_table = []
    for row in statistics_rows:
        low, high = row["ci"]
        stat_table.append(
            (
                row["metric"],
                row["model"],
                f"{row['difference']:+.3f}",
                f"[{low:+.3f}, {high:+.3f}]",
                f"{row['p']:.4f}",
                "--" if row["holm_p"] is None else f"{row['holm_p']:.4f}",
            )
        )

    exact_ground = grounding_stats["exact_match"]
    calls_ground = grounding_stats["tool_call_count"]
    lines = [
        "# Thesis result reproduction",
        "",
        f"Seed: `{SEED}`; bootstrap resamples: `{BOOTSTRAPS}`; sign-flip permutations: `{PERMUTATIONS}`.",
        "",
        "## Initial grounding layers",
        "",
        markdown_table(
            ("Layer", "Pool size", "Per question"),
            [("Primer", "1", "always"), ("Schema/predicate", "44 + 17 + 2", "<= 8"), ("Resources", "12,869", "<= 8")],
        ),
        "",
        "## Experiment 1: interaction strategy",
        "",
        markdown_table(("Model", "Strategy", "Accuracy (%)", "Macro-F1", "Tool calls", "Cost ($)"), strategy),
        "",
        "## Experiment 1: paired question-level statistics",
        "",
        markdown_table(("Metric", "Model", "Mean diff.", "95% CI", "p", "Holm p"), stat_table),
        "",
        "## Experiment 2: grounding ablation",
        "",
        markdown_table(("Grounding", "Accuracy (%)", "Macro-F1", "Tool calls", "Cost ($)"), grounding),
        "",
        "## Experiment 2: full minus none",
        "",
        f"Exact match: {exact_ground['difference']:+.3f}, 95% CI [{exact_ground['ci'][0]:+.3f}, {exact_ground['ci'][1]:+.3f}], p={exact_ground['p']:.4f}.",
        f"Tool calls: {calls_ground['difference']:+.3f}, 95% CI [{calls_ground['ci'][0]:+.3f}, {calls_ground['ci'][1]:+.3f}], p={calls_ground['p']:.6f}; decreases for {calls_ground['decreases']} of 26 questions.",
        "",
        "## Sensitivity and audit checks",
        "",
        markdown_table(("Model", "Strategy", "21-item accuracy (%)"), sensitivity),
        "",
        "Strict full-table exact-match accuracy (five-repeat mean):",
        "",
        *[
            f"- {MODEL_NAMES[model]}, {strategy_name}: {100 * strict[(model, strategy_name)]:.1f}%"
            for model in MODEL_NAMES
            for strategy_name in ("direct_generation", "agentic_exploration")
        ],
        "",
        "Never solved under projected exact match: " + ", ".join(f"`{item}`" for item in never_solved) + ".",
        "",
        "All matrix dimensions, file sizes, SHA-256 hashes, and displayed aggregate assertions passed.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_report())
