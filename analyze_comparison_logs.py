"""Compare the five RAOCPS seed logs (five-seeds) and the five
OCSP logs (ocps_data) against the original order-management log.

For every simulated log, and every object type, the script reports:
  - the number of objects of each type;
  - the EMD between the flattened logs;
  - the cycle times (mean and std, in days);
the EMD of the relationship paths at depths 1..4 between the objects
(typed walks over the event co-occurrence graph) and the multiplicity
(schema) distributions along typed relationship paths, reported both
as the total-variation distance of the cardinality histograms and as
the Wasserstein-1 (EMD) distance of the raw cardinality samples.
"""

import json
import logging.config
import pathlib

import numpy as np
import pandas as pd
import pm4py
from Levenshtein import distance as levenshtein_distance
from pm4py.algo.evaluation.earth_mover_distance.variants import (
    pyemd as emd_variant,
)

import log_config
from raocps.core import artifacts
from raocps.discovery import training
from raocps.model import distributions, object_type_graph

# ruff: noqa: T201 -- the report is deliberately printed to the console.
logging.config.dictConfig(log_config.log_config())

GROUND_TRUTH = pathlib.Path("data/order-management-without-resources.sqlite")
SEEDS_DIR = pathlib.Path("five-seeds")
OCSP_DIR = pathlib.Path("ocps_data")
OUTPUT = SEEDS_DIR / "seed-log-analysis.json"

MAX_RELATIONSHIP_DEPTH = 4
SCHEMA_DEPTH = 3

SEED_GLOB = "order-management-without-resources-seed*.sqlite"
OCSP_GLOB = "simulated_ocel*.jsonocel"


def read_ocel(path: pathlib.Path) -> pm4py.OCEL:
    if path.suffix == ".jsonocel":
        # The OCSP logs are OCEL 1.0 jsonocel files.
        return pm4py.read_ocel(path.as_posix())
    return artifacts.read_source_ocel(path)


def _seed_paths() -> list[pathlib.Path]:
    return sorted(SEEDS_DIR.glob(SEED_GLOB))


def _ocsp_paths() -> list[tuple[str, pathlib.Path]]:
    unnumbered = OCSP_DIR / "simulated_ocel.jsonocel"
    numbered = sorted(OCSP_DIR.glob("simulated_ocel_[0-9].jsonocel"))
    names = [f"ocsp-{index}" for index in range(1, len(numbered) + 2)]
    paths: list[pathlib.Path] = []
    for file in numbered:
        paths.append(file)
    if unnumbered.exists():
        paths.append(unnumbered)
    return list(zip(names, paths, strict=True))


def _object_counts(ocel: pm4py.OCEL) -> dict[str, int]:
    return ocel.objects["ocel:type"].value_counts().to_dict()


def _flat_log(ocel: pm4py.OCEL, object_type: str) -> pd.DataFrame:
    return pd.DataFrame(
        pm4py.ocel_flattening(ocel, object_type).sort_values(
            ["case:concept:name", "time:timestamp"], kind="stable"
        )
    )


def _language(flat: pd.DataFrame) -> dict[tuple[str, ...], float]:
    variants: pd.Series = flat.groupby("case:concept:name", sort=False)[
        "concept:name"
    ].agg(tuple)
    total = len(variants)
    counts: dict[tuple[str, ...], float] = {}
    for value in variants.to_numpy():
        variant: tuple[str, ...] = tuple(value)
        counts[variant] = counts.get(variant, 0.0) + 1.0
    return {variant: count / total for variant, count in counts.items()}


def _cycle_times_days(flat: pd.DataFrame) -> np.ndarray:
    grouped = flat.groupby("case:concept:name")["time:timestamp"]
    spans = grouped.max() - grouped.min()
    return (spans.dt.total_seconds() / 86_400).to_numpy()


def _earth_mover_distance(
    input_language: dict[tuple[str, ...], float],
    sim_language: dict[tuple[str, ...], float],
) -> float:
    all_activities = sorted(
        {activity for variant in input_language for activity in variant}
        | {activity for variant in sim_language for activity in variant}
    )
    if len(all_activities) >= 0x110000:
        raise ValueError("Too many distinct symbols for the char encoding")
    encoded = {
        activity: chr(index) for index, activity in enumerate(all_activities)
    }
    variants_input = [
        ("".join(encoded[activity] for activity in variant), probability)
        for variant, probability in input_language.items()
    ]
    variants_sim = [
        ("".join(encoded[activity] for activity in variant), probability)
        for variant, probability in sim_language.items()
    ]
    hist_input = np.array([probability for _, probability in variants_input])
    hist_sim = np.array([probability for _, probability in variants_sim])
    distance_matrix = np.array(
        [
            [
                levenshtein_distance(input_variant, sim_variant)
                / max(len(input_variant), len(sim_variant))
                for sim_variant, _ in variants_sim
            ]
            for input_variant, _ in variants_input
        ]
    )
    if emd_variant.POTEMDCalculator.is_pot_available():
        return float(
            emd_variant.POTEMDCalculator.emd(
                hist_input, hist_sim, distance_matrix
            )
        )
    return float(
        emd_variant.EMDCalculator.emd(hist_input, hist_sim, distance_matrix)
    )


def _compare_flat_logs(
    input_flat: pd.DataFrame, sim_flat: pd.DataFrame
) -> tuple[float, float, float, float, float]:
    input_cycle_times = _cycle_times_days(input_flat)
    sim_cycle_times = _cycle_times_days(sim_flat)
    distance = _earth_mover_distance(_language(input_flat), _language(sim_flat))
    return (
        float(distance),
        float(np.mean(input_cycle_times)),
        float(np.mean(sim_cycle_times)),
        float(np.std(input_cycle_times)),
        float(np.std(sim_cycle_times)),
    )


def _cooccurrence_adjacency(ocel: pm4py.OCEL) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {}
    relations = ocel.relations
    for object_id in relations["ocel:oid"]:
        adjacency.setdefault(object_id, set())
    for _event_id, group in relations.groupby("ocel:eid", sort=False):
        objects = list(group["ocel:oid"])
        for index, left in enumerate(objects):
            for right in objects[index + 1 :]:
                adjacency[left].add(right)
                adjacency[right].add(left)
    return adjacency


def _typed_walk_distributions(
    ocel: pm4py.OCEL, max_depth: int
) -> dict[int, dict[tuple[str, ...], int]]:
    """Count the walks of each depth over the object co-occurrence graph,
    aggregated by the typed sequence they spell out."""
    adjacency = _cooccurrence_adjacency(ocel)
    type_of = dict(
        zip(
            ocel.objects["ocel:oid"],
            ocel.objects["ocel:type"],
            strict=True,
        )
    )
    ending_at: dict[str, dict[tuple[str, ...], int]] = {}
    for object_id, neighbors in adjacency.items():
        bucket: dict[tuple[str, ...], int] = {}
        for neighbor in neighbors:
            key = (type_of[object_id], type_of[neighbor])
            bucket[key] = bucket.get(key, 0) + 1
        ending_at[object_id] = bucket

    per_depth: dict[int, dict[tuple[str, ...], int]] = {}
    for depth in range(1, max_depth + 1):
        totals: dict[tuple[str, ...], int] = {}
        for walks in ending_at.values():
            for sequence, count in walks.items():
                totals[sequence] = totals.get(sequence, 0) + count
        per_depth[depth] = totals
        next_ending_at: dict[str, dict[tuple[str, ...], int]] = {}
        for object_id, walks in ending_at.items():
            neighbors = adjacency.get(object_id, set())
            if not neighbors:
                continue
            for neighbor in neighbors:
                bucket = next_ending_at.setdefault(neighbor, {})
                for sequence, count in walks.items():
                    key = (*sequence, type_of[neighbor])
                    bucket[key] = bucket.get(key, 0) + count
        ending_at = next_ending_at
        if not ending_at:
            break
    return per_depth


def _sequence_distribution(
    totals: dict[tuple[str, ...], int], anchor_type: str
) -> dict[tuple[str, ...], float]:
    counts = {
        sequence: count
        for sequence, count in totals.items()
        if sequence[0] == anchor_type
    }
    total = sum(counts.values())
    if total == 0:
        return {}
    return {sequence: count / total for sequence, count in counts.items()}


def _relationship_drift(
    input_ocel: pm4py.OCEL,
    sim_ocel: pm4py.OCEL,
    object_types: list[str],
) -> dict[str, object]:
    input_walks = _typed_walk_distributions(input_ocel, MAX_RELATIONSHIP_DEPTH)
    sim_walks = _typed_walk_distributions(sim_ocel, MAX_RELATIONSHIP_DEPTH)
    depths = sorted(
        set(input_walks) | set(sim_walks),
        key=lambda depth: depth,
    )
    per_depth: dict[str, dict[str, dict[str, object]]] = {}
    for depth in depths:
        per_type: dict[str, dict[str, object]] = {}
        for object_type in object_types:
            input_dist = _sequence_distribution(
                input_walks.get(depth, {}), object_type
            )
            sim_dist = _sequence_distribution(
                sim_walks.get(depth, {}), object_type
            )
            per_type[object_type] = {
                "emd": (
                    _earth_mover_distance(input_dist, sim_dist)
                    if input_dist or sim_dist
                    else 0.0
                ),
                "input_walks": int(sum(input_walks.get(depth, {}).values())),
                "sim_walks": int(sum(sim_walks.get(depth, {}).values())),
                "sequences": len(set(input_dist) | set(sim_dist)),
            }
        per_depth[f"depth{depth}"] = per_type
    return per_depth


def _schema_distributions_from_log(
    ocel: pm4py.OCEL, depth: int
) -> distributions.SchemaDistributions:
    object_types = sorted(ocel.objects["ocel:type"].unique().tolist())
    object_model: distributions.ObjectModel = {
        object_type: {} for object_type in object_types
    }
    related_types: set[tuple[str, str]] = set()
    relations = ocel.relations
    for _event_id, group in relations.groupby("ocel:eid", sort=False):
        objects_by_type: dict[str, set[str]] = {}
        for object_type, object_id in zip(
            group["ocel:type"], group["ocel:oid"], strict=True
        ):
            objects_by_type.setdefault(object_type, set()).add(object_id)
        for left_type, left_ids in objects_by_type.items():
            for right_type, right_ids in objects_by_type.items():
                if left_type >= right_type:
                    continue
                related_types.add((left_type, right_type))
                for left_id in left_ids:
                    entry = object_model[left_type].setdefault(
                        left_id, {t: set() for t in object_types}
                    )
                    entry[right_type].update(right_ids)
                for right_id in right_ids:
                    entry = object_model[right_type].setdefault(
                        right_id, {t: set() for t in object_types}
                    )
                    entry[left_type].update(left_ids)

    graph = object_type_graph.ObjectTypeGraph(object_types)
    for left_type, right_type in related_types:
        graph.add_edge_by_names(left_type, right_type)
        graph.add_edge_by_names(right_type, left_type)

    print(related_types)
    print("RT")
    return training.compute_schema_distributions(
        object_model=object_model,
        object_types=object_types,
        evaluation_depth=depth,
        graph=graph,
    )


def _cardinality_histogram(samples: np.ndarray) -> dict[str, float]:
    counts: dict[str, int] = {}
    for value in samples:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {}
    return {key: count / total for key, count in counts.items()}


def _total_variation(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    return 0.5 * sum(
        abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys
    )


def _wasserstein_1(left: np.ndarray, right: np.ndarray) -> float:
    left = np.sort(np.asarray(left, dtype=float))
    right = np.sort(np.asarray(right, dtype=float))
    if left.size == 0 or right.size == 0:
        return float("nan")
    values = np.unique(np.concatenate([left, right]))
    if values.size == 1:
        return 0.0
    total = 0.0
    for index in range(values.size - 1):
        start, stop = values[index], values[index + 1]
        cdf_left = np.searchsorted(left, start, side="right") / left.size
        cdf_right = np.searchsorted(right, start, side="right") / right.size
        total += abs(cdf_left - cdf_right) * (stop - start)
    return float(total)


def _relative_wasserstein(left: np.ndarray, right: np.ndarray) -> float:
    distance = _wasserstein_1(left, right)
    scale = max(np.std(left), np.std(right), 1e-9)
    return distance / scale


def _multiplicity_drift(
    input_schema: distributions.SchemaDistributions,
    sim_schema: distributions.SchemaDistributions,
    object_types: list[str],
) -> dict[str, object]:
    per_type: dict[str, object] = {}
    for object_type in object_types:
        left_paths = input_schema.paths_for(object_type)
        right_paths = sim_schema.paths_for(object_type)
        paths = sorted(set(left_paths) | set(right_paths))
        per_path = {}
        for path in paths:
            if len(path) < 2:
                continue
            left_samples = np.asarray(left_paths.get(path, []))
            right_samples = np.asarray(right_paths.get(path, []))
            per_path[" -> ".join(path)] = {
                "tvd": _total_variation(
                    _cardinality_histogram(left_samples),
                    _cardinality_histogram(right_samples),
                ),
                "emd": _wasserstein_1(left_samples, right_samples),
                "relative": _relative_wasserstein(left_samples, right_samples),
            }
        emd_values = [
            entry["emd"]
            for entry in per_path.values()
            if not np.isnan(entry["emd"])
        ]
        relative_values = [
            entry["relative"]
            for entry in per_path.values()
            if not np.isnan(entry["relative"])
        ]
        per_type[object_type] = {
            "mean_tvd": (
                float(np.mean([entry["tvd"] for entry in per_path.values()]))
                if per_path
                else 0.0
            ),
            "mean_emd": (float(np.mean(emd_values)) if emd_values else 0.0),
            "mean_relative_emd": (
                float(np.mean(relative_values)) if relative_values else 0.0
            ),
            "paths": len(per_path),
            "per_path": per_path,
        }
    tvd_values = [entry["mean_tvd"] for entry in per_type.values()]
    emd_values = [entry["mean_emd"] for entry in per_type.values()]
    relative_values = [
        entry["mean_relative_emd"] for entry in per_type.values()
    ]
    return {
        "mean_tvd": float(np.mean(tvd_values)) if tvd_values else 0.0,
        "mean_emd": float(np.mean(emd_values)) if emd_values else 0.0,
        "mean_relative_emd": (
            float(np.mean(relative_values)) if relative_values else 0.0
        ),
        "per_object_type": per_type,
    }


def _analyze_log(
    input_ocel: pm4py.OCEL, sim_ocel: pm4py.OCEL, label: str
) -> dict[str, object]:
    input_counts = _object_counts(input_ocel)
    sim_counts = _object_counts(sim_ocel)
    object_types = sorted(set(input_counts) & set(sim_counts))

    flattened: dict[str, object] = {}
    for object_type in object_types:
        (
            distance,
            input_mean,
            sim_mean,
            input_std,
            sim_std,
        ) = _compare_flat_logs(
            _flat_log(input_ocel, object_type),
            _flat_log(sim_ocel, object_type),
        )
        flattened[object_type] = {
            "emd": distance,
            "input_mean": input_mean,
            "sim_mean": sim_mean,
            "input_std": input_std,
            "sim_std": sim_std,
        }

    counts = {
        "input": {
            object_type: input_counts.get(object_type, 0)
            for object_type in object_types
        },
        "sim": {
            object_type: sim_counts.get(object_type, 0)
            for object_type in object_types
        },
    }

    relationships = _relationship_drift(input_ocel, sim_ocel, object_types)

    multiplicity = _multiplicity_drift(
        _schema_distributions_from_log(input_ocel, SCHEMA_DEPTH),
        _schema_distributions_from_log(sim_ocel, SCHEMA_DEPTH),
        object_types,
    )

    return {
        "label": label,
        "counts": counts,
        "flattened": flattened,
        "relationships": relationships,
        "multiplicity": multiplicity,
    }


def _print_counts(entry: dict[str, object]) -> None:
    input_counts = entry["counts"]["input"]
    sim_counts = entry["counts"]["sim"]
    parts = []
    for object_type in sorted(entry["counts"]["input"]):
        left = input_counts[object_type]
        right = sim_counts[object_type]
        relative = (right - left) / left if left else float("nan")
        parts.append(
            f"{object_type}: {left} -> {right} ({relative * 100:+.1f}%)"
        )
    print(f"\nobjects: {'; '.join(parts)}")


def _print_flattened(entry: dict[str, object]) -> None:
    print("\nflattened logs  (cycle times in days)")
    print(
        f"{'object type':<12}{'EMD':>10}{'input mean':>12}"
        f"{'sim mean':>10}{'input std':>11}{'sim std':>9}"
    )
    for object_type, row in sorted(entry["flattened"].items()):
        print(
            f"{object_type:<12}{row['emd']:>10.4f}"
            f"{row['input_mean']:>12.3f}{row['sim_mean']:>10.3f}"
            f"{row['input_std']:>11.3f}{row['sim_std']:>9.3f}"
        )


def _print_relationships(entry: dict[str, object]) -> None:
    print("\nrelationship EMD by typed walk depth")
    print(
        f"{'depth':<7}{'object type':<12}{'EMD':>10}"
        f"{'input walks':>13}{'sim walks':>11}{'sequences':>10}"
    )
    for depth, per_type in sorted(entry["relationships"].items()):
        for object_type, row in sorted(per_type.items()):
            print(
                f"{depth:<7}{object_type:<12}{row['emd']:>10.4f}"
                f"{row['input_walks']:>13}{row['sim_walks']:>11}"
                f"{row['sequences']:>10}"
            )


def _print_multiplicity(entry: dict[str, object]) -> None:
    multiplicity = entry["multiplicity"]
    print("\nmultiplicity (schema) distribution drift")
    print(
        f"{'object type':<12}{'mean TVD':>10}{'mean EMD':>10}"
        f"{'rel EMD':>9}{'paths':>7}"
    )
    for object_type, row in sorted(multiplicity["per_object_type"].items()):
        print(
            f"{object_type:<12}{row['mean_tvd']:>10.4f}"
            f"{row['mean_emd']:>10.4f}{row['mean_relative_emd']:>9.4f}"
            f"{row['paths']:>7}"
        )
        for path, values in sorted(row["per_path"].items()):
            if values["tvd"] > 1e-9 or values["emd"] > 1e-9:
                print(
                    f"    {path}: TVD {values['tvd']:.4f},"
                    f" EMD {values['emd']:.4f}"
                    f" (rel. {values['relative']:.4f})"
                )


def _print_report(entry: dict[str, object]) -> None:
    print(f"\n=== {entry['label']} ===")
    _print_counts(entry)
    _print_flattened(entry)
    _print_relationships(entry)
    _print_multiplicity(entry)


def _aggregate(results: list[dict[str, object]]) -> dict[str, object]:
    def mean_flattened(key: str) -> float:
        values = [
            r["flattened"][object_type][key]
            for r in results
            for object_type in r["flattened"]
        ]
        return float(np.mean(values)) if values else float("nan")

    def mean_relationship() -> float:
        values = [
            row["emd"]
            for r in results
            for per_type in r["relationships"].values()
            for row in per_type.values()
        ]
        return float(np.mean(values)) if values else float("nan")

    def mean_multiplicity() -> float:
        values = [
            row["mean_tvd"]
            for r in results
            for row in r["multiplicity"]["per_object_type"].values()
        ]
        return float(np.mean(values)) if values else float("nan")

    def mean_multiplicity_emd() -> float:
        values = [
            row["mean_emd"]
            for r in results
            for row in r["multiplicity"]["per_object_type"].values()
        ]
        return float(np.mean(values)) if values else float("nan")

    return {
        "flattened_emd": mean_flattened("emd"),
        "input_cycle_mean": mean_flattened("input_mean"),
        "sim_cycle_mean": mean_flattened("sim_mean"),
        "relationship_emd": mean_relationship(),
        "multiplicity_tvd": mean_multiplicity(),
        "multiplicity_emd": mean_multiplicity_emd(),
    }


def _print_aggregate(label: str, results: list[dict[str, object]]) -> None:
    summary = _aggregate(results)
    print(
        f"\n{label}: flattened EMD {summary['flattened_emd']:.4f}"
        f" | cycle means {summary['input_cycle_mean']:.3f} ->"
        f" {summary['sim_cycle_mean']:.3f} days"
        f" | relationship EMD {summary['relationship_emd']:.4f}"
        f" | multiplicity TVD {summary['multiplicity_tvd']:.4f}"
        f" / EMD {summary['multiplicity_emd']:.4f}"
    )


if __name__ == "__main__":
    input_ocel = read_ocel(GROUND_TRUTH)
    payload: dict[str, object] = {"ground_truth": str(GROUND_TRUTH)}
    seeds_results: list[dict[str, object]] = []
    ocsp_results: list[dict[str, object]] = []
    for path in _seed_paths():
        entry = _analyze_log(input_ocel, read_ocel(path), path.stem)
        seeds_results.append(entry)
        payload[path.stem] = entry
        _print_report(entry)
    for label, path in _ocsp_paths():
        entry = _analyze_log(input_ocel, read_ocel(path), label)
        ocsp_results.append(entry)
        payload[label] = entry
        _print_report(entry)

    _print_aggregate("five-seeds", seeds_results)
    _print_aggregate("ocsp", ocsp_results)
    payload["summary"] = {
        "five-seeds": _aggregate(seeds_results),
        "ocsp": _aggregate(ocsp_results),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nwrote {OUTPUT}")
