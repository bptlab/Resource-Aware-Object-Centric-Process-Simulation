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
import raocps
from raocps.core import artifacts

# ruff: noqa: T201 -- the report is deliberately printed to the console.
logging.config.dictConfig(log_config.log_config())

GRANULARITIES = (
    raocps.CalendarGranularity.QUARTER_HOUR,
    raocps.CalendarGranularity.HALF_HOUR,
    raocps.CalendarGranularity.HOUR,
)
PASSES = 5

EXPERIMENTS = [
    {
        "name": "order-management",
        "base_dir": "calendar-granularities",
        "source_ocel": "data/order-management.sqlite",
        "resource_object_types": ["employees"],
        "objects_to_delete": ["products", "customers"],
        "stem": "order-management",
        "granularity_dir_prefix": "order-management",
        "output_name": "order-management-analysis.json",
    },
    {
        "name": "container-logistics",
        "base_dir": "calendar-granularities",
        "source_ocel": "data/container_logistics-denoised.sqlite",
        "resource_object_types": ["Forklift", "Truck", "Vehicle"],
        "objects_to_delete": [],
        "stem": "container_logistics-denoised",
        "granularity_dir_prefix": "container-logistics",
        "output_name": "container-logistics-analysis.json",
    },
]


def _preprocessed_input_ocel(
    settings: dict, ocel_path: pathlib.Path
) -> pm4py.OCEL:
    ocel = artifacts.read_source_ocel(ocel_path)
    if settings["objects_to_delete"]:
        ocel = pm4py.filter_ocel_object_types(
            ocel, settings["objects_to_delete"], positive=False
        )
    if settings["resource_object_types"]:
        ocel = pm4py.filter_ocel_object_types(
            ocel, settings["resource_object_types"], positive=False
        )
    return ocel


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


def _granularity_dir(
    settings: dict, granularity: raocps.CalendarGranularity
) -> pathlib.Path:
    return pathlib.Path(settings["base_dir"]) / (
        f"{settings['granularity_dir_prefix']}-{granularity.value}min"
    )


def _model_dir(
    settings: dict, granularity_dir: pathlib.Path, stage: int
) -> pathlib.Path:
    if stage == 1:
        return granularity_dir / f"{settings['stem']}-simulation-0"
    return granularity_dir / f"{settings['stem']}-pass{stage - 1}-simulation-0"


def _jaccard_distance(left: set, right: set) -> float:
    if not left and not right:
        return 0.0
    return 1.0 - len(left & right) / len(left | right)


def _net_signatures(ocpn: dict) -> dict[str, tuple[set, set]]:
    signatures: dict[str, tuple[set, set]] = {}
    for object_type, net in ocpn["petri_nets"].items():
        transitions: set = set()
        arcs: set = set()
        for transition in net["transitions"]:
            key = (
                transition["activity"]
                if transition["activity"]
                else (
                    tuple(transition["inputs"]),
                    tuple(transition["outputs"]),
                )
            )
            transitions.add(key)
            for place in transition["inputs"]:
                arcs.add((key, place, "in"))
            for place in transition["outputs"]:
                arcs.add((key, place, "out"))
        signatures[object_type] = (transitions, arcs)
    return signatures


def _structure_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_signatures = _net_signatures(left.load(artifacts.DataFile.OCPN))
    right_signatures = _net_signatures(right.load(artifacts.DataFile.OCPN))
    object_types = sorted(set(left_signatures) | set(right_signatures))
    per_type = {}
    for object_type in object_types:
        left_net = left_signatures.get(object_type)
        right_net = right_signatures.get(object_type)
        if left_net is None or right_net is None:
            per_type[object_type] = {
                "jaccard": 1.0,
                "added": left_net is None,
                "removed": right_net is None,
            }
            continue
        left_transitions, left_arcs = left_net
        right_transitions, right_arcs = right_net
        entry = {
            "jaccard": _jaccard_distance(left_transitions, right_transitions),
            "arcs_jaccard": _jaccard_distance(left_arcs, right_arcs),
            "added": [],
            "removed": [],
        }
        if entry["jaccard"] > 0.0:
            left_labels = {
                key for key in left_transitions if isinstance(key, str)
            }
            right_labels = {
                key for key in right_transitions if isinstance(key, str)
            }
            entry["added"] = sorted(right_labels - left_labels)
            entry["removed"] = sorted(left_labels - right_labels)
        per_type[object_type] = entry
    values = [entry["jaccard"] for entry in per_type.values()]
    arcs_values = [
        entry["arcs_jaccard"]
        for entry in per_type.values()
        if "arcs_jaccard" in entry
    ]
    return {
        "transitions_jaccard": float(np.mean(values)) if values else 0.0,
        "arcs_jaccard": float(np.mean(arcs_values)) if arcs_values else 0.0,
        "per_object_type": per_type,
    }


def _gate_distribution(place_entry: dict) -> dict[str, float]:
    gates = {gate: entry["percentage"] for gate, entry in place_entry.items()}
    total = sum(gates.values())
    if total == 0.0:
        return gates
    return {gate: value / total for gate, value in gates.items()}


def _total_variation(left: dict, right: dict) -> float:
    keys = set(left) | set(right)
    return 0.5 * sum(
        abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys
    )


def _routing_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_routing = left.load(artifacts.DataFile.BRANCHING_PROBABILITIES)
    right_routing = right.load(artifacts.DataFile.BRANCHING_PROBABILITIES)
    object_types = sorted(set(left_routing) | set(right_routing))
    per_type = {}
    for object_type in object_types:
        left_places = {
            place: _gate_distribution(entry)
            for place, entry in left_routing.get(object_type, {}).items()
        }
        right_places = {
            place: _gate_distribution(entry)
            for place, entry in right_routing.get(object_type, {}).items()
        }
        places = sorted(set(left_places) | set(right_places))
        per_type[object_type] = {
            "tvd": (
                float(
                    np.mean(
                        [
                            _total_variation(
                                left_places.get(place, {}),
                                right_places.get(place, {}),
                            )
                            for place in places
                        ]
                    )
                )
                if places
                else 0.0
            ),
            "places": len(places),
            "changed": sum(
                1
                for place in places
                if _total_variation(
                    left_places.get(place, {}), right_places.get(place, {})
                )
                > 1e-9
            ),
        }
    values = [entry["tvd"] for entry in per_type.values()]
    return {
        "mean_tvd": float(np.mean(values)) if values else 0.0,
        "per_object_type": per_type,
    }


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


def _timing_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_timing = left.load(artifacts.DataFile.TIMING_DISTRIBUTIONS)
    right_timing = right.load(artifacts.DataFile.TIMING_DISTRIBUTIONS)
    object_types = sorted(
        key
        for key in set(left_timing) | set(right_timing)
        if key not in {"connected_components", "independent_arrival_rates"}
    )
    per_type = {}
    for object_type in object_types:
        left_entries = left_timing.get(object_type, {})
        right_entries = right_timing.get(object_type, {})
        if not isinstance(left_entries, dict) or not isinstance(
            right_entries, dict
        ):
            continue
        sub_keys = sorted(set(left_entries) | set(right_entries))
        values = []
        matched = 0
        for sub_key in sub_keys:
            left_samples = left_entries.get(sub_key)
            right_samples = right_entries.get(sub_key)
            if left_samples is None or right_samples is None:
                continue
            matched += 1
            values.append(
                _relative_wasserstein(
                    np.asarray(left_samples), np.asarray(right_samples)
                )
            )
        per_type[object_type] = {
            "mean_relative_w1": (
                float(np.mean(values)) if values else float("nan")
            ),
            "matched": matched,
            "total": len(sub_keys),
        }
    values = [
        entry["mean_relative_w1"]
        for entry in per_type.values()
        if not np.isnan(entry["mean_relative_w1"])
    ]
    return {
        "mean_relative_w1": float(np.mean(values)) if values else float("nan"),
        "per_object_type": per_type,
    }


def _pooled_resource_samples(resource_profiles: dict) -> dict[str, np.ndarray]:
    pooled: dict[str, list] = {}
    for entries in resource_profiles.values():
        if not isinstance(entries, dict):
            continue
        for profile in entries.values():
            for activity, samples in profile.get("capabilities", {}).items():
                pooled.setdefault(activity, []).extend(samples)
    return {
        activity: np.asarray(samples) for activity, samples in pooled.items()
    }


def _resource_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_samples = _pooled_resource_samples(
        left.load(artifacts.DataFile.RESOURCE_PROFILES)
    )
    right_samples = _pooled_resource_samples(
        right.load(artifacts.DataFile.RESOURCE_PROFILES)
    )
    activities = sorted(set(left_samples) | set(right_samples))
    per_activity = {}
    for activity in activities:
        left_values = left_samples.get(activity)
        right_values = right_samples.get(activity)
        if left_values is None or right_values is None:
            continue
        per_activity[activity] = _relative_wasserstein(
            left_values, right_values
        )
    values = list(per_activity.values())
    return {
        "mean_relative_w1": float(np.mean(values)) if values else float("nan"),
        "per_activity": per_activity,
        "changed": sum(1 for value in values if value > 1e-9),
    }


def _schema_paths(schema: dict) -> dict[str, dict[tuple, list[int]]]:
    return {
        object_type: {
            tuple(entry["path"]): entry["cardinalities"] for entry in entries
        }
        for object_type, entries in schema.items()
    }


def _path_emd(
    left_samples: list[int], right_samples: list[int]
) -> tuple[float, float, float]:
    distance = _wasserstein_1(
        np.asarray(left_samples), np.asarray(right_samples)
    )
    scale = max(np.std(left_samples), np.std(right_samples), 1e-9)
    return distance, distance / scale, scale


def _schema_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_paths = _schema_paths(
        left.load(artifacts.DataFile.SCHEMA_DISTRIBUTIONS)
    )
    right_paths = _schema_paths(
        right.load(artifacts.DataFile.SCHEMA_DISTRIBUTIONS)
    )
    object_types = sorted(set(left_paths) | set(right_paths))
    per_type = {}
    for object_type in object_types:
        per_path = {}
        for path in sorted(
            set(left_paths.get(object_type, {}))
            | set(right_paths.get(object_type, {}))
        ):
            left_samples = left_paths.get(object_type, {}).get(path)
            right_samples = right_paths.get(object_type, {}).get(path)
            if left_samples is None or right_samples is None:
                continue
            emd, relative, _scale = _path_emd(left_samples, right_samples)
            per_path[str(list(path))] = {
                "emd": emd,
                "relative": relative,
            }
        per_type[object_type] = {
            "mean_emd": (
                float(np.mean([entry["emd"] for entry in per_path.values()]))
                if per_path
                else float("nan")
            ),
            "mean_relative_emd": (
                float(
                    np.mean([entry["relative"] for entry in per_path.values()])
                )
                if per_path
                else float("nan")
            ),
            "paths": len(per_path),
            "per_path": per_path,
        }
    values = [
        entry["mean_emd"]
        for entry in per_type.values()
        if not np.isnan(entry["mean_emd"])
    ]
    relative_values = [
        entry["mean_relative_emd"]
        for entry in per_type.values()
        if not np.isnan(entry["mean_relative_emd"])
    ]
    return {
        "mean_emd": float(np.mean(values)) if values else float("nan"),
        "mean_relative_emd": (
            float(np.mean(relative_values)) if relative_values else float("nan")
        ),
        "per_object_type": per_type,
    }


def _calendar_slot_minutes(calendar: dict[str, bool]) -> int:
    per_day: dict[str, int] = {}
    for key in calendar:
        day = key.split()[0]
        per_day[day] = per_day.get(day, 0) + 1
    return 1440 // max(per_day.values())


def _activity_durations(project: artifacts.Project) -> dict[str, dict]:
    pooled = _pooled_resource_samples(
        project.load(artifacts.DataFile.RESOURCE_PROFILES)
    )
    return {
        activity: {
            "n": int(samples.size),
            "mean": float(np.mean(samples)),
            "median": float(np.median(samples)),
            "std": float(np.std(samples)),
        }
        for activity, samples in pooled.items()
    }


def _calendar_vectors(project: artifacts.Project) -> dict[str, dict[str, bool]]:
    profiles = project.load(artifacts.DataFile.RESOURCE_PROFILES)
    vectors: dict[str, dict[str, bool]] = {}
    for entries in profiles.values():
        if not isinstance(entries, dict):
            continue
        for name, entry in entries.items():
            if isinstance(entry, dict) and entry.get("calendar"):
                vectors[name] = entry["calendar"]
    return vectors


def _calendar_stats(project: artifacts.Project) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for name, calendar in _calendar_vectors(project).items():
        minutes = _calendar_slot_minutes(calendar)
        slots = sum(1 for value in calendar.values() if value)
        stats[name] = {"slots": slots, "hours": slots * minutes / 60}
    return stats


def _calendar_drift(left: artifacts.Project, right: artifacts.Project) -> dict:
    left_vectors = _calendar_vectors(left)
    right_vectors = _calendar_vectors(right)
    per_resource: dict[str, dict] = {}
    for name in sorted(set(left_vectors) | set(right_vectors)):
        left_vec = left_vectors.get(name)
        right_vec = right_vectors.get(name)
        if left_vec is None or right_vec is None:
            continue
        keys = sorted(set(left_vec) | set(right_vec))
        tvds = [
            abs(
                float(left_vec.get(key, False))
                - float(right_vec.get(key, False))
            )
            for key in keys
        ]
        minutes = _calendar_slot_minutes(left_vec)
        hours_left = (
            sum(1 for value in left_vec.values() if value) * minutes / 60
        )
        hours_right = (
            sum(1 for value in right_vec.values() if value) * minutes / 60
        )
        per_resource[name] = {
            "tvd": float(0.5 * sum(tvds)),
            "hours_left": float(hours_left),
            "hours_right": float(hours_right),
        }
    values = [entry["tvd"] for entry in per_resource.values()]
    return {
        "mean_tvd": float(np.mean(values)) if values else 0.0,
        "per_resource": per_resource,
    }


def _finer_stage_analysis(
    settings: dict, granularity_dir: pathlib.Path
) -> dict:
    durations: dict[str, object] = {}
    calendars: dict[str, object] = {}
    for stage in range(1, PASSES + 1):
        project = artifacts.Project(
            _model_dir(settings, granularity_dir, stage)
        )
        durations[f"stage{stage}"] = _activity_durations(project)
        calendars[f"stage{stage}"] = _calendar_stats(project)
    drift_entries: dict[str, object] = {}
    for label, left_stage, right_stages in (
        ("stepwise", range(1, PASSES), None),
        ("cumulative", None, range(2, PASSES + 1)),
    ):
        entries = []
        if label == "stepwise":
            for stage in left_stage:
                left = artifacts.Project(
                    _model_dir(settings, granularity_dir, stage)
                )
                right = artifacts.Project(
                    _model_dir(settings, granularity_dir, stage + 1)
                )
                entries.append(
                    {"from": stage, "to": stage + 1}
                    | _calendar_drift(left, right)
                )
        else:
            for stage in right_stages:
                left = artifacts.Project(
                    _model_dir(settings, granularity_dir, 1)
                )
                right = artifacts.Project(
                    _model_dir(settings, granularity_dir, stage)
                )
                entries.append(
                    {"from": 1, "to": stage} | _calendar_drift(left, right)
                )
        drift_entries[label] = entries
    return {
        "durations": durations,
        "calendars": {"stages": calendars, **drift_entries},
    }


def _print_finer_report(
    granularity: raocps.CalendarGranularity, finer: dict
) -> None:
    print(f"\n=== {granularity.name} durations (seconds) ===")
    print(f"{'activity':<20}{'stage1 mean':>12}{'stage5 mean':>12}")
    for activity, _entry in sorted(finer["durations"]["stage1"].items()):
        first = finer["durations"]["stage1"][activity]["mean"]
        last = finer["durations"]["stage5"][activity]["mean"]
        print(f"{activity:<20}{first:>12.1f}{last:>12.1f}")
    total_stages = {
        stage: sum(
            entry["hours"]
            for entry in finer["calendars"]["stages"][stage].values()
        )
        for stage in finer["calendars"]["stages"]
    }
    print("\ncalendar slot hours per week, summed over the resources")
    for stage, total in total_stages.items():
        print(f"  {stage}: {total:.1f} hours")
    for entry in finer["calendars"]["cumulative"]:
        print(
            f"  cumulative {entry['from']}->{entry['to']}:"
            f" mean per-resource TVD {entry['mean_tvd']:.4f}"
        )


def _leading_types(project: artifacts.Project) -> dict[str, str]:
    scopes = project.load(artifacts.DataFile.ACTIVITY_SCOPES)
    return {
        activity: scope["leading_type"] for activity, scope in scopes.items()
    }


def _build_object_model(
    extended_table: pd.DataFrame,
    leading_types: dict[str, str],
    object_types: list[str],
) -> dict[str, dict[str, dict[str, set]]]:
    object_model: dict[str, dict[str, dict[str, set]]] = {
        object_type: {} for object_type in object_types
    }

    def relations_of(object_type: str, object_id: str) -> dict[str, set]:
        entry = object_model[object_type].get(object_id)
        if entry is None:
            entry = {related_type: set() for related_type in object_types}
            object_model[object_type][object_id] = entry
        return entry

    for activity, *row_objects in zip(
        extended_table["ocel:activity"],
        *(
            extended_table[artifacts.object_type_column(object_type)]
            for object_type in object_types
        ),
        strict=True,
    ):
        if activity not in leading_types:
            continue
        objects_by_type = dict(zip(object_types, row_objects, strict=True))
        leading_type = leading_types[activity]
        leading_objects = objects_by_type.get(leading_type)
        if not isinstance(leading_objects, list) or not leading_objects:
            continue
        leading_relations = relations_of(leading_type, leading_objects[0])
        for object_type in object_types:
            if object_type == leading_type:
                continue
            object_type_objects = objects_by_type.get(object_type)
            if not isinstance(object_type_objects, list):
                continue
            for object_id in object_type_objects:
                leading_relations[object_type].add(object_id)
                relations_of(object_type, object_id)[leading_type].add(
                    leading_objects[0]
                )
    return object_model


def _path_cardinality(
    object_id: str,
    path: tuple,
    object_model: dict,
) -> int | None:
    current_type = path[0]
    if (
        current_type not in object_model
        or object_id not in object_model[current_type]
    ):
        return None
    current_objects = {object_id}
    for step in range(1, len(path)):
        next_type = path[step]
        next_objects: set = set()
        for current_object in current_objects:
            if current_object in object_model.get(current_type, {}):
                next_objects.update(
                    object_model[current_type][current_object].get(
                        next_type, set()
                    )
                )
        if not next_objects:
            return 0
        current_objects = next_objects
        current_type = next_type
    return len(current_objects)


def _ocel_multiplicities(
    ocel: pm4py.OCEL,
    leading_types: dict[str, str],
    paths_by_type: dict[str, dict[tuple, list[int]]],
) -> dict[str, dict[tuple, list[int]]]:
    # Silent object types appear in the extracted schema but never in the
    # simulated OCELs, whose extended tables lack their columns.
    extended_columns = ocel.get_extended_table().columns
    available_types = {
        column[len(artifacts.OBJECT_TYPE_PREFIX) :]
        for column in extended_columns
        if column.startswith(artifacts.OBJECT_TYPE_PREFIX)
    }
    object_types = sorted(set(paths_by_type) & available_types)
    object_model = _build_object_model(
        ocel.get_extended_table(), leading_types, object_types
    )
    per_type: dict[str, dict[tuple, list[int]]] = {}
    for object_type in object_types:
        by_path: dict[tuple, list[int]] = {}
        for path in paths_by_type.get(object_type, {}):
            cardinalities = []
            for object_id in object_model.get(object_type, {}):
                cardinality = _path_cardinality(object_id, path, object_model)
                if cardinality is not None:
                    cardinalities.append(cardinality)
            by_path[path] = cardinalities
        per_type[object_type] = by_path
    return per_type


def _multiplicity_emd_vs_extraction(
    reference: artifacts.Project,
    sim_ocel: pm4py.OCEL,
) -> dict:
    reference_paths = _schema_paths(
        reference.load(artifacts.DataFile.SCHEMA_DISTRIBUTIONS)
    )
    sim_paths = _ocel_multiplicities(
        sim_ocel, _leading_types(reference), reference_paths
    )
    per_type = {}
    all_emds = []
    for object_type in sorted(reference_paths):
        per_path = {}
        for path in sorted(reference_paths[object_type]):
            left_samples = reference_paths[object_type][path]
            right_samples = sim_paths.get(object_type, {}).get(path, [])
            if not right_samples:
                continue
            emd = _wasserstein_1(
                np.asarray(left_samples), np.asarray(right_samples)
            )
            per_path[str(list(path))] = emd
            all_emds.append(emd)
        per_type[object_type] = {
            "mean_emd": (
                float(np.mean(list(per_path.values())))
                if per_path
                else float("nan")
            ),
            "paths": len(per_path),
            "per_path": per_path,
        }
    values = [
        entry["mean_emd"]
        for entry in per_type.values()
        if not np.isnan(entry["mean_emd"])
    ]
    return {
        "mean_emd": float(np.mean(values)) if values else float("nan"),
        "per_object_type": per_type,
    }


def _model_drift(left_dir: pathlib.Path, right_dir: pathlib.Path) -> dict:
    left = artifacts.Project(left_dir)
    right = artifacts.Project(right_dir)
    structure = _structure_drift(left, right)
    routing = _routing_drift(left, right)
    timing = _timing_drift(left, right)
    resources = _resource_drift(left, right)
    schema = _schema_drift(left, right)
    components = [
        structure["transitions_jaccard"],
        routing["mean_tvd"],
        timing["mean_relative_w1"],
        resources["mean_relative_w1"],
        schema["mean_relative_emd"],
    ]
    valid = [value for value in components if not np.isnan(value)]
    return {
        "structure": structure,
        "routing": routing,
        "timing": timing,
        "resources": resources,
        "schema": schema,
        "combined": float(np.mean(valid)) if valid else float("nan"),
    }


def _analyze_passes(
    settings: dict,
    granularity_dir: pathlib.Path,
    input_ocel: pm4py.OCEL,
    reference: artifacts.Project,
) -> tuple[list[dict], dict, dict, dict]:
    passes: list[dict] = []
    multiplicities: dict[str, dict] = {}
    for index in range(1, PASSES + 1):
        log_file = granularity_dir / f"{settings['stem']}-pass{index}.sqlite"
        if not log_file.exists():
            continue
        sim_ocel = artifacts.read_source_ocel(log_file)
        multiplicity = _multiplicity_emd_vs_extraction(reference, sim_ocel)
        multiplicities[f"pass{index}"] = multiplicity
        object_types = sorted(
            set(input_ocel.objects["ocel:type"])
            & set(sim_ocel.objects["ocel:type"])
        )
        for object_type in object_types:
            distance, input_mean, sim_mean, input_std, sim_std = (
                _compare_flat_logs(
                    _flat_log(input_ocel, object_type),
                    _flat_log(sim_ocel, object_type),
                )
            )
            type_entry = multiplicity["per_object_type"].get(object_type)
            passes.append(
                {
                    "pass": index,
                    "object_type": object_type,
                    "emd": distance,
                    "input_mean": input_mean,
                    "sim_mean": sim_mean,
                    "input_std": input_std,
                    "sim_std": sim_std,
                    "mult_emd": (
                        type_entry["mean_emd"] if type_entry else float("nan")
                    ),
                    "all_paths_emd": multiplicity["mean_emd"],
                }
            )
    stepwise = [
        {"from": stage, "to": stage + 1}
        | _model_drift(
            _model_dir(settings, granularity_dir, stage),
            _model_dir(settings, granularity_dir, stage + 1),
        )
        for stage in range(1, PASSES)
    ]
    cumulative = [
        {"from": 1, "to": stage}
        | _model_drift(
            _model_dir(settings, granularity_dir, 1),
            _model_dir(settings, granularity_dir, stage),
        )
        for stage in range(2, PASSES + 1)
    ]
    return (
        passes,
        {"stepwise": stepwise, "cumulative": cumulative},
        _finer_stage_analysis(settings, granularity_dir),
        multiplicities,
    )


def _print_pass_report(
    granularity: raocps.CalendarGranularity, passes: list[dict]
) -> None:
    print(f"\n=== {granularity.name} ===")
    header = (
        f"{'pass':<5}{'object type':<12}{'EMD':>10}{'input mean':>12}"
        f"{'sim mean':>10}{'input std':>11}{'sim std':>9}"
        f"{'mult EMD':>9}   days"
    )
    print(header)
    by_pass: dict[int, list[dict]] = {}
    for row in passes:
        by_pass.setdefault(row["pass"], []).append(row)
    for pass_index in sorted(by_pass):
        for row in by_pass[pass_index]:
            print(
                f"{row['pass']:<5}{row['object_type']:<12}{row['emd']:>10.4f}"
                f"{row['input_mean']:>12.3f}{row['sim_mean']:>10.3f}"
                f"{row['input_std']:>11.3f}{row['sim_std']:>9.3f}"
                f"{row['mult_emd']:>9.4f}"
            )
        first = by_pass[pass_index][0]
        print(
            f"  multiplicity EMD over all paths: {first['all_paths_emd']:.4f}"
        )


def _print_drift_report(label: str, drift: list[dict]) -> None:
    print(f"\n{label}")
    print(
        f"{'pair':<9}{'trans':>8}{'arcs':>8}{'routing':>9}{'timing':>8}"
        f"{'resour.':>8}{'schema':>8}{'combo':>8}"
    )
    for entry in drift:
        print(
            f"{f'{entry["from"]}->{entry["to"]}':<9}"
            f"{entry['structure']['transitions_jaccard']:>8.3f}"
            f"{entry['structure']['arcs_jaccard']:>8.3f}"
            f"{entry['routing']['mean_tvd']:>9.3f}"
            f"{entry['timing']['mean_relative_w1']:>8.3f}"
            f"{entry['resources']['mean_relative_w1']:>8.3f}"
            f"{entry['schema']['mean_emd']:>8.3f}"
            f"{entry['combined']:>8.3f}"
        )


def _save_json(payload: dict, output: pathlib.Path) -> None:
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _run_experiment(settings: dict) -> None:
    input_ocel = _preprocessed_input_ocel(
        settings, pathlib.Path(settings["source_ocel"])
    )
    payload: dict[str, object] = {}
    for granularity in GRANULARITIES:
        granularity_dir = _granularity_dir(settings, granularity)
        if not granularity_dir.exists():
            print(f"skipping {granularity.name}: {granularity_dir} missing")
            continue
        passes, drift, finer, multiplicities = _analyze_passes(
            settings,
            granularity_dir,
            input_ocel,
            artifacts.Project(_model_dir(settings, granularity_dir, 1)),
        )
        payload[granularity.name] = {
            "passes": passes,
            "drift": drift,
            "durations": finer["durations"],
            "calendars": finer["calendars"],
            "multiplicity": multiplicities,
        }
        _print_pass_report(granularity, passes)
        _print_drift_report("stepwise model drift", drift["stepwise"])
        _print_drift_report(
            "cumulative model drift vs stage 1", drift["cumulative"]
        )
        _print_finer_report(granularity, finer)
    output = pathlib.Path(settings["base_dir"]) / settings["output_name"]
    _save_json(payload, output)
    print(f"\nwrote {output}")


if __name__ == "__main__":
    for settings in EXPERIMENTS:
        print(f"\n######## {settings['name']} ########")
        _run_experiment(settings)
