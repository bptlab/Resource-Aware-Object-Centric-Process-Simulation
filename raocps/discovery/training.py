import logging
import typing as t

import pandas as pd
import pm4py

from raocps.core import artifacts
from raocps.model import (
    activity_scope,
    distributions,
    generation_parameters,
    object_type_graph,
)

logger = logging.getLogger(__name__)


def _relations_of(
    object_model: distributions.ObjectModel,
    object_types: list[str],
    object_type: str,
    object_id: str,
) -> distributions.RelatedObjects:
    entry = object_model[object_type].get(object_id)
    if entry is None:
        entry = {related_type: set() for related_type in object_types}
        object_model[object_type][object_id] = entry
    return entry


def build_object_model(
    extended_table: pd.DataFrame,
    leading_types: dict[str, str],
    object_types: list[str],
) -> distributions.ObjectModel:
    object_model: distributions.ObjectModel = {
        object_type: {} for object_type in object_types
    }

    present_types = [
        object_type
        for object_type in object_types
        if artifacts.object_type_column(object_type) in extended_table.columns
    ]

    for activity, *row_objects in zip(
        extended_table["ocel:activity"],
        *(
            extended_table[artifacts.object_type_column(object_type)]
            for object_type in present_types
        ),
        strict=True,
    ):
        if activity not in leading_types:
            continue

        objects_by_type = dict(zip(present_types, row_objects, strict=True))
        leading_type = leading_types[activity]
        leading_objects = objects_by_type.get(leading_type)

        if not isinstance(leading_objects, list) or not leading_objects:
            continue

        leading_object = leading_objects[0]

        leading_relations = _relations_of(
            object_model, object_types, leading_type, leading_object
        )

        for object_type in object_types:
            if object_type == leading_type:
                continue
            object_type_objects = objects_by_type.get(object_type)
            if not isinstance(object_type_objects, list):
                continue
            for object_id in object_type_objects:
                leading_relations[object_type].add(object_id)
                _relations_of(
                    object_model, object_types, object_type, object_id
                )[leading_type].add(leading_object)

    return object_model


def compute_schema_distributions(
    object_model: distributions.ObjectModel,
    object_types: list[str],
    evaluation_depth: int,
    graph: object_type_graph.ObjectTypeGraph,
) -> distributions.SchemaDistributions:
    by_object_type: dict[str, dict[object_type_graph.TypePath, list[int]]] = {
        object_type: {} for object_type in object_types
    }

    execution_model_paths = object_type_graph.compute_execution_paths(
        object_types, graph, evaluation_depth
    )

    for object_type in object_types:
        for depth, paths in execution_model_paths.get(object_type, {}).items():
            if depth < 1:
                continue
            for path in paths:
                cardinalities = []
                for object_id, _object_relations in object_model.get(
                    object_type, {}
                ).items():
                    cardinality = _get_path_cardinality(
                        object_id, path, object_model
                    )
                    if cardinality is not None:
                        cardinalities.append(cardinality)
                if cardinalities:
                    by_object_type[object_type][path] = cardinalities

    return distributions.SchemaDistributions.from_paths(by_object_type)


def _get_path_cardinality(
    object_id: str,
    path: tuple[str, ...],
    object_model: distributions.ObjectModel,
) -> int | None:
    if len(path) < 2:
        return None

    current_object_type = path[0]
    if current_object_type not in object_model:
        return None
    if object_id not in object_model[current_object_type]:
        return None

    current_objects = {object_id}
    for step in range(1, len(path)):
        next_object_type = path[step]
        next_objects = set()
        for current_object in current_objects:
            if current_object in object_model.get(current_object_type, {}):
                neighbors = object_model[current_object_type][
                    current_object
                ].get(next_object_type, set())
                next_objects.update(neighbors)
        if not next_objects:
            return 0
        current_objects = next_objects
        current_object_type = next_object_type

    return len(current_objects)


def _build_object_graph(
    object_model: distributions.ObjectModel,
    object_types: list[str],
) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {}
    for object_type in object_types:
        for object_id, relations in object_model.get(object_type, {}).items():
            if object_id not in adjacency:
                adjacency[object_id] = set()
            for _other_object_type, other_ids in relations.items():
                for other_id in other_ids:
                    adjacency[object_id].add(other_id)
                    if other_id not in adjacency:
                        adjacency[other_id] = set()
                    adjacency[other_id].add(object_id)
    return adjacency


def _find_connected_components(
    adjacency: dict[str, set[str]],
) -> list[set[str]]:
    visited: set[str] = set()
    components: list[set[str]] = []
    for node in adjacency:
        if node in visited:
            continue
        component: set[str] = set()
        stack = [node]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.add(current)
            for neighbor in adjacency.get(current, set()):
                if neighbor not in visited:
                    stack.append(neighbor)
        components.append(component)
    return components


def _component_first_timestamps(
    components: list[set[str]],
    ocel: pm4py.OCEL,
) -> list[float]:
    relations = ocel.relations[["ocel:oid", "ocel:eid"]]
    events = ocel.events[["ocel:eid", "ocel:timestamp"]]
    event_timestamp = dict(
        zip(events["ocel:eid"], events["ocel:timestamp"], strict=True)
    )

    object_events: dict[str, set[str]] = {}
    for object_id, event_id in zip(
        relations["ocel:oid"], relations["ocel:eid"], strict=True
    ):
        object_events.setdefault(object_id, set()).add(event_id)

    first_timestamps = []
    for component in components:
        event_ids = set()
        for object_id in component:
            event_ids.update(object_events.get(object_id, set()))
        if not event_ids:
            first_timestamps.append(0.0)
            continue
        min_timestamp = min(
            event_timestamp[event_id]
            for event_id in event_ids
            if event_id in event_timestamp
        )
        first_timestamps.append(min_timestamp.timestamp())
    return first_timestamps


def connected_components_arrival_distribution(
    object_model: distributions.ObjectModel,
    ocel: pm4py.OCEL,
    object_types: list[str],
) -> float:
    adjacency = _build_object_graph(object_model, object_types)
    components = _find_connected_components(adjacency)
    first_timestamps = _component_first_timestamps(components, ocel)
    sorted_timestamps = sorted(first_timestamps)
    inter_arrivals = [
        sorted_timestamps[index + 1] - sorted_timestamps[index]
        for index in range(len(sorted_timestamps) - 1)
    ]
    if not inter_arrivals:
        return 1.0
    mean_inter = sum(inter_arrivals) / len(inter_arrivals)
    return 1.0 / mean_inter if mean_inter > 0 else 1.0


def connected_component_sizes(
    object_model: distributions.ObjectModel,
    object_types: list[str],
) -> list[int]:
    """How many objects, of any type, every connected component held.

    Generation needs this alongside the arrival rate: the rate says how often
    a component starts, the sizes say how large they grow. Kept as a plain
    list of sizes rather than each component's type breakdown, so that the
    range it implies -- see
    :attr:`~raocps.model.distributions.ConnectedComponentsStats.component_size_min_pct`
    -- bounds how large a generated component may be without pinning its
    composition to a shape the log happened to contain.
    """
    adjacency = _build_object_graph(object_model, object_types)
    return [
        len(component) for component in _find_connected_components(adjacency)
    ]


def compute_timing_distributions(
    object_model: distributions.ObjectModel,
    ocel: pm4py.OCEL,
    object_types: list[str],
) -> distributions.TimingDistributions:
    return distributions.TimingDistributions(
        by_object_type=relative_arrival_times_distributions(
            ocel, object_types, object_model
        ),
        component_arrival_rate=connected_components_arrival_distribution(
            object_model, ocel, object_types
        ),
        independent_arrival_rates=compute_independent_arrival_rates(
            ocel, object_types
        ),
    )


def compute_independent_arrival_rates(
    ocel: pm4py.OCEL,
    object_types: list[str],
) -> dict[str, list[float]]:
    """Gaps between consecutive arrivals of each object type, one sample per
    gap, per OCPS's "Arrival Rates (independent)".
    """
    independent_arrival_rates: dict[str, list[float]] = {}
    for object_type in object_types:
        flattened_log = pm4py.ocel_flattening(ocel, object_type)
        arrival_times = flattened_log.groupby("case:concept:name").first()[
            "time:timestamp"
        ]
        arrival_times = arrival_times.apply(lambda row: row.timestamp())
        arrival_times = arrival_times.sort_values()
        independent_arrival_rates[object_type] = arrival_times.diff()[
            1:
        ].tolist()
    return independent_arrival_rates


def relative_arrival_times_distributions(
    ocel: pm4py.OCEL,
    object_types: list[str],
    object_model: distributions.ObjectModel,
) -> dict[str, dict[str, list[float]]]:
    timing_distributions: dict[str, dict[str, list[float]]] = {
        object_type: {} for object_type in object_types
    }
    log_based_relative_arrival_times: dict[str, dict[str, list[float]]] = {
        object_type: {any_object_type: [] for any_object_type in object_types}
        for object_type in object_types
    }
    arrival_times = {}
    for object_type in object_types:
        flattened_log = pm4py.ocel_flattening(ocel, object_type)
        object_type_arrival_times = flattened_log.groupby(
            "case:concept:name"
        ).first()["time:timestamp"]
        object_type_arrival_times = object_type_arrival_times.apply(
            lambda row: row.timestamp()
        )
        arrival_times[object_type] = object_type_arrival_times
    # object type -> depths -> paths -> objects -> model
    for object_type in object_types:
        for object_id, related_objects in object_model[object_type].items():
            for any_object_type, related_ids in related_objects.items():
                arrival_time = arrival_times[object_type][object_id]
                log_based_relation_times = log_based_relative_arrival_times[
                    object_type
                ][any_object_type]
                for related_object in sorted(related_ids):
                    related_arrival_time = arrival_times[any_object_type][
                        related_object
                    ]
                    relative_arrival_time = related_arrival_time - arrival_time
                    log_based_relation_times.append(relative_arrival_time)
        for any_object_type in object_types:
            log_based_relation_times = log_based_relative_arrival_times[
                object_type
            ][any_object_type]
            if log_based_relation_times:
                timing_distributions[any_object_type][object_type] = list(
                    log_based_relation_times
                )
    return timing_distributions


def compute_object_attribute_distributions(
    ocel: pm4py.OCEL,
    object_types: list[str],
) -> dict[str, dict[str, list[t.Any]]]:
    object_attribute_distributions: dict[str, dict[str, list[t.Any]]] = {
        object_type: {} for object_type in object_types
    }

    objects_table = ocel.objects
    attribute_names = [
        column
        for column in objects_table.columns
        if not column.startswith("ocel:")
    ]

    for object_type in object_types:
        rows_of_type = objects_table[objects_table["ocel:type"] == object_type]
        for attribute in attribute_names:
            values = rows_of_type[attribute].dropna()
            if values.empty:
                continue
            object_attribute_distributions[object_type][attribute] = (
                values.tolist()
            )

    return object_attribute_distributions


def create_generator_parameters(
    project: artifacts.Project,
    ocel: pm4py.OCEL,
    extended_table: pd.DataFrame,
    object_relationship_depth: int | None = None,
) -> None:
    logger.info("Measuring the distributions the generator draws from")
    object_types = artifacts.object_types(extended_table)

    known_types = activity_scope.ActivityScopes.load(project)

    leading_types_by_activity = known_types.leading_type_by_activity

    object_model = build_object_model(
        extended_table=extended_table,
        leading_types=leading_types_by_activity,
        object_types=object_types,
    )

    graph = object_type_graph.build_object_type_graph(
        object_types=object_types,
        known_types=known_types,
    )

    # Whatever is already on disk wins, so re-running discovery over a project
    # does not discard parameters that were set on it.
    generation_parameters_value = (
        generation_parameters.GenerationParameters.load_if_present(project)
        or generation_parameters.GenerationParameters.from_log(
            ocel=ocel,
            object_types=object_types,
        )
    )
    generation_parameters_value.save(project)

    distributions.ConnectedComponentsStats.from_sizes(
        connected_component_sizes(object_model, object_types)
    ).save(project)

    requested_depth = (
        object_relationship_depth
        if object_relationship_depth is not None
        else graph.diameter()
    )
    schema_distributions = compute_schema_distributions(
        object_model=object_model,
        object_types=object_types,
        evaluation_depth=requested_depth,
        graph=graph,
    )
    if schema_distributions.measured_depth < requested_depth:
        logger.warning(
            "The log only supports relationship paths down to a depth of %d,"
            " short of the %d asked for: the generator will find no support"
            " for the longer ones",
            schema_distributions.measured_depth,
            requested_depth,
        )

    timing_distributions = compute_timing_distributions(
        object_model=object_model,
        ocel=ocel,
        object_types=object_types,
    )

    object_attribute_distributions = compute_object_attribute_distributions(
        ocel=ocel,
        object_types=object_types,
    )

    schema_distributions.save(project)
    project.save(
        artifacts.DataFile.TIMING_DISTRIBUTIONS, timing_distributions.to_dict()
    )
    project.save(
        artifacts.DataFile.OBJECT_ATTRIBUTE_DISTRIBUTIONS,
        object_attribute_distributions,
    )
