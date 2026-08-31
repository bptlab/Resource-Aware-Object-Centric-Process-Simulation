import itertools
import logging

import pandas as pd
import pm4py

from raocps.core import artifacts
from raocps.model import activity_scope, silent_objects

logger = logging.getLogger(__name__)

EPSILON = 1e-9


def count_object_type_occurrences(series: pd.Series) -> float:
    count = series.count()
    if count == 0:
        return 0
    return float(len(series[series > 0])) / count


def count_unique_object_type_occurrences(series: pd.Series) -> float:
    count = series.count()
    if count == 0:
        return 0
    return float(len(series[series == 1])) / count


def object_count(value: object) -> float:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, (int, float)):
        return value
    return 0


def find_preliminary_candidates(
    extended_table: pd.DataFrame,
    object_types: list[str],
    activities: list[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    preliminary_candidates: dict[str, list[str]] = {
        activity: [] for activity in activities
    }
    allowed_object_types: dict[str, list[str]] = {
        activity: [] for activity in activities
    }

    # A frame of its own rather than columns on ``extended_table``, so that
    # callers can share one table without seeing these appear on it.
    counts = pd.DataFrame(
        {
            object_type: extended_table[
                artifacts.object_type_column(object_type)
            ].map(object_count)
            for object_type in object_types
        },
        index=extended_table.index,
    )
    counts["ocel:activity"] = extended_table["ocel:activity"]

    for object_type in object_types:
        participation_rates = counts.groupby("ocel:activity")[
            object_type
        ].apply(count_object_type_occurrences)
        uniqueness_rates = counts.groupby("ocel:activity")[object_type].apply(
            count_unique_object_type_occurrences
        )

        participating_activities = participation_rates[
            participation_rates >= EPSILON
        ].index.tolist()

        leading_candidate_activities = uniqueness_rates[
            uniqueness_rates >= 1 - EPSILON
        ].index.tolist()

        for activity in participating_activities:
            allowed_object_types[activity].append(object_type)

        for activity in leading_candidate_activities:
            preliminary_candidates[activity].append(object_type)

    return preliminary_candidates, allowed_object_types


def build_candidate_models(
    extended_table: pd.DataFrame, candidates: dict[str, list[str]]
) -> dict[str, list[str]]:
    validated_candidates = {
        activity: list(activity_candidates)
        for activity, activity_candidates in candidates.items()
    }

    candidate_models: dict[str, dict[str, dict[str, list[str]]]] = {
        activity: {
            object_type: {} for object_type in validated_candidates[activity]
        }
        for activity in validated_candidates
    }

    column_object_types = artifacts.object_types(extended_table)

    for activity, *row_objects in zip(
        extended_table["ocel:activity"],
        *(
            extended_table[column]
            for column in artifacts.object_type_columns(extended_table)
        ),
        strict=True,
    ):
        if activity not in validated_candidates:
            continue

        objects_by_type = dict(
            zip(column_object_types, row_objects, strict=True)
        )
        # The same for every candidate of this event, so built once.
        candidate_model = sorted(
            object_id
            for any_objects in row_objects
            if isinstance(any_objects, list)
            for object_id in any_objects
        )

        leading_type_candidates = list(validated_candidates[activity])
        for object_type in leading_type_candidates:
            leading_objects_at_event = objects_by_type[object_type]

            if (
                not isinstance(leading_objects_at_event, list)
                or not leading_objects_at_event
            ):
                continue

            leading_object = leading_objects_at_event[0]

            if leading_object in candidate_models[activity][object_type]:
                if (
                    candidate_model
                    != candidate_models[activity][object_type][leading_object]
                ):
                    validated_candidates[activity].remove(object_type)
            else:
                candidate_models[activity][object_type][leading_object] = (
                    candidate_model
                )

    return validated_candidates


def find_many_to_many_pairs(
    extended_table: pd.DataFrame,
    allowed_object_types: dict[str, list[str]],
) -> dict[str, set[tuple[str, str]]]:
    """Per activity, the pairs of its allowed types that relate many-to-many.

    Two objects relate when some event touches them both. A pair of types is
    many-to-many when a diamond is present -- one object co-occurring with two
    distinct objects of the other type, one of which also co-occurs with two
    distinct objects of the first -- which makes either type unable to lead an
    activity deterministically.
    """
    object_types = artifacts.object_types(extended_table)

    neighbors_by_activity: dict[
        str, dict[tuple[str, str], dict[str, set[str]]]
    ] = {activity: {} for activity in allowed_object_types}

    for activity, *row_objects in zip(
        extended_table["ocel:activity"],
        *(
            extended_table[artifacts.object_type_column(object_type)]
            for object_type in object_types
        ),
        strict=True,
    ):
        objects_by_type = dict(zip(object_types, row_objects, strict=True))

        for left, right in itertools.combinations(
            sorted(allowed_object_types[activity]), 2
        ):
            left_objects = objects_by_type[left]
            right_objects = objects_by_type[right]
            if not isinstance(left_objects, list) or not isinstance(
                right_objects, list
            ):
                continue
            neighbors = neighbors_by_activity[activity].setdefault(
                (left, right), {}
            )
            for left_object in left_objects:
                neighbors.setdefault(left_object, set()).update(right_objects)

    many_to_many: dict[str, set[tuple[str, str]]] = {}
    for activity, pairs in neighbors_by_activity.items():
        for (left, right), neighbors in pairs.items():
            if _has_diamond(neighbors):
                many_to_many.setdefault(activity, set()).add((left, right))
    return many_to_many


def _has_diamond(neighbors: dict[str, set[str]]) -> bool:
    """Whether the bipartite relation has a diamond.

    A diamond is one object related to two of the other type while one of them
    is also related to a second object of the first type: edges
    ``a1-b1, a1-b2, a2-b1``. The relationship has to settle which object of
    one type goes with which of the other, and no single type can settle it.
    """
    reverse: dict[str, set[str]] = {}
    for left_object, right_objects in neighbors.items():
        for right_object in right_objects:
            reverse.setdefault(right_object, set()).add(left_object)
    return any(
        len(right_objects) >= 2
        and any(
            len(reverse[right_object]) >= 2 for right_object in right_objects
        )
        for right_objects in neighbors.values()
    )


def find_candidates(
    extended_table: pd.DataFrame,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Per activity, the types that could lead it and the types it may touch."""
    object_types = artifacts.object_types(extended_table)
    activities = list(extended_table["ocel:activity"].unique())

    preliminary_candidates, allowed_object_types = find_preliminary_candidates(
        extended_table, object_types, activities
    )
    many_to_many = find_many_to_many_pairs(extended_table, allowed_object_types)
    if many_to_many:
        raise ValueError(
            "The log relates object types many-to-many, so no single type"
            " can lead each activity and the log cannot be processed:"
            + "".join(
                f"\n {activity}: "
                f"{', '.join(' <-> '.join(pair) for pair in sorted(pairs))}"
                for activity, pairs in many_to_many.items()
            )
        )
    validated_candidates = build_candidate_models(
        extended_table, preliminary_candidates
    )
    return validated_candidates, allowed_object_types


def without_candidates(validated_candidates: dict[str, list[str]]) -> list[str]:
    return [
        activity
        for activity, candidates in validated_candidates.items()
        if not candidates
    ]


def add_silent_object_types(
    ocel: pm4py.OCEL,
    project: artifacts.Project,
    allow_silent_objects: bool,
) -> pm4py.OCEL:
    """Invent a leading type for every activity the log leaves without one.

    Records what it invented in the project, so that simulation can strip those
    objects back out of the log it writes. Detection is left to run again
    afterwards on the log this returns: the invented types have to earn their
    place as leading types by the same rules as any other type, rather than
    being written into the scopes by hand.
    """
    silent_types: dict[str, str] = {}
    if allow_silent_objects:
        silent_types = _invent_leading_types(ocel)
    silent_objects.SilentObjectTypes(silent_types).save(project)
    return ocel


def _event_object_sets(
    ocel: pm4py.OCEL,
) -> dict[str, dict[str, frozenset[str]]]:
    """Per event, the set of object ids it touches, by object type."""
    objects_by_event: dict[str, dict[str, set[str]]] = {}
    for event_id, object_type, object_id in zip(
        ocel.relations["ocel:eid"],
        ocel.relations["ocel:type"],
        ocel.relations["ocel:oid"],
        strict=True,
    ):
        objects_by_event.setdefault(event_id, {}).setdefault(
            object_type, set()
        ).add(object_id)
    return {
        event_id: {
            object_type: frozenset(object_ids)
            for object_type, object_ids in types.items()
        }
        for event_id, types in objects_by_event.items()
    }


def _object_group_signature(
    object_sets: dict[str, frozenset[str]],
) -> frozenset[tuple[str, frozenset[str]]]:
    """The group of objects an event touches: per type, the exact set of ids.

    An event that touches nothing has the empty group.
    """
    return frozenset(
        (object_type, object_ids)
        for object_type, object_ids in object_sets.items()
    )


def _activity_object_groups(
    ocel: pm4py.OCEL,
    event_object_sets: dict[str, dict[str, frozenset[str]]],
    activity: str,
) -> tuple[frozenset[frozenset[tuple[str, frozenset[str]]]], set[str]]:
    """The distinct object groups of *activity*'s events, and every id in them.

    Two activities always touch the exact same objects exactly when their
    groups coincide; the id set is what tells a shared group of objects from
    a shared group of nothing.
    """
    groups: set[frozenset[tuple[str, frozenset[str]]]] = set()
    object_ids: set[str] = set()
    occurrences = ocel.events[ocel.events["ocel:activity"] == activity]
    for event_id in occurrences["ocel:eid"]:
        object_sets = event_object_sets.get(event_id, {})
        groups.add(_object_group_signature(object_sets))
        for ids in object_sets.values():
            object_ids.update(ids)
    return frozenset(groups), object_ids


def _can_share_silent_type(
    owner_groups: frozenset[frozenset[tuple[str, frozenset[str]]]],
    owner_object_ids: set[str],
    other_groups: frozenset[frozenset[tuple[str, frozenset[str]]]],
    other_object_ids: set[str],
) -> bool:
    """Whether *other* can be led by *owner*'s silent type.

    The two activities share objects, and in every instance of either the set
    of ids per object type is the same as in the other: they always touch the
    same groups, so one group's silent object can lead both.
    """
    return bool(owner_object_ids & other_object_ids) and (
        owner_groups == other_groups
    )


def _invent_leading_types(ocel: pm4py.OCEL) -> dict[str, str]:
    validated_candidates, _allowed = find_candidates(ocel.get_extended_table())
    activities = without_candidates(validated_candidates)
    if not activities:
        return {}

    taken = set(ocel.objects["ocel:type"].astype(str).unique())
    event_object_sets = _event_object_sets(ocel)
    groups_by_activity = {
        activity: _activity_object_groups(ocel, event_object_sets, activity)
        for activity in activities
    }

    silent_types: dict[str, str] = {}
    unassigned = list(activities)
    while unassigned:
        owner = unassigned.pop(0)
        object_type = silent_objects.unique_type_name(owner, taken)
        taken.add(object_type)
        silent_types[owner] = object_type

        owner_groups, owner_object_ids = groups_by_activity[owner]
        for activity in list(unassigned):
            groups, object_ids = groups_by_activity[activity]
            if _can_share_silent_type(
                owner_groups, owner_object_ids, groups, object_ids
            ):
                silent_types[activity] = object_type
                unassigned.remove(activity)

    _add_silent_objects(ocel, silent_types)
    logger.info(
        "No object type leads %s, so a silent one was invented for each:"
        " %s. Activities that always touch the same object groups share"
        " their type's objects, which drive the simulation and are stripped"
        " from the log it writes",
        activities,
        sorted(set(silent_types.values())),
    )
    return silent_types


def _add_silent_objects(ocel: pm4py.OCEL, silent_types: dict[str, str]) -> None:
    """One silent object per object group the shared activities touch together.

    An event's group is the exact set of object ids it touches per object
    type. Every event whose group matches gets the same silent object, so the
    activities that share a type are led by the same objects rather than by
    one per occurrence. An event that touches nothing has no group to share
    and keeps one silent object of its own.

    The objects are built by copying the event rows, so that whatever columns
    the relations carry -- the timestamp above all -- come out with the types
    they already had rather than as objects pandas has to re-infer.
    """
    from_events = [
        column
        for column in ocel.events.columns
        if column in ocel.relations.columns
    ]
    event_object_sets = _event_object_sets(ocel)

    new_relations = []
    new_objects = []
    activities_by_type: dict[str, list[str]] = {}
    for activity, object_type in silent_types.items():
        activities_by_type.setdefault(object_type, []).append(activity)

    for object_type, group_activities in activities_by_type.items():
        objects_by_group: dict[frozenset[tuple[str, frozenset[str]]], str] = {}
        object_ids: list[str] = []
        next_index = 0
        for activity in group_activities:
            occurrences = ocel.events[ocel.events["ocel:activity"] == activity]
            activity_object_ids = []
            for event_id in occurrences["ocel:eid"]:
                group = _object_group_signature(
                    event_object_sets.get(event_id, {})
                )
                object_id = objects_by_group.get(group)
                if object_id is None:
                    next_index += 1
                    object_id = f"{object_type}_{next_index}"
                    if group:
                        objects_by_group[group] = object_id
                    object_ids.append(object_id)
                activity_object_ids.append(object_id)

            relations = occurrences[from_events].copy()
            relations["ocel:oid"] = activity_object_ids
            relations["ocel:type"] = object_type
            new_relations.append(
                relations.reindex(columns=ocel.relations.columns)
            )

        new_objects.append(
            pd.DataFrame(
                {"ocel:oid": object_ids, "ocel:type": object_type}
            ).reindex(columns=ocel.objects.columns)
        )

    ocel.relations = pd.concat(
        [ocel.relations, *new_relations], ignore_index=True
    )
    ocel.objects = pd.concat([ocel.objects, *new_objects], ignore_index=True)


def extract_activity_scopes(
    extended_table: pd.DataFrame,
) -> activity_scope.ActivityScopes:
    logger.info("Detecting which object type drives each activity")
    validated_candidates, allowed_object_types = find_candidates(extended_table)

    activities_without_candidates = without_candidates(validated_candidates)
    if activities_without_candidates:
        raise ValueError(
            "Activities without leading type candidates: "
            f"{activities_without_candidates}"
            + "".join(
                [
                    f"\n {activity} allowed types "
                    f"{allowed_object_types[activity]}"
                    for activity in activities_without_candidates
                ]
            )
            + "\nPass allow_silent_objects=True to mine_simulation_model to"
            " invent a leading type for each of them instead"
        )

    return activity_scope.ActivityScopes(
        {
            activity: activity_scope.ActivityScope(
                leading_type=candidates[0],
                candidates=tuple(candidates),
                allowed_types=tuple(allowed_object_types[activity]),
            )
            for activity, candidates in validated_candidates.items()
        }
    )
