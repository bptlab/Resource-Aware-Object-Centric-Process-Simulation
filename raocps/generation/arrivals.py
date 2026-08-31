"""Assign arrival times the way OCPS's ``__make_arrival_times`` does.

Taken from ``object_model_generator.py`` in the OCPS toolchain: the objects of
the seed type carry the generated timeline -- the first arrives at the
simulation start and each next one is spaced by an independent inter-arrival
gap drawn from the mined per-object gaps ("Arrival Rates (independent)") --
and every other object arrives once, offset from the first object the
breadth-first walk reaches it from.  Each sample is the *related* type's
arrival relative to the *current* one, which is why the distribution is
looked up as ``[related_type][current_type]`` and not the other way round.

Matching and the incremental generator both build the full relation graph
before arrivals are assigned, so one walk serves both: it only touches
``object_type``, ``object_id``, the per-type neighbour sets (``related`` in
matching, ``object_model`` in the incremental generator) and ``arrival_time``.
"""

import collections
import typing as t

from raocps.generation import parametrization


def _neighbours(obj: t.Any) -> dict[str, set[t.Any]]:
    """The objects an object is linked to, per type.

    The two generators keep these under different names with the same shape.
    """
    if hasattr(obj, "object_model"):
        return t.cast("dict[str, set[t.Any]]", obj.object_model)
    return t.cast("dict[str, set[t.Any]]", obj.related)


def assign_arrival_times(
    objects_by_type: dict[str, list[t.Any]],
    *,
    seed_type: str,
    independent_arrival_parameters: dict[
        str, parametrization.AttributeParameterization
    ],
    related_arrival_parameters: dict[
        str, dict[str, parametrization.AttributeParameterization]
    ],
    simulation_start: float,
) -> None:
    """Give every object an ``arrival_time``, in place.

    Seed-type objects are spaced on one timeline by the mined per-object gaps
    of that type; everything else takes one relative draw off the first
    object that reaches it.  Times start at zero for the first seed, are
    shifted so the earliest arrival is the simulation start, and are rounded
    to whole seconds like OCPS does.
    """
    seed_gaps = independent_arrival_parameters.get(seed_type)
    if seed_gaps is None:
        raise ValueError(
            f"No independent arrival gaps mined for the seed type '{seed_type}'"
        )
    related = related_arrival_parameters
    buffer = collections.deque(objects_by_type.get(seed_type, ()))
    handled: set[t.Any] = set()
    running_timestamp = 0.0
    while buffer:
        current = buffer.popleft()
        if current.object_type == seed_type:
            current.arrival_time = running_timestamp
            running_timestamp += round(float(seed_gaps.draw()))
        handled.add(current)
        open_local_model = sorted(
            (
                neighbour
                for members in _neighbours(current).values()
                for neighbour in members
                if neighbour not in handled
            ),
            key=lambda member: (member.object_type, member.object_id),
        )
        for related_obj in open_local_model:
            related_type = related_obj.object_type
            if related_type == seed_type:
                # Seeds are only timed when the walk reaches them.
                continue
            distribution = related.get(related_type, {}).get(
                current.object_type
            )
            if distribution is None:
                raise ValueError(
                    f"Nothing mined for the arrival of '{related_type}' "
                    f"relative to '{current.object_type}'"
                )
            related_obj.arrival_time = current.arrival_time + round(
                float(distribution.draw())
            )
            handled.add(related_obj)
            if related_obj not in buffer:
                buffer.append(related_obj)

    if len(handled) != sum(
        len(objects) for objects in objects_by_type.values()
    ):
        raise ValueError("Not all objects have been assigned an arrival time")

    earliest = min(object_.arrival_time for object_ in handled)
    for objects in objects_by_type.values():
        for object_ in objects:
            object_.arrival_time = (
                object_.arrival_time - earliest + simulation_start
            )
