# The one-way door from a freshly discovered pm4py net into our own, so that
# nothing downstream has to know pm4py exists.

import collections
import typing as t

from raocps.discovery import pm4py_order
from raocps.model import petri


def _adjacency(
    net: t.Any,
) -> tuple[dict[t.Any, list[str]], dict[t.Any, list[str]]]:
    # ``net.arcs`` is the authoritative collection: the per-node ``in_arcs``
    # and ``out_arcs`` can be incomplete, because arcs built during discovery
    # are sometimes added to the net without being registered on their nodes.
    inputs: dict[t.Any, list[str]] = collections.defaultdict(list)
    outputs: dict[t.Any, list[str]] = collections.defaultdict(list)
    for arc in net.arcs:
        if isinstance(arc.source, pm4py_order.Place):
            inputs[arc.target].append(arc.source.name)
        else:
            outputs[arc.source].append(arc.target.name)
    return inputs, outputs


def to_object_net(
    net: t.Any, initial_marking: t.Any, final_marking: t.Any, object_type: str
) -> tuple[petri.ObjectNet, dict[t.Any, str]]:
    duplicate_places = [
        name
        for name, count in collections.Counter(
            place.name for place in net.places
        ).items()
        if count > 1
    ]
    if duplicate_places:
        raise ValueError(
            f"Petri net has duplicate place names {sorted(duplicate_places)}. "
            f"Place names must be unique: they become place ids, and the "
            f"simulation marking is keyed by them."
        )

    inputs, outputs = _adjacency(net)

    def key(transition: t.Any) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        # pm4py names transitions with uuid4, so the id has to come from the
        # transition's label and its surroundings instead.
        return (
            transition.label or "",
            tuple(sorted(inputs[transition])),
            tuple(sorted(outputs[transition])),
        )

    ordered = sorted(net.transitions, key=key)
    duplicates = [
        structure
        for structure, count in collections.Counter(
            key(transition) for transition in ordered
        ).items()
        if count > 1
    ]
    if duplicates:
        raise ValueError(
            f"Petri net has structurally indistinguishable transitions "
            f"{sorted(duplicates)}. They cannot be ordered deterministically, "
            f"so a stronger tie-break is needed before this net can be "
            f"simulated reproducibly."
        )

    ids = {
        transition: f"{object_type}_" + petri.TRANSITION_ID.format(index)
        for index, transition in enumerate(ordered)
    }
    transitions = tuple(
        petri.Transition(
            id=ids[transition],
            activity=transition.label,
            inputs=tuple(sorted(inputs[transition])),
            outputs=tuple(sorted(outputs[transition])),
        )
        for transition in ordered
    )
    object_net = petri.ObjectNet(
        places=petri.places_from_transitions(
            [place.name for place in net.places], transitions
        ),
        transitions=transitions,
        initial=_marked_place_ids(initial_marking),
        final=_marked_place_ids(final_marking),
    )
    return object_net, ids


def _marked_place_ids(marking: t.Any) -> tuple[str, ...]:
    if not marking:
        return ()
    return tuple(
        sorted(place.name for place, count in marking.items() if count > 0)
    )
