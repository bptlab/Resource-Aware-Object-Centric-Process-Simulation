import random

from raocps.model import petri, process_model
from raocps.simulate import marking as marking_module
from raocps.simulate import state as state_module


def _enabled_object_ids_for_single_type(
    transitions: tuple[petri.Transition, ...],
    object_type: str,
    marking: marking_module.Marking,
    model: process_model.ProcessModel,
) -> list[dict[str, list[str]]]:
    object_ids_in_marking: dict[str, set[str]] = {}
    for transition in transitions:
        for place_id in transition.inputs:
            present = marking.object_ids(object_type, place_id)
            if not present:
                return []
            object_ids_in_marking[place_id] = present

        for plan in model.driven_by(object_type):
            for gate in plan.gates:
                if transition.activity in gate.driven_consumes:
                    object_ids_in_marking[gate.place] = marking.object_ids(
                        object_type, gate.place
                    )

    if not object_ids_in_marking:
        return []

    enabled = sorted(set.intersection(*object_ids_in_marking.values()))
    random.shuffle(enabled)
    return [{object_type: [object_id]} for object_id in enabled]


def _transitions_by_object_type(
    event_type: str,
    model: process_model.ProcessModel,
    scope_object_types: set[str] | None,
) -> dict[str, tuple[petri.Transition, ...]]:
    involved: dict[str, tuple[petri.Transition, ...]] = {}
    for object_type, net in model.nets.items():
        if (
            scope_object_types is not None
            and object_type not in scope_object_types
        ):
            continue
        transitions = net.transition_for(event_type)
        if transitions:
            involved[object_type] = transitions
    return involved


def _object_ids_in_all_inputs(
    transitions: tuple[petri.Transition, ...],
    object_type: str,
    object_ids: list[str],
    marking: marking_module.Marking,
) -> list[str]:
    place_ids = [
        place_id for transition in transitions for place_id in transition.inputs
    ]
    return [
        object_id
        for object_id in object_ids
        if all(
            marking.count(object_type, place_id, object_id) > 0
            for place_id in place_ids
        )
    ]


def _bind_non_leading_types(
    entry: dict[str, list[str]],
    leading_node: state_module.Node,
    leading_object_type: str,
    involved_object_types: dict[str, tuple[petri.Transition, ...]],
    event_type: str,
    marking: marking_module.Marking,
    model: process_model.ProcessModel,
) -> bool:
    """Add what each non-leading type contributes to *entry*, or report that
    this leading object cannot fire the transition after all."""
    for object_type, transitions in involved_object_types.items():
        if object_type == leading_object_type:
            continue
        related = leading_node.related_object_ids_by_type.get(object_type, [])
        if not (
            len(related) == 1 or model.has_double_arcs(object_type, event_type)
        ):
            raise ValueError(
                f"Transition from {transitions[0].inputs}"
                f" to {transitions[0].outputs} with"
                f" event type '{event_type}':"
                f" leading type is {leading_object_type}"
                f" and non-leading type '{object_type}' has"
                f" {len(related)} related objects"
                f" ({related}), but expected exactly 1"
                f" or variable arcs (double arcs)"
                f" to be enabled for this type."
                f" Double arcs on activity:"
                f" {model.has_double_arcs(object_type, event_type)}"
            )
        matching_object_ids = _object_ids_in_all_inputs(
            transitions, object_type, related, marking
        )
        if len(matching_object_ids) != len(related):
            return False
        entry[object_type] = matching_object_ids
    return True


def _already_bound(
    results: list[dict[str, list[str]]], entry: dict[str, list[str]]
) -> bool:
    return any(
        any(
            set(previous.get(object_type, [])) & set(entry[object_type])
            for object_type in entry
        )
        for previous in results
    )


def enabled_bindings(
    event_type: str,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
    scope_object_types: set[str] | None = None,
) -> list[dict[str, list[str]]]:
    marking = state.marking
    involved_object_types = _transitions_by_object_type(
        event_type, model, scope_object_types
    )
    if not involved_object_types:
        return []

    if len(involved_object_types) == 1:
        object_type, transitions = next(iter(involved_object_types.items()))
        if model.has_double_arcs(object_type, event_type):
            raise ValueError(
                f"Event type '{event_type}' is fired by '{object_type}'"
                f" alone, and with variable arcs. Every event type needs a"
                f" leading type that fires it with single arcs."
            )
        return _enabled_object_ids_for_single_type(
            transitions, object_type, marking, model
        )

    leading_object_type = model.leading_type_of(event_type)
    if (
        leading_object_type is None
        or leading_object_type not in involved_object_types
    ):
        raise ValueError(
            f"Event type '{event_type}' is fired by"
            f" {sorted(involved_object_types)}, none of which is its"
            f" leading type"
        )

    results: list[dict[str, list[str]]] = []
    for entry in _enabled_object_ids_for_single_type(
        involved_object_types[leading_object_type],
        leading_object_type,
        marking,
        model,
    ):
        leading_object_id = entry[leading_object_type][0]
        leading_node = state.node_map.get(leading_object_id)
        if leading_node is None:
            raise ValueError(
                f"No object graph node for object id {leading_object_id}"
            )
        if _bind_non_leading_types(
            entry,
            leading_node,
            leading_object_type,
            involved_object_types,
            event_type,
            marking,
            model,
        ) and not _already_bound(results, entry):
            results.append(entry)

    return results
