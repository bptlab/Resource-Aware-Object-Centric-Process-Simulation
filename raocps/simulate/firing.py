import random

from raocps.model import branching, petri, process_model, synchronization
from raocps.simulate import enablement, events, resource_pool
from raocps.simulate import state as state_module


def _find_choice_place(
    net: petri.ObjectNet, transition: petri.Transition
) -> petri.Place | None:
    for place_id in transition.inputs:
        place = net.place(place_id)
        if place.is_choice:
            return place
    return None


def _resolve_decision(
    branches: list[branching.Branch],
) -> str | None:
    if not branches:
        return None
    return random.choices(
        [branch.event_type for branch in branches],
        weights=[branch.percentage for branch in branches],
        k=1,
    )[0]


def _free_resources(
    event: events.Event, pool: resource_pool.ResourcePool
) -> None:
    for resource_ids in event.resources.values():
        for resource_id in resource_ids:
            resource = pool.resources.get(resource_id)
            if resource is not None:
                resource.available = True
            else:
                raise ValueError(f"Unknown resource id {resource_id}")


def _consume_tokens(
    event: events.ActivityEvent,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> int:
    consumed = 0
    for object_type, object_ids in event.objects.items():
        for transition in model.nets[object_type].transition_for(
            event.event_type
        ):
            for object_id in object_ids:
                for place_id in transition.inputs:
                    # if place_id.startswith("P_exit_loop"):
                    #     continue
                    consumed += state.marking.remove(
                        object_type, place_id, object_id
                    )
                for plan in model.driven_by(object_type):
                    for gate in plan.gates:
                        if transition.activity in gate.driven_consumes:
                            consumed += state.marking.remove(
                                object_type, gate.place, object_id
                            )
    return consumed


def _produce_tokens(
    event: events.Event,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> None:
    for object_type, object_ids in event.objects.items():
        for transition in model.nets[object_type].transition_for(
            event.event_type
        ):
            for object_id in object_ids:
                for place_id in transition.outputs:
                    state.marking.add(object_type, place_id, object_id)

                for plan in model.synchronization_plans:
                    if plan.driver == object_type:
                        _release_gate_to_driven(
                            plan, transition, object_id, state
                        )
                    elif plan.driven == object_type:
                        for gate in plan.gates:
                            if transition.activity in gate.driven_produces:
                                state.marking.add(
                                    object_type, gate.place, object_id
                                )


def _release_gate_to_driven(
    plan: synchronization.SynchronizationPlan,
    transition: petri.Transition,
    driver_object_id: str,
    state: state_module.SimulationState,
) -> None:
    for gate in plan.gates:
        if transition.activity not in gate.driver_produces:
            continue
        leading_node = state.node_map.get(driver_object_id)
        if leading_node is None:
            continue
        for related_object_id in leading_node.related_object_ids_by_type.get(
            plan.driven, []
        ):
            state.marking.add(plan.driven, gate.place, related_object_id)


def _build_event(
    event_type: str,
    objects: dict[str, list[str]],
    start_time: float,
    duration: float,
    model: process_model.ProcessModel,
    resources: dict[str, list[str]] | None = None,
    is_silent: bool = False,
    enable_time: float | None = None,
) -> events.Event:
    """Build one event. *enable_time* defaults to *start_time*, which is right
    for everything that fired the moment its objects were ready."""
    return events.Event(
        id=events.build_event_id(event_type, objects, model.activity_scopes),
        enable_time=start_time if enable_time is None else enable_time,
        start_time=start_time,
        end_time=start_time + duration,
        objects=objects,
        event_type=event_type,
        resources=resources or {},
        is_silent=is_silent,
    )


def _try_fire_pending(
    pending: events.PendingActivity,
    current_time: float,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> None:
    leading_type = model.leading_type_of(pending.event_type) or next(
        iter(pending.objects)
    )
    net_for_activity = model.nets.get(leading_type)
    transitions = (
        net_for_activity.transition_for(pending.event_type)
        if net_for_activity
        else ()
    )

    is_silent = len(transitions) > 0 and all(
        transition.is_silent for transition in transitions
    )
    if is_silent:
        duration = 0.0
    else:
        duration = resource_pool.draw_duration(
            state.resource_pool,
            pending.event_type,
            pending.assigned,
            current_time,
        )

    new_event = _build_event(
        pending.event_type,
        pending.objects,
        current_time,
        duration,
        model,
        resources=pending.assigned,
        is_silent=is_silent,
        # This one waited: its tokens were taken when it was queued.
        enable_time=pending.timestamp,
    )
    state.event_queue.push(new_event)


def _process_fireable_transition(
    net: petri.ObjectNet,
    event_type: str,
    involved: dict[str, list[str]],
    current_time: float,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> int:
    pool = state.resource_pool
    transitions = net.transition_for(event_type)
    if len(transitions) == 0:
        raise ValueError(f"No transition for event type '{event_type}'")

    if (
        all(transition.is_silent for transition in transitions)
        or synchronization.is_gate(event_type)
        or synchronization.is_bridge(event_type)
    ):
        new_event = _build_event(
            event_type,
            involved,
            current_time,
            duration=0.0,
            model=model,
            is_silent=True,
        )
        state.event_queue.push(new_event)
        return _consume_tokens(new_event, state, model)
    requirements = model.resource_requirements[event_type]
    result = pool.find_available(event_type, requirements)
    if result is not None:
        pool.reserve(result)
        duration = resource_pool.draw_duration(
            pool, event_type, result, current_time
        )
        new_event = _build_event(
            event_type,
            involved,
            current_time,
            duration,
            model,
            resources=result,
        )
        state.event_queue.push(new_event)
        return _consume_tokens(new_event, state, model)
    partial = pool.find_and_assign_partial(
        event_type,
        requirements,
    )
    pool.reserve(partial.assigned)
    wait_activity = events.PendingActivity(
        anchor=partial.anchor,
        event_type=event_type,
        objects=involved,
        outstanding=partial.outstanding,
        assigned=partial.assigned,
        timestamp=current_time,
    )
    state.waiting_queue.append(wait_activity)
    return _consume_tokens(wait_activity, state, model)


def _search_for_an_anchor(
    pending: events.PendingActivity,
    pool: resource_pool.ResourcePool,
) -> None:
    """A pending activity that never got an anchor has to find one before it
    can be topped up from freed resources."""
    requirements = pending.outstanding.copy()
    result = pool.find_available(pending.event_type, requirements)
    if result is not None:
        pool.reserve(result)
        pending.assigned = result
        pending.outstanding = dict.fromkeys(requirements, 0)
        return

    partial = pool.find_and_assign_partial(pending.event_type, requirements)
    if partial.anchor is not None:
        pool.reserve(partial.assigned)
        pending.assigned = partial.assigned
        pending.outstanding = partial.outstanding
        pending.anchor = partial.anchor


def _take_from_freed(
    pending: events.PendingActivity,
    anchor_resource_id: str,
    remaining: dict[str, list[str]],
    pool: resource_pool.ResourcePool,
) -> None:
    anchor_partners = pool[anchor_resource_id].partners

    for resource_type in list(remaining.keys()):
        needed = pending.outstanding.get(resource_type, 0)
        if needed <= 0:
            continue
        candidates = sorted(
            resource_id
            for resource_id in remaining[resource_type]
            if resource_id in anchor_partners.get(resource_type, [])
        )
        take = min(needed, len(candidates))
        if take == 0:
            continue

        to_assign = random.sample(candidates, take)
        pending.assigned.setdefault(resource_type, []).extend(to_assign)
        pending.outstanding[resource_type] -= take
        for resource_id in to_assign:
            remaining[resource_type].remove(resource_id)
            pool.resources[resource_id].available = False
        if not remaining[resource_type]:
            del remaining[resource_type]


def _retry_waiting_queue(
    freed_resources: dict[str, list[str]],
    current_time: float,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> None:
    pool = state.resource_pool
    remaining = {
        resource_type: sorted(resource_ids)
        for resource_type, resource_ids in freed_resources.items()
    }

    still_waiting: list[events.PendingActivity] = []
    for pending in state.waiting_queue:
        if pending.anchor is None:
            _search_for_an_anchor(pending, pool)
        else:
            _take_from_freed(pending, pending.anchor[1], remaining, pool)

        if all(
            outstanding == 0 for outstanding in pending.outstanding.values()
        ):
            _try_fire_pending(pending, current_time, state, model)
        else:
            still_waiting.append(pending)

    state.waiting_queue = still_waiting


def _handle_arrival(
    event: events.Event,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
) -> None:
    for object_type, object_ids in event.objects.items():
        net = model.nets.get(object_type)
        if net is None:
            raise ValueError(f"No net found for object type {object_type}")

        source_place_id = _arrival_place(net)
        if source_place_id is not None:
            for object_id in object_ids:
                state.marking.add(object_type, source_place_id, object_id)


def _arrival_place(net: petri.ObjectNet) -> str | None:
    # A net discovered from a log has an explicit ``source``; the fallbacks
    # cover nets whose initial marking sits somewhere else.
    for place in net.places:
        if place.id == "source":
            return place.id

    for place in net.places:
        if place.id not in net.initial or place.is_sink:
            continue
        if all(net.transition(tid).is_silent for tid in place.outputs):
            return place.id

    return net.initial[0] if net.initial else None


def simulation_step(
    state: state_module.SimulationState, model: process_model.ProcessModel
) -> bool:
    event = state.event_queue.pop()
    if event is None:
        return False
    current_time = event.end_time
    state.events_history.append(event)

    _free_resources(event, state.resource_pool)
    freed_resources: dict[str, list[str]] = dict(event.resources)

    if event.event_type == "arrival":
        _handle_arrival(event, state, model)
    else:
        _produce_tokens(event, state, model)
    _retry_waiting_queue(freed_resources, current_time, state, model)

    object_types = list(model.nets)
    random.shuffle(object_types)
    while True:
        consumed_now = 0
        for object_type in object_types:
            net = model.nets[object_type]
            transitions = list(net.transitions)
            random.shuffle(transitions)
            for transition in transitions:
                scope = {object_type} if transition.is_silent else None
                choice_place = _find_choice_place(net, transition)
                if choice_place is None:
                    consumed_now += _fire_all_enabled(
                        net,
                        transition.event_type,
                        current_time,
                        state,
                        model,
                        scope,
                    )
                else:
                    consumed_now += _fire_chosen_branch(
                        net,
                        object_type,
                        choice_place,
                        current_time,
                        state,
                        model,
                        scope,
                    )
        if consumed_now == 0:
            break

    return True


def _fire_all_enabled(
    net: petri.ObjectNet,
    event_type: str,
    current_time: float,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
    scope: set[str] | None,
) -> int:
    consumed = 0
    for involved in enablement.enabled_bindings(
        event_type, state, model, scope_object_types=scope
    ):
        consumed += _process_fireable_transition(
            net, event_type, involved, current_time, state, model
        )
    return consumed


def _fire_chosen_branch(
    net: petri.ObjectNet,
    object_type: str,
    choice_place: petri.Place,
    current_time: float,
    state: state_module.SimulationState,
    model: process_model.ProcessModel,
    scope: set[str] | None,
) -> int:
    consumed = 0
    while True:
        branches = model.branches(object_type, choice_place.id)
        if len(branches) <= 1 and not choice_place.id.startswith(
            "P_exit_loop_"
        ):
            raise ValueError(
                f"Choice place {choice_place.id} of '{object_type}' offers"
                f" {len(branches)} branches, expected at least two"
            )

        enabled: dict[str, list[dict[str, list[str]]]] = {}
        for branch in branches:
            involved_list = enablement.enabled_bindings(
                branch.event_type, state, model, scope_object_types=scope
            )
            if involved_list:
                enabled[branch.event_type] = involved_list
        if not enabled:
            return consumed

        enabled_branches = [
            branch for branch in branches if branch.event_type in enabled
        ]
        if len(enabled_branches) > 1:
            actual_branches = []
            for branch in enabled_branches:
                if not branch.event_type.startswith("bridge_"):
                    actual_branches.append(branch)
            chosen = _resolve_decision(actual_branches)
        else:
            chosen = enabled_branches[0].event_type
        if not chosen:
            raise ValueError(
                f"No branch drawn at choice place {choice_place.id} of"
                f" '{object_type}'"
            )
        consumed += _process_fireable_transition(
            net, chosen, enabled[chosen][0], current_time, state, model
        )
