import logging
import typing as t

import pm4py
import pm4py.algo.discovery.ocel.ocpn.variants.classic

from raocps.core import artifacts
from raocps.discovery import convert, pm4py_patch, types
from raocps.model import activity_scope, branching, petri, synchronization

logger = logging.getLogger(__name__)


def get_branching_probabilities(
    ocpn: types.OCPN,
    nets: dict[str, petri.ObjectNet],
    transition_ids: dict[str, dict[t.Any, str]],
) -> branching.Branching:
    # The replay diagnostics come back keyed by pm4py objects, which
    # ``transition_ids`` translates into the ids of the converted nets.
    token_based_replay = ocpn.get("token_based_replay_results")
    if token_based_replay is None:
        raise ValueError("Discovery returned no token-based replay results")

    by_object_type: dict[str, dict[str, tuple[branching.Branch, ...]]] = {}
    for object_type in ocpn["object_types"]:
        net = nets[object_type]
        place_diagnostics, transition_counts = token_based_replay[object_type]
        tokens_by_place = {
            place.name: value for place, value in place_diagnostics.items()
        }
        tokens_by_transition = {
            transition_ids[object_type][transition]: count
            for transition, count in transition_counts.items()
        }

        by_object_type[object_type] = {}
        for place in net.choice_places:
            diagnostics = tokens_by_place.get(place.id)
            if diagnostics is not None and diagnostics["c"] != diagnostics["p"]:
                raise ValueError(
                    f"Token-based replay does not fit the log: place"
                    f" {place.id} of '{object_type}' consumed"
                    f" {diagnostics['c']} tokens but produced"
                    f" {diagnostics['p']}"
                )
            produced_tokens = diagnostics["p"] if diagnostics else 0
            if produced_tokens == 0:
                if not place.id.startswith("P_exit_loop_"):
                    raise ValueError(
                        f"Replay produced no tokens in choice place {place.id}"
                        f" of '{object_type}'"
                    )
                produced_tokens = len(place.outputs)
                for transition_id in place.outputs:
                    tokens_by_transition[transition_id] = 1

            by_object_type[object_type][place.id] = tuple(
                branching.Branch(
                    event_type=net.transition(transition_id).event_type,
                    percentage=tokens_by_transition.get(transition_id, 0)
                    / produced_tokens,
                    tokens=tokens_by_transition.get(transition_id, 0),
                    total_tokens=produced_tokens,
                )
                for transition_id in place.outputs
            )
    return branching.Branching(by_object_type)


def _apply_loop_exits(
    loop_exits: list[types.LoopExit],
    nets: dict[str, petri.ObjectNet],
    double_arcs: dict[str, dict[str, bool]],
) -> None:
    for exit_loop in loop_exits:
        leader = exit_loop.leader_object_type
        if leader not in nets:
            continue
        for exit_gate_leader in exit_loop.exit_gate_leader:
            nets[leader] = nets[leader].with_exit_loop(
                activity=exit_loop.activity,
                skip_gate_labels=exit_loop.skip_gates,
                exit_gate_label=exit_gate_leader,
                place_id=exit_loop.exit_place,
            )
            double_arcs.setdefault(leader, {})[exit_gate_leader] = True


def _record_scopes(
    entries: list[tuple[str, activity_scope.ActivityScope]],
    project: artifacts.Project,
) -> None:
    if not entries:
        return
    known = activity_scope.ActivityScopes.load(project)
    for activity, entry in entries:
        known = known.with_activity(activity, entry)
    known.save(project)


def _record_exit_gate_scopes(
    loop_exits: list[types.LoopExit], project: artifacts.Project
) -> None:
    _record_scopes(
        [
            (
                exit_gate_leader,
                activity_scope.ActivityScope(
                    leading_type=exit_loop.looper_object_type,
                    allowed_types=(
                        exit_loop.leader_object_type,
                        exit_loop.looper_object_type,
                    ),
                    candidates=(),
                ),
            )
            for exit_loop in loop_exits
            for exit_gate_leader in exit_loop.exit_gate_leader
        ],
        project,
    )


def _find_place_by_nearby_activities(
    net: petri.ObjectNet,
    previous_activity: str | None,
    next_activity: str | None,
) -> petri.Place | None:
    for place in net.places:
        previous_activities = {
            net.transition(transition_id).activity
            for transition_id in place.inputs
        }

        next_activities = {
            net.transition(transition_id).activity
            for transition_id in place.outputs
        }

        if (
            previous_activity is None
            or previous_activity in previous_activities
        ) and (next_activity is None or next_activity in next_activities):
            return place

    return None


def _with_transition(
    net: petri.ObjectNet, transition: petri.Transition
) -> petri.ObjectNet:
    transitions = (*net.transitions, transition)
    return petri.ObjectNet(
        places=petri.places_from_transitions(net.place_ids, transitions),
        transitions=transitions,
        initial=net.initial,
        final=net.final,
    )


def _add_divergent_loop_skip(
    plans: list[synchronization.SynchronizationPlan],
    loop_exits: list[types.LoopExit],
    nets: dict[str, petri.ObjectNet],
    double_arcs: dict[str, dict[str, bool]],
) -> list[tuple[str, activity_scope.ActivityScope]]:
    count = 0
    new_transitions = []
    skip_gate_scopes: list[tuple[str, activity_scope.ActivityScope]] = []
    if len(loop_exits) > 0:
        for plan, loop_exit in zip(
            plans[-len(loop_exits) :], loop_exits, strict=True
        ):
            for object_type, net in nets.items():
                if object_type != plan.driver:
                    continue
                if loop_exit.exit_place not in net.place_ids:
                    raise ValueError("Something is wrong, it should be there")
                new_transition_name = f"sync_gate_loop_skip_{count}"
                nets[object_type] = _with_transition(
                    net,
                    petri.Transition(
                        id=new_transition_name,
                        activity=new_transition_name,
                        inputs=(loop_exit.exit_place,),
                        outputs=(),
                    ),
                )
                count += 1
                new_transitions.append(new_transition_name)
                double_arcs.setdefault(object_type, {})[new_transition_name] = (
                    True
                )

        for plan, loop_exit, new_transition_name in zip(
            plans[-len(loop_exits) :], loop_exits, new_transitions, strict=True
        ):
            for object_type, net in nets.items():
                if object_type != plan.driven:
                    continue
                if len(net.transition_for(loop_exit.exit_gate_leader[0])) == 0:
                    raise ValueError("Something is wrong, it should be there")
                if len(plan.gates) != 1:
                    raise ValueError("Something is wrong, it should be there")
                if len(plan.gates[0].driven_consumes) != 2:
                    raise ValueError("Something is wrong, it should be there")
                place = _find_place_by_nearby_activities(
                    net,
                    plan.gates[0].driven_consumes[0],
                    plan.gates[0].driven_consumes[1],
                )
                if place is None:
                    place = _find_place_by_nearby_activities(
                        net,
                        plan.gates[0].driven_consumes[1],
                        plan.gates[0].driven_consumes[0],
                    )
                if place is None:
                    raise ValueError("Something is wrong, it should be there")
                final_place = _find_place_by_nearby_activities(
                    net, loop_exit.exit_gate_leader[0], None
                )
                if final_place is None:
                    raise ValueError("Something is wrong, it should be there")

                nets[object_type] = _with_transition(
                    net,
                    petri.Transition(
                        id=new_transition_name,
                        activity=new_transition_name,
                        inputs=(place.id,),
                        outputs=(final_place.id,),
                    ),
                )
                skip_gate_scopes.append(
                    (
                        new_transition_name,
                        activity_scope.ActivityScope(
                            leading_type=plan.driven,
                            allowed_types=(plan.driver, plan.driven),
                            candidates=(),
                        ),
                    )
                )
    return skip_gate_scopes


def discover(
    ocel: pm4py.OCEL,
    project: artifacts.Project,
) -> types.DiscoveryResult:
    pm4py_patch.install()

    parameters_enum = pm4py_patch.Parameters
    scopes = activity_scope.ActivityScopes.load(project)
    ocpn = pm4py_patch.discover_ocpn(
        ocel,
        scopes,
        parameters={
            parameters_enum.DIAGNOSTICS_WITH_TOKEN_BASED_REPLAY.value: True
        },
    )
    # Convert away from pm4py straight after discovery: its nodes hash by
    # memory address, so nothing downstream should ever hold one.
    discovered_nets = ocpn.get("petri_nets")
    if discovered_nets is None:
        raise ValueError("Discovery returned no Petri nets")

    nets: dict[str, petri.ObjectNet] = {}
    transition_ids: dict[str, dict[t.Any, str]] = {}
    for object_type, (net, initial, final) in discovered_nets.items():
        nets[object_type], transition_ids[object_type] = convert.to_object_net(
            net, initial, final, object_type
        )

    double_arcs = ocpn.get("double_arcs_on_activity")
    if double_arcs is None:
        raise ValueError("Discovery returned no double-arc annotations")

    loop_exits = ocpn.get("loop_exits", [])
    _apply_loop_exits(loop_exits, nets, double_arcs)

    # skip_gate_scopes = _add_divergent_loop_skip(
    #     plans, loop_exits, nets, double_arcs
    # )
    if project is not None:
        _record_exit_gate_scopes(loop_exits, project)
        # _record_scopes(skip_gate_scopes, project)

    return types.DiscoveryResult(
        nets=nets,
        branching=get_branching_probabilities(ocpn, nets, transition_ids),
        double_arcs=double_arcs,
        synchronization_plans=tuple(ocpn.get("synchronization_plans", [])),
    )


def discover_and_save(project: artifacts.Project, ocel: pm4py.OCEL) -> None:
    logger.info("Discovering an object-centric Petri net per object type")
    result = discover(ocel=ocel, project=project)
    project.save(artifacts.DataFile.OCPN, result.to_dict())
    result.branching.save(project)
