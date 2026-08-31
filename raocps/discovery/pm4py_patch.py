# ``get_places_shortest_path`` is only ever reached from inside pm4py's
# token-based replay, so it has to be rebound process-wide rather than called.
# :func:`install` does that, and has to run before :func:`discover_ocpn`.

import collections
import copy
import enum
import itertools
import typing as t

import pandas as pd
import pm4py
import pm4py.algo.conformance.tokenreplay.algorithm
import pm4py.algo.discovery.inductive.algorithm
import pm4py.algo.discovery.ocel.ocdfg.variants.classic
import pm4py.algo.discovery.ocel.ocpn.variants.classic
import pm4py.objects.conversion.process_tree.converter
import pm4py.objects.ocel.util.flattening
import pm4py.objects.petri_net.obj
import pm4py.objects.petri_net.utils.petri_utils
import pm4py.objects.process_tree.obj
import pm4py.util.exec_utils

from raocps.discovery import coordination, pm4py_order, trees, types
from raocps.model import activity_scope, synchronization

#: What pm4py's process-tree converter hands back: the net and its two
#: markings.
type PetriNetTriple = tuple[
    pm4py.objects.petri_net.obj.PetriNet,
    pm4py.objects.petri_net.obj.Marking,
    pm4py.objects.petri_net.obj.Marking,
]


class Parameters(enum.Enum):
    DOUBLE_ARC_THRESHOLD = "double_arc_threshold"
    DIAGNOSTICS_WITH_TOKEN_BASED_REPLAY = "diagnostics_with_token_based_replay"


def _is_undistorted(
    patterns: coordination.InteractionPatterns,
    object_type: str,
    activity: str,
) -> bool:
    """Whether *activity* is free of every interaction pattern that would
    distort how *object_type* runs through it."""
    return not any(
        object_type in pattern.get(activity, set())
        for pattern in (
            patterns.divergent,
            patterns.convergent,
            patterns.deficient,
        )
    )


def _discover_loop_coordination_for_pair(
    process_trees: dict[str, pm4py.objects.process_tree.obj.ProcessTree],
    patterns: coordination.InteractionPatterns,
    first_object_type: str,
    second_object_type: str,
    activity: str,
    count: int,
    plans: list[synchronization.SynchronizationPlan],
) -> tuple[
    list[synchronization.SynchronizationPlan] | None,
    int,
    types.LoopExit | None,
]:
    """Both types share *activity*.  The pattern only applies when exactly one
    of them loops over it, and the other one is undistorted by it."""
    first_loops = (
        coordination.find_loop_containing_activity(
            process_trees[first_object_type], activity
        )
        is not None
    )
    second_loops = (
        coordination.find_loop_containing_activity(
            process_trees[second_object_type], activity
        )
        is not None
    )

    if first_loops and not second_loops:
        leader, looper = second_object_type, first_object_type
    elif second_loops and not first_loops:
        leader, looper = first_object_type, second_object_type
    else:
        return None, count, None

    if looper not in patterns.divergent.get(activity, set()):
        return None, count, None
    if not _is_undistorted(patterns, leader, activity):
        return None, count, None

    return coordination.discover_loop_coordination(
        process_trees[leader],
        process_trees[looper],
        leader,
        looper,
        activity,
        count,
        [
            plan
            for plan in plans
            if plan.activity == activity
            and plan.driver == leader
            and plan.driven == looper
        ],
    )


def add_bridges(tree: pm4py.ProcessTree, count: int) -> int:
    if tree.operator == pm4py.objects.process_tree.obj.Operator.LOOP:
        body = tree.children[0]
        new_activity = trees.make_activity(f"bridge_{count}", tree)
        count += 1
        new_body = trees.make_operator(
            pm4py.objects.process_tree.obj.Operator.XOR,
            [body, new_activity],
            tree,
        )
        tree.children[0] = new_body

    for child in tree.children:
        count = add_bridges(child, count)
    return count


def discover_ocpn(
    ocel: pm4py.OCEL,
    scopes: activity_scope.ActivityScopes,
    parameters: dict[str, t.Any] | None = None,
) -> types.OCPN:
    if parameters is None:
        parameters = {}

    ocpn = _discover_ocdfg(ocel, parameters)
    object_types = ocpn["object_types"]

    process_trees, flat_logs = _discover_trees(ocel, object_types, parameters)
    # HERE for DEBUG process trees
    # for ot, process_tree in process_trees.items():
    #     pm4py.vis.view_process_tree(process_tree, graph_title=ot)

    plans, loop_exits = _discover_coordination(
        ocel, object_types, process_trees, scopes
    )
    # count = 0
    # for tree in process_trees.values():
    #     count = add_bridges(tree, count)

    petri_nets, token_based_replay_results = _convert_and_replay(
        object_types, process_trees, flat_logs, parameters
    )
    ocpn["petri_nets"] = petri_nets
    # HERE for DEBUG petri nets
    # for obj, net in petri_nets.items():
    #     pm4py.view_petri_net(*net, graph_title=obj)
    ocpn["double_arcs_on_activity"] = _double_arcs_on_activity(
        ocpn,
        pm4py.util.exec_utils.get_param_value(
            Parameters.DOUBLE_ARC_THRESHOLD, parameters, 0.8
        ),
    )
    ocpn["token_based_replay_results"] = token_based_replay_results
    ocpn["synchronization_plans"] = plans
    ocpn["loop_exits"] = loop_exits
    # DEBUG

    # ocpn["tbr_results"] = token_based_replay_results
    # ocpn["activities"] = ocpn["activities"] | {
    #     f"sync_gate_{n}" for n in range(30)
    # }
    #
    # gviz = pm4py.visualization.ocel.ocpn.visualizer.apply(ocpn)
    # pm4py.visualization.ocel.ocpn.visualizer.save(gviz, "ocpn.jpeg")

    return ocpn


def _discover_ocdfg(
    ocel: pm4py.OCEL, parameters: dict[str, t.Any]
) -> types.OCPN:
    ocdfg_parameters = copy.copy(parameters)
    ocdfg_parameters["compute_edges_performance"] = False
    ocpn = t.cast(
        types.OCPN,
        pm4py.algo.discovery.ocel.ocdfg.variants.classic.apply(
            ocel, parameters=ocdfg_parameters
        ),
    )
    # pm4py hands this over as a set; sorted once, for every consumer.
    ocpn["object_types"] = sorted(ocpn["object_types"])
    return ocpn


def _double_arcs_on_activity(
    ocpn: types.OCPN, double_arc_threshold: float
) -> dict[str, dict[str, bool]]:
    """Which activities take a variable number of objects of a type, judged by
    how rarely they were seen holding exactly one."""
    double_arcs: dict[str, dict[str, bool]] = {}
    for object_type in ocpn["object_types"]:
        objects_by_activity = ocpn["activities_ot"]["total_objects"][
            object_type
        ]
        double_arcs[object_type] = {}
        for activity, entries in objects_by_activity.items():
            objects_per_event = collections.Counter(
                entry[0] for entry in entries
            )
            single_object_ratio = sum(
                1 for count in objects_per_event.values() if count == 1
            ) / len(objects_per_event)
            double_arcs[object_type][activity] = (
                single_object_ratio <= double_arc_threshold
            )
    return double_arcs


def _discover_trees(
    ocel: pm4py.OCEL,
    object_types: list[str],
    parameters: dict[str, t.Any],
) -> tuple[
    dict[str, pm4py.objects.process_tree.obj.ProcessTree],
    dict[str, pd.DataFrame],
]:
    """A process tree per object type, alongside the flat log it was mined
    from, which the token-based replay needs again later."""
    inductive_miner_parameters = copy.copy(parameters)
    inductive_miner_parameters["disable_fallthroughs"] = False
    inductive_miner_parameters["disable_strict_sequence_cut"] = False

    process_trees: dict[str, pm4py.objects.process_tree.obj.ProcessTree] = {}
    flat_logs: dict[str, pd.DataFrame] = {}

    for object_type in object_types:
        flat_log = pm4py.objects.ocel.util.flattening.flatten(
            ocel, object_type, parameters=parameters
        )
        process_tree = pm4py.algo.discovery.inductive.algorithm.apply(
            flat_log, parameters=inductive_miner_parameters
        )

        # HERE for DEBUG process trees
        # pm4py.vis.view_process_tree(process_tree, graph_title=object_type)

        process_tree = trees.normalize_tree(
            trees.simplify_redundant_xor_tau(process_tree)
        )
        process_tree = trees.normalize_tree(
            trees.simplify_redundant_loop_tau(process_tree)
        )
        # process_tree = trees.normalize_tree(
        #     trees.remove_sequence_from_inner_loop(process_tree)
        # )
        #
        # process_tree = trees.normalize_tree(
        #     trees.parallel_in_loop_to_parallel_loops(process_tree)
        # )
        #
        # process_tree = trees.normalize_tree(
        #     trees.xors_out_of_loops(process_tree)
        # )

        pairwise_trees = trees.mine_pairwise_parallel_trees(
            process_tree, flat_log
        )
        process_tree = trees.normalize_tree(
            trees.replace(process_tree, pairwise_trees)
        )

        flat_logs[object_type] = flat_log
        process_trees[object_type] = trees.normalize_tree(process_tree)

        if trees.contains_nested_loop(process_tree):
            raise ValueError(
                f"Loop inside a loop is not supported for object type"
                f" '{object_type}'"
            )
    return process_trees, flat_logs


def _discover_coordination(
    ocel: pm4py.OCEL,
    object_types: list[str],
    process_trees: dict[str, pm4py.objects.process_tree.obj.ProcessTree],
    scopes: activity_scope.ActivityScopes,
) -> tuple[list[synchronization.SynchronizationPlan], list[types.LoopExit]]:
    """The synchronization the per-type trees cannot express on their own.  The
    trees are given their auxiliary gate nodes along the way, in place."""
    patterns = coordination.get_interaction_patterns(ocel.relations)

    count = 0
    for tree in process_trees.values():
        coordination.synchronize_node(tree, count)
        count += 1
        tree, count = coordination.add_synchronization_auxiliary_nodes(
            tree, count
        )

    # Flat: every producer hands back a list of plans, and the grouping by
    # producer was never read back.
    plans: list[synchronization.SynchronizationPlan] = []
    # for tree_object_type, (leading_type, related) in combinations.items():
    #     if leading_type is None or tree_object_type != leading_type:
    #         continue
    #     for related_type in sorted(related):
    #         if leading_type == related_type:
    #             continue
    #         plans.extend(
    #             coordination.discover_coordination_layer(
    #                 process_trees[leading_type],
    #                 process_trees[related_type],
    #                 leading_type,
    #                 related_type,
    #                 scopes,
    #             )
    #         )
    for first_object_type, second_object_type in itertools.permutations(
        object_types, 2
    ):
        plans.extend(
            coordination.discover_coordination_layer(
                process_trees[first_object_type],
                process_trees[second_object_type],
                first_object_type,
                second_object_type,
                scopes,
            )
        )

    loop_exits: list[types.LoopExit] = []
    new_plans: list[synchronization.SynchronizationPlan] = []

    for first_object_type, second_object_type in itertools.combinations(
        object_types, 2
    ):
        first_activities = trees.get_activities(
            process_trees[first_object_type]
        )
        second_activities = trees.get_activities(
            process_trees[second_object_type]
        )
        for activity in sorted(first_activities & second_activities):
            if first_object_type != scopes.leading_type_of(
                activity
            ) and second_object_type != scopes.leading_type_of(activity):
                continue
            plan, count, loop_exit = _discover_loop_coordination_for_pair(
                process_trees,
                patterns,
                first_object_type,
                second_object_type,
                activity,
                count,
                plans,
            )
            if plan is not None and loop_exit is not None:
                new_plans.extend(plan)
                loop_exits.append(loop_exit)

    still_relevant_old_plans = []
    deleted_gates = []
    for old_plan in plans:
        new_gates = []
        for gate in old_plan.gates:
            keep = True
            for loop_exit in loop_exits:
                for exit_gate_leader in loop_exit.exit_gate_leader:
                    if exit_gate_leader in gate.driven_consumes:
                        keep = False
            if keep:
                new_gates.append(gate)
            else:
                deleted_gates.append(gate)

        if len(new_gates) > 0:
            old_plan.gates = tuple(new_gates)
            still_relevant_old_plans.append(old_plan)

    return still_relevant_old_plans + new_plans, loop_exits


def _convert_and_replay(
    object_types: list[str],
    process_trees: dict[str, pm4py.objects.process_tree.obj.ProcessTree],
    flat_logs: dict[str, pd.DataFrame],
    parameters: dict[str, t.Any],
) -> tuple[dict[str, PetriNetTriple], dict[str, t.Any]]:
    """Turn each tree into a Petri net, and replay its flat log over it to
    learn how often every place and transition was reached."""
    token_based_replay_parameters = copy.copy(parameters)
    token_based_replay_parameters["enable_pltr_fitness"] = True
    token_based_replay_parameters["show_progress_bar"] = False

    petri_nets: dict[str, PetriNetTriple] = {}
    token_based_replay_results: dict[str, t.Any] = {}

    for object_type in object_types:
        petri_net = t.cast(
            PetriNetTriple,
            pm4py.objects.conversion.process_tree.converter.apply(
                process_trees[object_type], parameters=parameters
            ),
        )

        (
            replayed_traces,
            place_fitness_per_trace,
            _transition_fitness_per_trace,
            _notexisting_activities_in_model,
        ) = pm4py.algo.conformance.tokenreplay.algorithm.apply(
            flat_logs[object_type],
            petri_net[0],
            petri_net[1],
            petri_net[2],
            parameters=token_based_replay_parameters,
        )
        place_diagnostics = {
            place: {"m": 0, "r": 0, "c": 0, "p": 0}
            for place in place_fitness_per_trace
        }
        transition_count = dict.fromkeys(petri_net[0].transitions, 0)
        for place, diagnostics in place_fitness_per_trace.items():
            place_diagnostics[place]["m"] += diagnostics["m"]
            place_diagnostics[place]["r"] += diagnostics["r"]
            place_diagnostics[place]["c"] += diagnostics["c"]
            place_diagnostics[place]["p"] += diagnostics["p"]

        for trace in replayed_traces:
            trace_dict = t.cast(dict[str, t.Any], trace)
            for transition in trace_dict["activated_transitions"]:
                transition_count[transition] += 1

        token_based_replay_results[object_type] = (
            place_diagnostics,
            transition_count,
        )

        petri_nets[object_type] = petri_net

    return petri_nets, token_based_replay_results


def _get_places_shortest_path(
    net: t.Any,
    place_to_populate: t.Any,
    current_place: t.Any,
    places_shortest_path: dict[t.Any, dict[t.Any, list[t.Any]]],
    actual_list: list[t.Any],
    recursion_depth: int,
    max_recursion_depth: int,
) -> dict[t.Any, dict[t.Any, list[t.Any]]]:
    if recursion_depth > max_recursion_depth:
        return places_shortest_path
    if place_to_populate not in places_shortest_path:
        places_shortest_path[place_to_populate] = {}
    for arc in pm4py_order.out_arcs(current_place):
        if arc.target.label is None or synchronization.is_gate(
            arc.target.label
        ):
            for successor_place in pm4py_order.out_arcs(arc.target):
                if successor_place.target not in places_shortest_path[
                    place_to_populate
                ] or len(actual_list) + 1 < len(
                    places_shortest_path[place_to_populate][
                        successor_place.target
                    ]
                ):
                    new_actual_list = copy.copy(actual_list)
                    new_actual_list.append(arc.target)
                    places_shortest_path[place_to_populate][
                        successor_place.target
                    ] = copy.copy(new_actual_list)
                    places_shortest_path = pm4py.objects.petri_net.utils.petri_utils.get_places_shortest_path(  # noqa: E501
                        net,
                        place_to_populate,
                        successor_place.target,
                        places_shortest_path,
                        new_actual_list,
                        recursion_depth + 1,
                        max_recursion_depth,
                    )
    return places_shortest_path


def install() -> None:
    pm4py.objects.petri_net.utils.petri_utils.get_places_shortest_path = (
        _get_places_shortest_path
    )
