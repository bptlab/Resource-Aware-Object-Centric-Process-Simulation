import dataclasses
import logging
import typing as t

import pandas as pd
from pm4py.objects.process_tree import obj

from raocps.discovery import trees, types
from raocps.model import activity_scope, synchronization

logger = logging.getLogger(__name__)

type ObjectTypesByActivity = dict[str, set[str]]


@dataclasses.dataclass(frozen=True)
class InteractionPatterns:
    divergent: ObjectTypesByActivity
    convergent: ObjectTypesByActivity
    related: ObjectTypesByActivity
    deficient: ObjectTypesByActivity


@dataclasses.dataclass(frozen=True)
class SubtreeTypes:
    divergent: set[str]
    convergent: set[str]
    related: set[str]
    deficient: set[str]
    labels: set[str]

    @classmethod
    def empty(cls) -> "SubtreeTypes":
        return cls(set(), set(), set(), set(), set())

    def union(self, other: "SubtreeTypes") -> "SubtreeTypes":
        return SubtreeTypes(
            divergent=self.divergent | other.divergent,
            convergent=self.convergent | other.convergent,
            related=self.related | other.related,
            deficient=self.deficient | other.deficient,
            labels=self.labels | other.labels,
        )

    @property
    def undistorted(self) -> set[str]:
        return self.related - self.divergent - self.convergent - self.deficient


def add_synchronization_auxiliary_nodes(
    tree: obj.ProcessTree, count: int
) -> tuple[obj.ProcessTree, int]:

    new_children = []
    for child in tree.children:
        child_tree, count = add_synchronization_auxiliary_nodes(child, count)
        new_children.append(child_tree)
    tree.children = new_children

    if tree.operator == obj.Operator.XOR:
        for child in tree.children:
            synchronize_node(child, count)
            count += 1
    if tree.operator == obj.Operator.LOOP:
        for child in tree.children[1:]:
            synchronize_node(child, count)
            count += 1
        synchronize_node(tree, count, invert=True)
        count += 1
    return tree, count


def synchronize_node(
    node: obj.ProcessTree, count: int, invert: bool = False
) -> None:
    old_operator = node.operator
    old_children = node.children
    old_label = node.label

    node.operator = obj.Operator.SEQUENCE

    choice_node = obj.ProcessTree(
        operator=old_operator,
        children=old_children,
        parent=node,
        label=old_label,
    )

    synchronization_node = obj.ProcessTree(
        operator=None, label=synchronization.gate_label(count), parent=node
    )

    for child in old_children:
        child.parent = choice_node

    if invert:
        node.children = [choice_node, synchronization_node]
    else:
        node.children = [synchronization_node, choice_node]


def find_first_activities_before_target_activity(
    target_activity: str, node: obj.ProcessTree
) -> set[str]:

    activity_node = find_activity_node(target_activity, node)
    if activity_node is None:
        raise ValueError("Activity does not exists")
    return find_first_activities(
        find_first_activities_before_target_activity_recursive(activity_node)
    )


def find_activity_node(
    target_activity: str, node: obj.ProcessTree
) -> obj.ProcessTree | None:
    if not node.children:
        return None
    for child in node.children:
        if child.label == target_activity:
            return child
        if result := find_activity_node(target_activity, child):
            return result
    return None


def find_first_activities_before_target_activity_recursive(
    node: obj.ProcessTree,
) -> obj.ProcessTree:

    parent_operator = node.parent.operator
    if parent_operator is None:
        raise ValueError("Something is wrong here, please check")

    if (
        parent_operator == obj.Operator.SEQUENCE
        and node != node.parent.children[0]
    ):
        last_child = None
        for child in node.parent.children:
            if child == node:
                if last_child is not None:
                    return last_child
                raise ValueError("Do not arrive here, what happend")
            last_child = child
    return find_first_activities_before_target_activity_recursive(node.parent)


def find_first_activities(node: obj.ProcessTree) -> set[str]:
    if node.operator is None:
        return {node.label} if node.label else set()

    if node.operator in (obj.Operator.XOR, obj.Operator.PARALLEL):
        first_activities: set[str] = set()
        for child in node.children:
            first_activities = first_activities.union(
                find_first_activities(child)
            )
        return first_activities

    if (
        node.operator in (obj.Operator.SEQUENCE, obj.Operator.LOOP)
        and node.children
    ):
        return find_first_activities(node.children[0])

    return set()


def _get_loop_branches(
    node: obj.ProcessTree,
) -> tuple[set[str], list[obj.ProcessTree], obj.ProcessTree | None]:
    body = node.children[0]
    body_activities = trees.get_activities(body)
    redo_children = node.children[1:]

    exit_path = None
    if (
        node.parent is not None
        and node.parent.operator == obj.Operator.SEQUENCE
    ):
        loop_index = None
        for index, child in enumerate(node.parent.children):
            if child is node:
                loop_index = index
                break
        if loop_index is not None and loop_index + 1 < len(
            node.parent.children
        ):
            exit_path = node.parent.children[loop_index + 1]

    return body_activities, redo_children, exit_path


type BranchPredicate = t.Callable[[obj.ProcessTree, str], bool]


def _contains_target(node: obj.ProcessTree, target_activity: str) -> bool:
    return target_activity in trees.get_activities(node)


def _split_branches_under_xor(
    node: obj.ProcessTree,
    target_activity: str,
    holds_target: BranchPredicate,
) -> tuple[list[obj.ProcessTree], list[obj.ProcessTree]]:

    child_branches_with_target = []
    child_branches_without_target = []
    if node.operator == obj.Operator.LOOP:
        _, redo_children, exit_path = _get_loop_branches(node)

        body = node.children[0]
        target_in_body = holds_target(body, target_activity)

        for child in redo_children:
            if target_in_body or holds_target(child, target_activity):
                child_branches_with_target.append(child)
                child_branches_without_target.append(exit_path)

    for child in node.children:
        (
            current_child_branches_with_target,
            current_child_branches_without_target,
        ) = _split_branches_under_xor(child, target_activity, holds_target)
        child_branches_with_target.extend(current_child_branches_with_target)
        child_branches_without_target.extend(
            current_child_branches_without_target
        )
    return (
        child_branches_with_target,
        child_branches_without_target,
    )


def _split_branches(
    node: obj.ProcessTree,
    target_activity: str,
    holds_target: BranchPredicate,
) -> tuple[list[obj.ProcessTree], list[obj.ProcessTree]]:
    # ---------------------------------------------------------------
    # XOR: this is the branching point.
    # ---------------------------------------------------------------
    if node.operator == obj.Operator.XOR:
        branches_with_target = []
        branches_without_target = []

        child_branches_with_target = []
        child_branches_without_target = []
        for child in node.children:
            if holds_target(child, target_activity):
                branches_with_target.append(child)
                (
                    current_child_branches_with_target,
                    current_child_branches_without_target,
                ) = _split_branches_under_xor(
                    child, target_activity, holds_target
                )
                child_branches_with_target.extend(
                    current_child_branches_with_target
                )
                child_branches_without_target.extend(
                    current_child_branches_without_target
                )

            elif _contains_target(child, target_activity):
                (
                    current_child_branches_with_target,
                    current_child_branches_without_target,
                ) = _split_branches(child, target_activity, holds_target)
                child_branches_with_target.extend(
                    current_child_branches_with_target
                )
                child_branches_without_target.extend(
                    current_child_branches_without_target
                )

            elif not _contains_target(child, target_activity):
                branches_without_target.append(child)
            else:
                raise ValueError("Why are you here")

        if (
            len(branches_with_target + child_branches_with_target) > 0
            and len(branches_without_target + child_branches_without_target) > 0
        ):
            return (
                branches_with_target + child_branches_with_target,
                branches_without_target + child_branches_without_target,
            )
        return [], []

    # ---------------------------------------------------------------
    # LOOP
    # ---------------------------------------------------------------
    if node.operator == obj.Operator.LOOP:
        _, redo_children, exit_path = _get_loop_branches(node)

        # The body can itself contain an XOR/LOOP, potentially behind
        # one or more SEQUENCE nodes.
        body = node.children[0]
        # No nested branching point in the body.
        #
        # In this case the body behaves as a single branch.
        target_in_body = holds_target(body, target_activity)
        body_contains_target = _contains_target(body, target_activity)

        branches_with_target = []
        branches_without_target = []

        if body_contains_target and not target_in_body:
            (branches_with_target, branches_without_target) = _split_branches(
                body, target_activity, holds_target
            )

        child_branches_with_target = []
        child_branches_without_target = []

        for child in redo_children:
            if target_in_body or holds_target(child, target_activity):
                branches_with_target.append(child)
            elif _contains_target(child, target_activity):
                (
                    current_child_branches_with_target,
                    current_child_branches_without_target,
                ) = _split_branches(child, target_activity, holds_target)
                child_branches_with_target.extend(
                    current_child_branches_with_target
                )
                child_branches_without_target.extend(
                    current_child_branches_without_target
                )
            elif not _contains_target(child, target_activity):
                branches_without_target.append(child)
            else:
                raise ValueError("Why are you here")

        if exit_path is not None:
            if holds_target(exit_path, target_activity):
                branches_with_target.append(exit_path)
            elif not _contains_target(exit_path, target_activity):
                branches_without_target.append(exit_path)
            else:
                # Maybe remove should be exception
                raise ValueError("Why are you here")

        if (
            len(branches_with_target + child_branches_with_target) > 0
            and len(branches_without_target + child_branches_without_target) > 0
        ):
            return (
                branches_with_target + child_branches_with_target,
                branches_without_target + child_branches_without_target,
            )
        return [], []

    child_branches_with_target = []
    child_branches_without_target = []
    for child in node.children:
        (
            current_child_branches_with_target,
            current_child_branches_without_target,
        ) = _split_branches(child, target_activity, holds_target)
        child_branches_with_target.extend(current_child_branches_with_target)
        child_branches_without_target.extend(
            current_child_branches_without_target
        )
    return (
        child_branches_with_target,
        child_branches_without_target,
    )


#
# def _split_branches(
#     node: obj.ProcessTree,
#     target_activity: str,
#     holds_target: BranchPredicate,
# ) -> tuple[list[obj.ProcessTree], list[obj.ProcessTree]]:
#     if node.operator == obj.Operator.XOR:
#         branches_with_target = []
#         branches_without_target = []
#
#         for child in node.children:
#             if holds_target(child, target_activity):
#                 branches_with_target.append(child)
#             elif not _contains_target(child, target_activity):
#                 branches_without_target.append(child)
#
#         return branches_with_target, branches_without_target
#
#     if node.operator == obj.Operator.LOOP:
#         body, redo_children, exit_path = _get_loop_branches(node)
#
#         # The loop body itself may contain branching.
#         body_node = node.children[0]
#
#         if body_node.operator == obj.Operator.XOR:
#             return _split_branches(
#                 body_node,
#                 target_activity,
#                 holds_target,
#             )
#
#         # If the body contains the target unconditionally, every redo
#         # branch effectively contains the target.
#         body_activities = trees.get_activities(body_node)
#
#         target_in_body = target_activity in body_activities
#
#         branches_with_target = [
#             child
#             for child in redo_children
#             if target_in_body or holds_target(child, target_activity)
#         ]
#
#         branches_without_target = [
#             child
#             for child in redo_children
#             if not target_in_body
#             and not _contains_target(child, target_activity)
#         ]
#
#         return branches_with_target, branches_without_target
#
#     # Important: don't just give up at SEQUENCE/PARALLEL/etc.
#     # Search their descendants for a relevant XOR/LOOP.
#     for child in node.children:
#         with_target, without_target = _split_branches(
#             child,
#             target_activity,
#             holds_target,
#         )
#
#         if with_target or without_target:
#             return with_target, without_target
#
#     return [], []
#

# def _split_branches(
#     node: obj.ProcessTree,
#     target_activity: str,
#     holds_target: BranchPredicate,
# ) -> tuple[list[obj.ProcessTree], list[obj.ProcessTree]]:
#     if node.operator == obj.Operator.XOR:
#         children = node.children
#         body_activities: set[str] = set()
#         exit_path = None
#     elif node.operator == obj.Operator.LOOP:
#         body_activities, children, exit_path = _get_loop_branches(node)
#     else:
#         return [], []
#
#     # The body runs on every redo branch, so its activities are inevitable.
#     target_in_body = target_activity in body_activities
#     branches_with_target = [
#         child
#         for child in children
#         if target_in_body or holds_target(child, target_activity)
#     ]
#     branches_without_target = [
#         child
#         for child in children
#         if not target_in_body and not _contains_target(child, target_activity)
#     ]
#
#     # The body does not run on the exit path.
#     # if exit_path is not None:
#     #     if holds_target(exit_path, target_activity):
#     #         branches_with_target.append(exit_path)
#     #     elif not _contains_target(exit_path, target_activity):
#     #         branches_without_target.append(exit_path)
#
#     return branches_with_target, branches_without_target
#


def _locate_branch_activities(
    node: obj.ProcessTree,
    target_activity: str,
    holds_target: BranchPredicate,
    *,
    report_branches_without_target: bool,
    driver: bool,
) -> list[str]:
    activities: list[str] = []

    branches_with_target, branches_without_target = _split_branches(
        node, target_activity, holds_target
    )

    if branches_with_target and branches_without_target:
        reported = (
            branches_without_target
            if report_branches_without_target
            else branches_with_target
        )
        for branch in reported:
            activities.extend(sorted(find_first_activities(branch)))
    else:
        if (
            is_target_guaranteed(node, target_activity)
            and not report_branches_without_target
            and driver
        ):
            activities.extend(
                sorted(
                    find_first_activities_before_target_activity(
                        target_activity, node
                    )
                )
            )

    # for child in node.children:
    #     activities.extend(
    #         _locate_branch_activities(
    #             child,
    #             target_activity,
    #             holds_target,
    #             report_branches_without_target=report_branches_without_target,
    #         )
    #     )

    return activities


def locate_bypass_branch_activities(
    node: obj.ProcessTree, target_activity: str, driver: bool
) -> list[str]:
    """On a driver tree the activities that trigger the bypass; on a driven
    tree the transitions to block unless the target is bypassed."""
    return _locate_branch_activities(
        node,
        target_activity,
        is_target_guaranteed,
        # _contains_target,
        report_branches_without_target=True,
        driver=driver,
    )


def is_target_guaranteed(node: obj.ProcessTree, target_activity: str) -> bool:
    """Whether the sub-tree at *node* cannot be walked without the target."""
    if node.operator is None:
        return bool(node.label == target_activity)

    if node.operator in (obj.Operator.SEQUENCE, obj.Operator.PARALLEL):
        return any(
            is_target_guaranteed(child, target_activity)
            for child in node.children
        )

    if node.operator == obj.Operator.XOR:
        if not node.children:
            return False
        return all(
            is_target_guaranteed(child, target_activity)
            for child in node.children
        )

    if node.operator == obj.Operator.LOOP and node.children:
        # ``children[0]`` is the loop body, which every iteration runs.
        return is_target_guaranteed(node.children[0], target_activity)

    return False


def locate_committed_branch_activities(
    node: obj.ProcessTree, target_activity: str, driver: bool
) -> list[str]:
    """The mirror of :func:`locate_bypass_branch_activities`, over the
    branches where the target is guaranteed to execute."""
    return _locate_branch_activities(
        node,
        target_activity,
        is_target_guaranteed,
        report_branches_without_target=False,
        driver=driver,
    )


def discover_coordination_layer(
    driver_tree: obj.ProcessTree,
    driven_tree: obj.ProcessTree,
    driver: str,
    driven: str,
    scopes: activity_scope.ActivityScopes,
) -> list[synchronization.SynchronizationPlan]:
    driver_activities = trees.get_activities(driver_tree)
    driven_activities = trees.get_activities(driven_tree)
    common_activities = driver_activities.intersection(driven_activities) - {
        None
    }

    if not common_activities:
        return []

    coordination_plan = []

    for target_activity in sorted(common_activities):
        if scopes.leading_type_of(target_activity) != driver:
            continue
        # The same traversal yields the driver's triggers and the driven
        # side's restrictions; only the tree it walks differs.
        bypass_triggers = list(
            dict.fromkeys(
                locate_bypass_branch_activities(
                    driver_tree, target_activity, driver=True
                )
            )
        )
        bypass_restrictions = list(
            dict.fromkeys(
                locate_bypass_branch_activities(
                    driven_tree, target_activity, driver=False
                )
            )
        )

        # The mirror of those: rules for the path that commits to it.
        target_triggers = list(
            dict.fromkeys(
                locate_committed_branch_activities(
                    driver_tree, target_activity, driver=True
                )
            )
        )
        target_restrictions = list(
            dict.fromkeys(
                locate_committed_branch_activities(
                    driven_tree, target_activity, driver=False
                )
            )
        )

        if (bypass_triggers and bypass_restrictions) or (
            target_triggers and target_restrictions
        ):
            coordination_plan.append(
                synchronization.SynchronizationPlan(
                    driver=driver,
                    driven=driven,
                    activity=target_activity,
                    gates=(
                        synchronization.SynchronizationGate(
                            place=f"P_bypass_{target_activity}",
                            driver_produces=tuple(sorted(bypass_triggers)),
                            driven_consumes=tuple(sorted(bypass_restrictions)),
                            driven_produces=(),
                        ),
                        synchronization.SynchronizationGate(
                            place=f"P_take_{target_activity}",
                            driver_produces=tuple(sorted(target_triggers)),
                            driven_consumes=tuple(sorted(target_restrictions)),
                            driven_produces=(),
                        ),
                    ),
                )
            )

    return coordination_plan


def _find_activity_node(
    node: obj.ProcessTree, activity: str
) -> obj.ProcessTree | None:
    if node.operator is None and node.label == activity:
        return node
    for child in node.children:
        result = _find_activity_node(child, activity)
        if result is not None:
            return result
    return None


def _has_preceding_synchronization_gate(node: obj.ProcessTree) -> bool:
    parent = node.parent
    if parent is None or parent.operator != obj.Operator.SEQUENCE:
        return False
    first = parent.children[0]
    return first.operator is None and synchronization.is_gate(first.label)


def ensure_pre_activity_synchronization_gate(
    tree: obj.ProcessTree, activity: str, count: int
) -> tuple[str | None, int]:
    activity_node = _find_activity_node(tree, activity)
    if activity_node is None:
        return None, count

    if _has_preceding_synchronization_gate(activity_node):
        return activity_node.parent.children[0].label, count

    synchronize_node(activity_node, count)
    return synchronization.gate_label(count), count + 1


def find_loop_containing_activity(
    tree: obj.ProcessTree, activity: str
) -> obj.ProcessTree | None:
    activity_node = _find_activity_node(tree, activity)
    if activity_node is None:
        return None
    current = activity_node.parent
    while current is not None:
        if current.operator == obj.Operator.LOOP:
            return current
        current = current.parent
    return None


def ensure_looper_entry_gate(
    loop_node: obj.ProcessTree, activity: str, count: int
) -> tuple[str | None, int]:
    body = loop_node.children[0]
    body_has = activity in trees.get_activities(body)

    if body_has:
        if body.operator == obj.Operator.SEQUENCE and synchronization.is_gate(
            body.children[0].label
        ):
            return body.children[0].label, count
        synchronize_node(body, count)
        return synchronization.gate_label(count), count + 1

    for child in loop_node.children[1:]:
        if (
            child.operator == obj.Operator.SEQUENCE
            and synchronization.is_gate(child.children[0].label)
            and activity in trees.get_activities(child.children[1])
        ):
            return child.children[0].label, count

    return None, count


def find_looper_exit_gate(
    loop_node: obj.ProcessTree,
) -> str | None:
    # After add_synchronization_auxiliary_nodes the loop is wrapped as
    # ``Seq(LOOP, sync_gate_exit)``.
    parent = loop_node.parent
    if (
        parent is not None
        and parent.operator == obj.Operator.SEQUENCE
        and len(parent.children) >= 2
        and parent.children[0] is loop_node
    ):
        exit_gate = parent.children[1]
        if exit_gate.operator is None and synchronization.is_gate(
            exit_gate.label
        ):
            return t.cast(str, exit_gate.label)
    return None


def find_skip_gates(tree: obj.ProcessTree, activity: str) -> list[str]:
    gates: list[str] = []

    if tree.operator == obj.Operator.XOR:
        branches_with = [
            child
            for child in tree.children
            if activity in trees.get_activities(child)
        ]
        branches_without = [
            child
            for child in tree.children
            if activity not in trees.get_activities(child)
        ]
        if branches_with and branches_without:
            for skip in branches_without:
                if (
                    skip.operator == obj.Operator.SEQUENCE
                    and synchronization.is_gate(skip.children[0].label)
                ):
                    gates.append(t.cast(str, skip.children[0].label))

        for child in branches_with:
            gates.extend(find_skip_gates(child, activity))

        return gates

    for child in tree.children:
        gates.extend(find_skip_gates(child, activity))
    return gates


def discover_loop_coordination(
    leader_tree: obj.ProcessTree,
    looper_tree: obj.ProcessTree,
    leader_object_type: str,
    looper_object_type: str,
    activity: str,
    count: int,
    plans: list[synchronization.SynchronizationPlan],
) -> tuple[
    list[synchronization.SynchronizationPlan] | None,
    int,
    types.LoopExit | None,
]:
    """The plan covers *P_enter_loop*; the exit is what
    :func:`raocps.discovery.ocpn._apply_loop_exits` needs later to give the
    leader's net its *P_exit_loop*.  Both are ``None`` when the pattern does
    not apply."""
    pre_gate, count = ensure_pre_activity_synchronization_gate(
        leader_tree, activity, count
    )
    if pre_gate is None:
        return None, count, None

    loop_node = find_loop_containing_activity(looper_tree, activity)
    if loop_node is None:
        return None, count, None

    entry_gate, count = ensure_looper_entry_gate(loop_node, activity, count)

    exit_gate = find_looper_exit_gate(loop_node)
    if exit_gate is None:
        return None, count, None

    skip_gates = find_skip_gates(leader_tree, activity)

    # Redo branches re-enter the loop; they test the coordination place
    # (input arc) and return the driven token (output arc) when firing.
    redo_labels = sorted(
        {
            first
            for redo_loop in loop_node.children[1:]
            for first in find_first_activities(redo_loop)
        }
    )

    # P_enter_loop coordination place — the leader's pre-synchronization gate
    # deposits related looper OIDs; the looper's entry gate consumes.
    bypass_triggers = list(
        dict.fromkeys(
            locate_bypass_branch_activities(looper_tree, activity, driver=True)
        )
    )
    plan = [
        synchronization.SynchronizationPlan(
            driver=leader_object_type,
            driven=looper_object_type,
            activity=activity,
            gates=(
                synchronization.SynchronizationGate(
                    place=f"P_enter_loop_{activity}_{leader_object_type}",
                    driver_produces=(pre_gate,),
                    driven_consumes=tuple(
                        sorted(set(filter(None, [entry_gate, *redo_labels])))
                    ),
                    driven_produces=tuple(redo_labels),
                ),
            ),
        ),
    ]

    extra_exit_gates = []
    for xor_plan in plans:
        for gate in xor_plan.gates:
            if exit_gate in gate.driven_consumes:
                for new_exit_gate in gate.driven_consumes:
                    if new_exit_gate != exit_gate:
                        extra_exit_gates.append(new_exit_gate)
    bypass_triggers = list(
        dict.fromkeys(
            locate_bypass_branch_activities(looper_tree, activity, driver=True)
        )
    )
    loop_exit = types.LoopExit(
        leader_object_type=leader_object_type,
        looper_object_type=looper_object_type,
        activity=activity,
        # Put on the leader's net directly, reusing the looper's label so
        # that both nets share the transition.
        exit_gate_leader=[exit_gate, *bypass_triggers, *extra_exit_gates],
        skip_gates=tuple(skip_gates),
        exit_place=f"P_exit_loop_{activity}_{looper_object_type}",
    )

    return plan, count, loop_exit


def tree_divergence_convergence(
    process_trees: dict[str, obj.ProcessTree],
    patterns: InteractionPatterns,
) -> dict[str, tuple[str | None, set[str]]]:
    tree_structure: dict[str, tuple[str | None, set[str]]] = {}

    for object_type, tree in process_trees.items():
        subtree = traverse_tree_for_synchronization(tree, patterns)
        logger.debug(
            "Object type %s — divergent: %s, convergent: %s,"
            " related: %s, deficient: %s, labels: %s",
            object_type,
            subtree.divergent,
            subtree.convergent,
            subtree.related,
            subtree.deficient,
            subtree.labels,
        )
        if not subtree.undistorted:
            # NOTE: we might need to return every subtree in which the
            # object was undistorted, not just the first.
            tree_structure[object_type] = None, set()
        else:
            tree_structure[object_type] = (
                sorted(subtree.undistorted)[0],
                subtree.related,
            )

    return tree_structure


def traverse_tree_for_synchronization(
    tree: obj.ProcessTree,
    patterns: InteractionPatterns,
) -> SubtreeTypes:
    if tree.operator is None and tree.label is not None:
        return SubtreeTypes(
            divergent=patterns.divergent[tree.label],
            convergent=patterns.convergent[tree.label],
            related=patterns.related[tree.label],
            deficient=patterns.deficient[tree.label],
            labels={tree.label},
        )

    combined = SubtreeTypes.empty()
    for child in tree.children:
        combined = combined.union(
            traverse_tree_for_synchronization(child, patterns)
        )
    return combined


def get_interaction_patterns(
    relations: pd.DataFrame,
) -> InteractionPatterns:

    activities: list[str] = relations["ocel:activity"].unique().tolist()
    object_types: list[str] = relations["ocel:type"].unique().tolist()

    # ``first`` rather than a lookup: event ids and object ids both repeat.
    activity_by_event = relations.groupby("ocel:eid")["ocel:activity"].first()
    type_by_object_id = relations.groupby("ocel:oid")["ocel:type"].first()

    objects_by_event = relations.groupby("ocel:eid")["ocel:oid"].apply(
        lambda object_ids: tuple(sorted(set(object_ids)))
    )

    identifiers = pd.DataFrame(
        {
            "activity": activity_by_event.loc[objects_by_event.index].values,
            "all": objects_by_event,
        },
        index=objects_by_event.index,
    )

    for object_type in object_types:
        # A set, not the ``Index``: this is tested once per object per event.
        object_ids_of_type = set(
            type_by_object_id[type_by_object_id == object_type].index
        )
        identifiers[object_type] = identifiers["all"].apply(
            lambda object_ids, allowed_ids=object_ids_of_type: tuple(
                object_id
                for object_id in object_ids
                if object_id in allowed_ids
            )
        )

    convergent: ObjectTypesByActivity = {
        activity: set() for activity in activities
    }
    divergent: ObjectTypesByActivity = {
        activity: set() for activity in activities
    }
    deficient: ObjectTypesByActivity = {
        activity: set() for activity in activities
    }
    related: ObjectTypesByActivity = {
        activity: set(object_types) for activity in activities
    }

    # Phase 1: deficient and related.

    type_event_counts = relations.groupby(["ocel:activity", "ocel:type"])[
        "ocel:eid"
    ].nunique()
    total = relations.groupby("ocel:activity")["ocel:eid"].nunique()

    for activity in activities:
        for object_type in object_types:
            count = type_event_counts.get((activity, object_type), 0)
            if count == 0:
                related[activity].discard(object_type)
            elif count < total[activity]:
                deficient[activity].add(object_type)

    # Phase 2: convergent and divergent.

    for object_type in object_types:
        type_events = identifiers[identifiers[object_type].apply(len) > 0]

        for grouped_activity, activity_group in type_events.groupby("activity"):
            activity_name = str(grouped_activity)

            # Convergent: one event holds several objects of this type.
            if activity_group[object_type].apply(len).max() > 1:
                convergent[activity_name].add(object_type)

            # Divergent: one object set spans several distinct event scopes.
            counts = activity_group.groupby(object_type)["all"].nunique()
            if counts.max() > 1:
                divergent[activity_name].add(object_type)

    return InteractionPatterns(
        divergent=divergent,
        convergent=convergent,
        related=related,
        deficient=deficient,
    )
