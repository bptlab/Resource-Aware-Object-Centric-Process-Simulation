import itertools
import typing as t

import pandas as pd
import pm4py
from pm4py.objects.process_tree import obj


def normalize_tree(node: obj.ProcessTree) -> obj.ProcessTree:
    node.children = [normalize_tree(child) for child in node.children]

    if node.operator in {
        obj.Operator.SEQUENCE,
        obj.Operator.PARALLEL,
    }:
        flattened = []
        for child in node.children:
            if child.operator == node.operator:
                flattened.extend(child.children)
            else:
                flattened.append(child)
        node.children = flattened
        for child in node.children:
            child.parent = node

    return node


def flatten_parallel(
    node: obj.ProcessTree,
) -> tuple[list[obj.ProcessTree], set[obj.ProcessTree]]:
    branches = []
    consumed = set()

    if node.operator == obj.Operator.PARALLEL:
        for child in node.children:
            if child.operator == obj.Operator.PARALLEL:
                sub_branches, sub_consumed = flatten_parallel(child)
                branches.extend(sub_branches)
                consumed.add(child)
                consumed.update(sub_consumed)
            else:
                branches.append(child)
    else:
        branches.append(node)

    return branches, consumed


def get_activities(node: obj.ProcessTree) -> set[str]:
    activities = set()
    if node.operator is None and node.label:
        activities.add(node.label)
    for child in node.children:
        activities.update(get_activities(child))
    return activities


def contains_loop(node: obj.ProcessTree) -> bool:
    if node.operator == obj.Operator.LOOP:
        return True
    return any(contains_loop(child) for child in node.children)


def contains_nested_loop(node: obj.ProcessTree) -> bool:
    """Whether any loop node has a loop among its descendants."""
    if node.operator == obj.Operator.LOOP and any(
        contains_loop(child) for child in node.children
    ):
        return True
    return any(contains_nested_loop(child) for child in node.children)


def mine_tree_for_pair(
    log: pd.DataFrame,
    branch1: obj.ProcessTree,
    branch2: obj.ProcessTree,
) -> obj.ProcessTree | None:
    acts1 = get_activities(branch1)
    acts2 = get_activities(branch2)
    allowed = acts1.union(acts2)

    filtered_log = log[log["concept:name"].isin(allowed)]

    if filtered_log.empty:
        return None

    return pm4py.algo.discovery.inductive.algorithm.apply(filtered_log)


def process_parallel_node(
    node: obj.ProcessTree,
    log: pd.DataFrame,
) -> tuple[
    list[tuple[obj.ProcessTree, obj.ProcessTree, obj.ProcessTree]],
    set[obj.ProcessTree],
]:
    branches, consumed = flatten_parallel(node)

    if len(branches) < 2:
        return [], consumed

    pairs = list(itertools.combinations(branches, 2))
    mined_trees = []

    for first_branch, second_branch in pairs:
        tree = mine_tree_for_pair(log, first_branch, second_branch)
        if tree is not None:
            mined_trees.append((first_branch, second_branch, tree))

    return mined_trees, consumed


def traverse_and_process_tree(
    node: obj.ProcessTree,
    log: pd.DataFrame,
    results: dict[obj.ProcessTree, list[t.Any]],
    skipped: set[obj.ProcessTree] | None = None,
) -> None:
    if skipped is None:
        skipped = set()

    if node in skipped:
        return

    if node.operator == obj.Operator.PARALLEL:
        new_trees, consumed = process_parallel_node(node, log)
        results[node] = new_trees
        skipped.update(consumed)

    for child in node.children:
        traverse_and_process_tree(child, log, results, skipped)


def mine_pairwise_parallel_trees(
    process_tree: obj.ProcessTree,
    log: pd.DataFrame,
) -> dict[obj.ProcessTree, list[t.Any]]:
    results: dict[obj.ProcessTree, list[t.Any]] = {}
    traverse_and_process_tree(process_tree, log, results)
    return results


def make_operator(
    operator: obj.Operator,
    children: list[obj.ProcessTree],
    parent: obj.ProcessTree | None,
) -> obj.ProcessTree:
    node = obj.ProcessTree()
    node.operator = operator
    node.label = None
    node.children = children
    node.parent = parent

    for child in children:
        child.parent = node

    return node


def make_activity(
    label: str | None,
    parent: obj.ProcessTree | None,
) -> obj.ProcessTree:
    node = obj.ProcessTree()
    node.label = label
    node.parent = parent

    return node


def build_tree_from_dependencies(
    dependencies: dict[t.Any, list[t.Any]],
    original_parent: obj.ProcessTree | None,
) -> obj.ProcessTree | None:
    if not dependencies:
        return None

    all_children = set()
    all_nodes = set()

    for parent, children in dependencies.items():
        all_nodes.add(parent)
        all_nodes.update(children)
        all_children.update(children)

    roots = sorted(all_nodes - all_children, key=str)

    if not roots:
        raise ValueError("No root node found, the dependencies form a cycle")

    if len(roots) > 1:
        return make_operator(
            obj.Operator.PARALLEL,
            [_build_subtree(root, dependencies) for root in roots],
            original_parent,
        )

    return _build_subtree(roots[0], dependencies)


def _build_subtree(
    node_label: t.Any, dependencies: dict[t.Any, list[t.Any]]
) -> t.Any:
    current = node_label

    children = dependencies.get(node_label, [])

    if not children:
        return current

    child_trees = [_build_subtree(child, dependencies) for child in children]

    child_trees = remove_contained_trees(child_trees)

    if len(child_trees) > 1:
        child_structure = make_operator(
            obj.Operator.PARALLEL, child_trees, current
        )
    else:
        child_structure = child_trees[0]

    return make_operator(
        obj.Operator.SEQUENCE, [current, child_structure], current.parent
    )


def is_subtree(
    first_tree: obj.ProcessTree, second_tree: obj.ProcessTree
) -> bool:
    if first_tree == second_tree:
        return True
    return any(is_subtree(first_tree, child) for child in second_tree.children)


def remove_contained_trees(trees: list[t.Any]) -> list[t.Any]:
    return [
        first_tree
        for index, first_tree in enumerate(trees)
        if not any(
            index != other_index and is_subtree(first_tree, second_tree)
            for other_index, second_tree in enumerate(trees)
        )
    ]


def contains_key_or_value(mapping: dict[t.Any, t.Any], item: t.Any) -> bool:
    return item in mapping or any(item in values for values in mapping.values())


def replace(
    node: obj.ProcessTree, pairwise_trees: dict[t.Any, t.Any]
) -> obj.ProcessTree:
    if node in pairwise_trees:
        parent = node.parent
        parallel_dependencies = check_for_sequence(pairwise_trees[node])
        untouched_childrens = [
            child
            for child in node.children
            if not contains_key_or_value(parallel_dependencies, child)
        ]
        updated_node = build_tree_from_dependencies(
            parallel_dependencies, parent
        )
        if updated_node is not None:
            node = updated_node
            if untouched_childrens:
                if node.operator == obj.Operator.PARALLEL:
                    node.children.extend(untouched_childrens)
                else:
                    untouched_childrens.append(node)
                    node = make_operator(
                        obj.Operator.PARALLEL, untouched_childrens, parent
                    )

    node.children = [replace(child, pairwise_trees) for child in node.children]
    for child in node.children:
        child.parent = node

    return node


def check_for_sequence(
    pairwise_trees_branch_list: list[t.Any],
) -> dict[t.Any, list[t.Any]]:
    parallel_dependencies: dict[t.Any, list[t.Any]] = {}
    for first_branch, second_branch, tree in pairwise_trees_branch_list:
        if (
            len(tree.children) == 2
            and any(child == first_branch for child in tree.children)
            and any(child == second_branch for child in tree.children)
            and tree.operator == obj.Operator.SEQUENCE
        ):
            if tree.children[0] in parallel_dependencies:
                parallel_dependencies[tree.children[0]].append(tree.children[1])
            else:
                parallel_dependencies[tree.children[0]] = [tree.children[1]]
    return parallel_dependencies


def is_silent_transition(node: obj.ProcessTree) -> bool:
    return node.operator is None and node.label is None


def simplify_redundant_xor_tau(
    node: obj.ProcessTree | None,
) -> obj.ProcessTree:
    if node is None:
        raise ValueError("node must not be None")
    if node.operator is None:
        return node

    new_children = []
    for child in node.children:
        simplified_child = simplify_redundant_xor_tau(child)
        new_children.append(simplified_child)

    node.children = new_children

    if node.operator == obj.Operator.XOR and len(node.children) == 2:
        left, right = node.children

        if is_silent_transition(left):
            other_child = right
        elif is_silent_transition(right):
            other_child = left
        else:
            return node

        if (
            other_child.operator == obj.Operator.PARALLEL
            or other_child.operator == obj.Operator.SEQUENCE
        ):
            valid = True

            for child in other_child.children:
                if (
                    child.operator != obj.Operator.XOR
                    or len(child.children) != 2
                    or not any(
                        is_silent_transition(grandchild)
                        for grandchild in child.children
                    )
                ):
                    valid = False
                    break

            if valid:
                other_child.parent = node.parent
                return other_child

    return node


def simplify_redundant_loop_tau(
    node: obj.ProcessTree | None,
) -> obj.ProcessTree:
    if node is None:
        raise ValueError("node must not be None")
    if node.operator is None:
        return node

    new_children = []
    for child in node.children:
        simplified_child = simplify_redundant_loop_tau(child)
        new_children.append(simplified_child)

    node.children = new_children

    if node.operator == obj.Operator.LOOP and len(node.children) == 2:
        first_child, second_child = node.children

        if (
            first_child.operator == obj.Operator.LOOP
            and is_silent_transition(second_child)
            and is_silent_transition(first_child.children[1])
        ):
            first_child.parent = node.parent
            return first_child

    return node


def remove_sequence_from_inner_loop(
    node: obj.ProcessTree | None,
) -> obj.ProcessTree:
    if node is None:
        raise ValueError("node must not be None")
    if node.operator is None:
        return node

    new_children = []
    for child in node.children:
        simplified_child = remove_sequence_from_inner_loop(child)
        new_children.append(simplified_child)

    node.children = new_children

    if node.operator == obj.Operator.LOOP and len(node.children) == 2:
        first_child, _second_child = node.children

        if first_child.operator == obj.Operator.SEQUENCE:
            first_child.operator = obj.Operator.PARALLEL

    return node


def parallel_in_loop_to_parallel_loops(
    node: obj.ProcessTree | None,
) -> obj.ProcessTree:
    if node is None:
        raise ValueError("node must not be None")
    if node.operator is None:
        return node

    new_children = []
    for child in node.children:
        simplified_child = parallel_in_loop_to_parallel_loops(child)
        new_children.append(simplified_child)

    node.children = new_children

    if node.operator == obj.Operator.LOOP and len(node.children) == 2:
        first_child, second_child = node.children

        if (
            first_child.operator == obj.Operator.PARALLEL
            and is_silent_transition(second_child)
        ):
            loops = []
            for child in first_child.children:
                loop = make_operator(
                    obj.Operator.LOOP,
                    [child, make_activity(None, first_child)],
                    first_child,
                )
                loops.append(loop)
            first_child.children = loops
            first_child.parent = node.parent
            return first_child

    return node


def xors_out_of_loops(
    node: obj.ProcessTree | None,
) -> obj.ProcessTree:
    if node is None:
        raise ValueError("node must not be None")
    if node.operator is None:
        return node

    new_children = []
    for child in node.children:
        simplified_child = xors_out_of_loops(child)
        new_children.append(simplified_child)

    node.children = new_children

    if node.operator == obj.Operator.LOOP and len(node.children) == 2:
        first_child, second_child = node.children

        if (
            first_child.operator == obj.Operator.XOR
            and is_silent_transition(second_child)
            and len(first_child.children) == 2
            and is_silent_transition(first_child.children[0])
        ):
            node.operator = obj.Operator.XOR
            first_child.operator = obj.Operator.LOOP
            first_child.children = [
                first_child.children[1],
                first_child.children[0],
            ]

        if (
            first_child.operator == obj.Operator.XOR
            and is_silent_transition(second_child)
            and len(first_child.children) == 2
            and is_silent_transition(first_child.children[1])
        ):
            node.operator = obj.Operator.XOR
            first_child.operator = obj.Operator.LOOP

    return node
