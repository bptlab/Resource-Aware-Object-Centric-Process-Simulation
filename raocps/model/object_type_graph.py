import collections
import logging

from raocps.model import activity_scope

logger = logging.getLogger(__name__)

#: A chain of object types, e.g. ``("order", "item", "package")``, as
#: :func:`compute_execution_paths` builds them.
type TypePath = tuple[str, ...]


class Node:
    def __init__(self, name: str):
        self.name = name
        self.outgoing_edges: list[DirectedEdge] = []
        self.incoming_edges: list[DirectedEdge] = []


class DirectedEdge:
    def __init__(self, source: Node, target: Node):
        self.source = source
        self.target = target
        source.outgoing_edges.append(self)
        target.incoming_edges.append(self)


class Graph:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.edges: list[DirectedEdge] = []

    def add_nodes_by_name(self, node_names: list[str]) -> None:
        self.nodes.extend([Node(name) for name in node_names])


class ObjectTypeGraph:
    def __init__(self, object_types: list[str]):
        self.object_types = object_types
        self.graph = Graph()
        self.graph.add_nodes_by_name(object_types)

    def add_edge_by_names(self, source: str, target: str) -> None:
        source_node = next(
            node for node in self.graph.nodes if node.name == source
        )
        target_node = next(
            node for node in self.graph.nodes if node.name == target
        )
        self.graph.edges.append(DirectedEdge(source_node, target_node))

    def get_neighbors(self, node_name: str) -> list[str]:
        return sorted(
            {
                edge.target.name
                for edge in self.graph.edges
                if edge.source.name == node_name
            }
            | {
                edge.source.name
                for edge in self.graph.edges
                if edge.target.name == node_name
            }
        )

    def diameter(self) -> int:
        if len(self.object_types) <= 1:
            return 0

        adjacency: dict[str, list[str]] = {
            node.name: [] for node in self.graph.nodes
        }
        for edge in self.graph.edges:
            adjacency[edge.source.name].append(edge.target.name)
            adjacency[edge.target.name].append(edge.source.name)

        max_distance = 0
        disconnected = False
        for source in self.object_types:
            visited: dict[str, int] = {source: 0}
            queue = collections.deque([source])
            while queue:
                current = queue.popleft()
                for neighbor in adjacency[current]:
                    if neighbor not in visited:
                        visited[neighbor] = visited[current] + 1
                        queue.append(neighbor)
            for target in self.object_types:
                if target == source:
                    continue
                if target in visited:
                    max_distance = max(max_distance, visited[target])
                else:
                    disconnected = True

        if disconnected:
            fallback = len(self.object_types) - 1
            logger.warning(
                "Object type graph is disconnected,"
                " falling back to a diameter of %d",
                fallback,
            )
            return fallback

        return max_distance


def build_object_type_graph(
    object_types: list[str],
    known_types: activity_scope.ActivityScopes,
) -> ObjectTypeGraph:
    graph = ObjectTypeGraph(object_types)
    object_types_set = set(object_types)
    activity_object_types = known_types.allowed_types_by_activity

    otg_edges: dict[str, set[str]] = {}
    for activity, leading in known_types.leading_type_by_activity.items():
        if activity not in activity_object_types:
            continue
        if leading not in object_types_set:
            continue
        other_types = [
            object_type
            for object_type in activity_object_types[activity]
            if object_type != leading and object_type in object_types_set
        ]
        if leading not in otg_edges:
            otg_edges[leading] = set()
        otg_edges[leading].update(other_types)

    for leading_type, related_types in otg_edges.items():
        for other_type in sorted(related_types):
            graph.add_edge_by_names(leading_type, other_type)

    return graph


def compute_execution_paths(
    object_types: list[str],
    graph: ObjectTypeGraph,
    evaluation_depth: int,
) -> dict[str, dict[int, list[TypePath]]]:
    paths_by_object_type: dict[str, dict[int, list[TypePath]]] = {
        object_type: {} for object_type in object_types
    }

    for object_type in object_types:
        current_depth = 0
        paths: list[TypePath] = [(object_type,)]

        while current_depth <= evaluation_depth:
            paths_by_object_type[object_type][current_depth] = paths[:]
            last_paths = paths[:]
            paths = []

            for path in last_paths:
                last_object_type = path[-1]
                next_types = graph.get_neighbors(last_object_type)
                for next_object_type in next_types:
                    paths.append((*path, next_object_type))

            current_depth += 1

    return paths_by_object_type
