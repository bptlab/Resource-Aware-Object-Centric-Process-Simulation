import dataclasses
import json
import logging
import pathlib
import typing as t

import pandas as pd

from raocps.core import artifacts
from raocps.discovery import training
from raocps.model import activity_scope, distributions
from raocps.visualization import render

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class GraphNode:
    id: str
    object_type: str
    arrival_time: float
    attributes: dict[str, t.Any]


@dataclasses.dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str


@dataclasses.dataclass(frozen=True)
class ObjectGraph:
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    object_types: list[str]
    object_type_counts: dict[str, int]

    def connected_components(self) -> int:
        adjacent: dict[str, list[str]] = {node.id: [] for node in self.nodes}
        for edge in self.edges:
            adjacent[edge.source].append(edge.target)
            adjacent[edge.target].append(edge.source)

        seen: set[str] = set()
        components = 0
        for node in self.nodes:
            if node.id in seen:
                continue
            components += 1
            stack = [node.id]
            seen.add(node.id)
            while stack:
                for neighbour in adjacent[stack.pop()]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)
        return components


def _build_graph_data(project: artifacts.Project) -> ObjectGraph:
    generated = project.load(artifacts.DataFile.GENERATED_OBJECTS)

    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    object_type_counts: dict[str, int] = {}
    node_map: dict[str, int] = {}

    for generated_object in generated:
        object_id = generated_object["object_id"]
        object_type = generated_object["object_type"]
        nodes.append(
            GraphNode(
                id=object_id,
                object_type=object_type,
                arrival_time=generated_object.get("arrival_time", 0),
                attributes=generated_object.get("attributes", {}),
            )
        )
        node_map[object_id] = len(nodes) - 1
        object_type_counts[object_type] = (
            object_type_counts.get(object_type, 0) + 1
        )

    seen_edges: set[tuple[str, str]] = set()
    for generated_object in generated:
        source_object_id = generated_object["object_id"]
        for targets in generated_object.get("related_objects", {}).values():
            for target in targets:
                target_object_id = target["object_id"]
                if target_object_id in node_map:
                    key = tuple(sorted((source_object_id, target_object_id)))
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append(
                            GraphEdge(
                                source=source_object_id, target=target_object_id
                            )
                        )

    return ObjectGraph(
        nodes=nodes,
        edges=edges,
        object_types=[
            object_type
            for object_type, _ in sorted(
                object_type_counts.items(), key=lambda entry: -entry[1]
            )
        ],
        object_type_counts=object_type_counts,
    )


def _object_model_to_graph(
    object_model: distributions.ObjectModel,
    object_types: list[str],
) -> ObjectGraph:
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    object_type_counts: dict[str, int] = {}
    node_map: dict[str, int] = {}

    for object_type in object_types:
        for object_id in object_model.get(object_type, {}):
            nodes.append(
                GraphNode(
                    id=object_id,
                    object_type=object_type,
                    arrival_time=0,
                    attributes={},
                )
            )
            node_map[object_id] = len(nodes) - 1
            object_type_counts[object_type] = (
                object_type_counts.get(object_type, 0) + 1
            )

    seen_edges: set[tuple[str, str]] = set()
    for object_type in object_types:
        for object_id, rels in object_model.get(object_type, {}).items():
            for _related_object_type, related_object_ids in rels.items():
                for related_object_id in related_object_ids:
                    if related_object_id in node_map:
                        key: tuple[str, str] = (
                            (object_id, related_object_id)
                            if object_id <= related_object_id
                            else (related_object_id, object_id)
                        )
                        if key not in seen_edges:
                            seen_edges.add(key)
                            edges.append(
                                GraphEdge(
                                    source=object_id, target=related_object_id
                                )
                            )

    return ObjectGraph(
        nodes=nodes,
        edges=edges,
        object_types=sorted(object_types),
        object_type_counts=object_type_counts,
    )


def _render_object_graph(
    project: artifacts.Project,
    graph: ObjectGraph,
    title_label: str,
    output_datafile: artifacts.DataFile,
) -> pathlib.Path:
    return render.render(
        "object-graph.html",
        project.path(output_datafile),
        project_name=f"{title_label} &mdash; {project.directory}",
        nodes_json=json.dumps(
            [dataclasses.asdict(node) for node in graph.nodes]
        ),
        edges_json=json.dumps(
            [dataclasses.asdict(edge) for edge in graph.edges]
        ),
        object_types_json=json.dumps(graph.object_types),
        object_type_counts_json=json.dumps(graph.object_type_counts),
        node_count=str(len(graph.nodes)),
        edge_count=str(len(graph.edges)),
        component_count=str(graph.connected_components()),
    )


MAX_GENERATED_SIZE_MB = 120


def visualize_generated(
    project: artifacts.Project,
) -> pathlib.Path | None:
    logger.info("Writing the generated objects report")
    generated_path = project.path(artifacts.DataFile.GENERATED_OBJECTS)
    generated_size_mb = generated_path.stat().st_size / (1024 * 1024)
    if generated_size_mb > MAX_GENERATED_SIZE_MB:
        logger.warning(
            "%s is %d MB, over the %d MB limit."
            " Skipping the generated objects report.",
            generated_path.name,
            generated_size_mb,
            MAX_GENERATED_SIZE_MB,
        )
        return None

    return _render_object_graph(
        project,
        _build_graph_data(project),
        "Generated Objects",
        artifacts.DataFile.REPORT_OBJECTS_GENERATED,
    )


def visualize_original(
    project: artifacts.Project, extended_table: pd.DataFrame
) -> pathlib.Path:
    logger.info("Writing the report on the objects in the log")
    object_types = artifacts.object_types(extended_table)

    known_types = activity_scope.ActivityScopes.load(project)

    object_model = training.build_object_model(
        extended_table, known_types.leading_type_by_activity, object_types
    )
    return _render_object_graph(
        project,
        _object_model_to_graph(object_model, object_types),
        "Original Objects",
        artifacts.DataFile.REPORT_OBJECTS_ORIGINAL,
    )
