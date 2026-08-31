import dataclasses
import json
import logging
import pathlib
import typing as t

from raocps.core import artifacts
from raocps.discovery import training
from raocps.model import (
    activity_scope,
    distributions,
    object_type_graph,
)
from raocps.visualization import render

logger = logging.getLogger(__name__)


def _summarize(values: list[int]) -> dict[str, t.Any]:
    ordered = sorted(values)
    total = len(ordered)
    frequency: dict[int, int] = {}
    for cardinality in ordered:
        frequency[cardinality] = frequency.get(cardinality, 0) + 1
    return {
        "frequency": [
            {
                "cardinality": cardinality,
                "count": count,
                "percent": round(count / total * 100, 1),
            }
            for cardinality, count in sorted(frequency.items())
        ],
        "min": ordered[0] if ordered else 0,
        "max": ordered[-1] if ordered else 0,
        "mean": round(sum(ordered) / total, 2) if total else 0.0,
        "count": total,
    }


def visualize(project: artifacts.Project) -> pathlib.Path:
    logger.info("Writing the schema distributions report")
    data = distributions.SchemaDistributions.load(project)

    sections: dict[str, list[dict[str, t.Any]]] = {}
    for object_type in data.object_types:
        sections[object_type] = [
            {
                "path_key": " → ".join(path),
                "readable": " → ".join(path),
                **_summarize(cardinalities),
            }
            for path, cardinalities in data.paths_for(object_type).items()
        ]

    sorted_object_types = sorted(sections.keys())
    data_json = json.dumps(
        {
            object_type: sections[object_type]
            for object_type in sorted_object_types
        }
    )
    object_type_list_json = json.dumps(sorted_object_types)
    total_paths = sum(len(paths) for paths in sections.values())

    return render.render(
        "schema-distributions.html",
        project.path(artifacts.DataFile.REPORT_SCHEMA_DISTRIBUTIONS),
        project_name=str(project.directory),
        data_json=data_json,
        object_types_json=object_type_list_json,
        object_type_count=str(len(sorted_object_types)),
        path_count=str(total_paths),
    )


def _generated_distributions(
    project: artifacts.Project,
    evaluation_depth: int,
) -> distributions.SchemaDistributions:
    generated = project.load(artifacts.DataFile.GENERATED_OBJECTS)

    known_types = activity_scope.ActivityScopes.load(project)

    object_types = sorted(known_types.object_types)

    object_model: distributions.ObjectModel = {
        object_type: {} for object_type in object_types
    }
    for generated_object in generated:
        object_id = generated_object["object_id"]
        object_type = generated_object["object_type"]
        if object_id not in object_model[object_type]:
            object_model[object_type][object_id] = {
                related_type: set() for related_type in object_types
            }
        for related_object_type, relation_list in generated_object.get(
            "related_objects", {}
        ).items():
            if related_object_type not in object_types:
                continue
            for rel in relation_list:
                related_object_id = rel["object_id"]
                object_model[object_type][object_id][related_object_type].add(
                    related_object_id
                )
                if related_object_id not in object_model[related_object_type]:
                    object_model[related_object_type][related_object_id] = {
                        related_type: set() for related_type in object_types
                    }
                object_model[related_object_type][related_object_id][
                    object_type
                ].add(object_id)

    graph = object_type_graph.build_object_type_graph(
        object_types=object_types,
        known_types=known_types,
    )

    return training.compute_schema_distributions(
        object_model=object_model,
        object_types=object_types,
        evaluation_depth=evaluation_depth,
        graph=graph,
    )


@dataclasses.dataclass(frozen=True)
class Comparison:
    by_object_type: dict[str, list[dict[str, t.Any]]]

    @property
    def object_types(self) -> list[str]:
        return sorted(self.by_object_type)

    @property
    def path_count(self) -> int:
        return sum(len(paths) for paths in self.by_object_type.values())


def _build_comparison_data(project: artifacts.Project) -> Comparison:
    original = distributions.SchemaDistributions.load(project)
    # Compare the generated population only as deep as the mined schema was
    # measured: the depth is a property of the model, not of the run.
    generated = _generated_distributions(project, original.measured_depth)

    all_object_types = sorted(
        set(original.object_types) | set(generated.object_types)
    )

    sections = {}
    for object_type in all_object_types:
        orig_paths = original.paths_for(object_type)
        generated_paths = generated.paths_for(object_type)
        all_paths = sorted(set(orig_paths) | set(generated_paths))

        if not all_paths:
            continue

        path_list = []
        for path in all_paths:
            orig_data = orig_paths.get(path)
            generated_data = generated_paths.get(path)
            if not orig_data or not generated_data:
                continue
            readable = " → ".join(path)
            path_list.append(
                {
                    "path_key": readable,
                    "readable": readable,
                    "original": _summarize(orig_data),
                    "generated": _summarize(generated_data),
                }
            )
        sections[object_type] = path_list

    return Comparison(sections)


def visualize_comparison(
    project: artifacts.Project,
) -> pathlib.Path:
    logger.info("Writing the schema comparison report")
    comparison = _build_comparison_data(project)

    return render.render(
        "schema-comparison.html",
        project.path(artifacts.DataFile.REPORT_SCHEMA_COMPARISON),
        project_name=str(project.directory),
        data_json=json.dumps(
            {
                object_type: comparison.by_object_type[object_type]
                for object_type in comparison.object_types
            }
        ),
        object_types_json=json.dumps(comparison.object_types),
        object_type_count=str(len(comparison.object_types)),
        path_count=str(comparison.path_count),
    )
