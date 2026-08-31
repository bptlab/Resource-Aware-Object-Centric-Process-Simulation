import json
import logging
import pathlib
import typing as t

from raocps.core import artifacts
from raocps.model import activity_scope, branching, petri, synchronization
from raocps.visualization import render

logger = logging.getLogger(__name__)


def _extract_graph_data(
    project: artifacts.Project, *, load_object_relations: bool = True
) -> dict[str, t.Any]:
    ocpn = project.load(artifacts.DataFile.OCPN)

    branching_data = branching.Branching.load(project)

    double_arcs = ocpn.get("double_arcs_on_activity", {})

    places: list[dict[str, t.Any]] = []
    transitions: list[dict[str, t.Any]] = []
    arcs: list[dict[str, t.Any]] = []
    object_type_list: list[str] = list(ocpn["petri_nets"].keys())
    label_to_id: dict[str, str] = {}

    for object_type, petri_data in ocpn["petri_nets"].items():
        net = petri.ObjectNet.from_dict(petri_data)

        for place in net.places:
            place_key = f"{object_type}.{place.id}"
            places.append(
                {
                    "id": place_key,
                    "object_type": object_type,
                    "label": place.id,
                }
            )

        for transition in net.transitions:
            transition_key = f"{object_type}.{transition.id}"
            transitions.append(
                {
                    "id": transition_key,
                    "object_type": object_type,
                    "name": transition.id,
                    "label": transition.activity,
                    "display": transition.event_type,
                    "is_silent": transition.is_silent,
                }
            )
            if transition.activity:
                label_to_id[f"{object_type}.{transition.activity}"] = (
                    transition_key
                )

        for transition in net.transitions:
            transition_label = transition.activity
            is_double_arc = False
            if transition_label and transition_label in double_arcs.get(
                object_type, {}
            ):
                is_double_arc = double_arcs[object_type][transition_label]

            transition_key = f"{object_type}.{transition.id}"
            endpoints = [
                (f"{object_type}.{place_id}", transition_key)
                for place_id in transition.inputs
            ] + [
                (transition_key, f"{object_type}.{place_id}")
                for place_id in transition.outputs
            ]

            for source_id, target_id in endpoints:
                arcs.append(
                    {
                        "from": source_id,
                        "to": target_id,
                        "is_double": is_double_arc,
                        "probability": None,
                        "transition_name": transition.id,
                        "transition_label": transition_label,
                    }
                )

    for object_type, place_data in branching_data.by_object_type.items():
        for pname, branches in place_data.items():
            source_id = f"{object_type}.{pname}"
            for branch in branches:
                for arc in arcs:
                    if arc["from"] != source_id:
                        continue
                    if branch.event_type in (
                        arc["transition_label"],
                        arc["transition_name"],
                    ):
                        arc["probability"] = branch.percentage

    coordination_places: list[dict[str, t.Any]] = []
    for plan in synchronization.from_list(
        ocpn.get("synchronization_plans", [])
    ):
        driven = plan.driven
        driver = plan.driver
        for gate in plan.gates:
            place_name = gate.place
            place_id = f"{driven}.{place_name}"

            coordination_places.append(
                {
                    "id": place_id,
                    "object_type": driven,
                    "label": place_name,
                }
            )

            for transition_name in gate.driver_produces:
                transition_id = label_to_id.get(
                    f"{driver}.{transition_name}",
                    f"{driver}.{transition_name}",
                )
                arcs.append(
                    {
                        "from": transition_id,
                        "to": place_id,
                        "is_double": False,
                        "probability": None,
                        "transition_name": transition_name,
                        "transition_label": None,
                        "is_synchronization_input": True,
                    }
                )

            for transition_name in gate.driven_consumes:
                transition_id = label_to_id.get(
                    f"{driven}.{transition_name}",
                    f"{driven}.{transition_name}",
                )
                arcs.append(
                    {
                        "from": place_id,
                        "to": transition_id,
                        "is_double": False,
                        "probability": None,
                        "transition_name": transition_name,
                        "transition_label": None,
                        "is_synchronization_output": True,
                    }
                )

            for transition_name in gate.driven_produces:
                transition_id = label_to_id.get(
                    f"{driven}.{transition_name}",
                    f"{driven}.{transition_name}",
                )
                arcs.append(
                    {
                        "from": transition_id,
                        "to": place_id,
                        "is_double": False,
                        "probability": None,
                        "transition_name": transition_name,
                        "transition_label": None,
                        "is_synchronization_input": True,
                    }
                )

    object_relations: dict[str, dict[str, t.Any]] = {}
    if load_object_relations:
        generated_objects = project.load(artifacts.DataFile.GENERATED_OBJECTS)
        for generated_object in generated_objects:
            object_id = generated_object["object_id"]
            object_type = generated_object["object_type"]
            related: dict[str, list[str]] = {}
            for related_object_type, relation_list in generated_object.get(
                "related_objects", {}
            ).items():
                object_ids = [
                    relation["object_id"] for relation in relation_list
                ]
                if object_ids:
                    related[related_object_type] = object_ids
            object_relations[object_id] = {
                "object_type": object_type,
                "related": related,
            }

        for object_id, info in list(object_relations.items()):
            for _related_object_type, related_object_ids in info[
                "related"
            ].items():
                for related_object_id in related_object_ids:
                    if related_object_id not in object_relations:
                        continue
                    if object_id not in object_relations[related_object_id][
                        "related"
                    ].get(info["object_type"], []):
                        object_relations[related_object_id][
                            "related"
                        ].setdefault(info["object_type"], []).append(object_id)

    return {
        "places": places,
        "transitions": transitions,
        "arcs": arcs,
        "coordination_places": coordination_places,
        "object_types": object_type_list,
        "object_relations": object_relations,
    }


def _merge_transitions(graph: dict[str, t.Any]) -> dict[str, t.Any]:
    transitions = graph["transitions"]
    arcs = graph["arcs"]
    coordination_places = graph["coordination_places"]

    label_to_merged: dict[str, dict[str, t.Any]] = {}
    merged_id_for: dict[str, str] = {}

    for transition in transitions:
        label = transition["label"]
        if label is None:
            merged_id_for[transition["id"]] = transition["id"]
            continue
        if label not in label_to_merged:
            merged = {
                "id": label,
                "object_type": transition["object_type"],
                "name": transition["name"],
                "label": label,
                "display": label,
                "is_silent": False,
                "object_types": [transition["object_type"]],
            }
            label_to_merged[label] = merged
            merged_id_for[transition["id"]] = label
        else:
            merged = label_to_merged[label]
            merged["object_types"].append(transition["object_type"])
            merged_id_for[transition["id"]] = label

    merged_transitions = list(label_to_merged.values())
    for transition in transitions:
        if transition["label"] is None:
            merged_transitions.append(transition)

    for arc in arcs:
        arc["from"] = merged_id_for.get(arc["from"], arc["from"])
        arc["to"] = merged_id_for.get(arc["to"], arc["to"])

    return {
        "places": graph["places"],
        "transitions": merged_transitions,
        "arcs": arcs,
        "coordination_places": coordination_places,
        "object_types": graph["object_types"],
        "object_relations": graph["object_relations"],
    }


MAX_MARKINGS_SIZE_MB = 200


def _graph_values(
    project: artifacts.Project, graph: dict[str, t.Any]
) -> dict[str, str]:
    return {
        "project_name": str(project.directory),
        "places_json": json.dumps(graph["places"]),
        "transitions_json": json.dumps(graph["transitions"]),
        "arcs_json": json.dumps(graph["arcs"]),
        "coordination_places_json": json.dumps(graph["coordination_places"]),
        "object_types_json": json.dumps(graph["object_types"]),
    }


def visualize_simulation(
    project: artifacts.Project,
) -> pathlib.Path | None:
    logger.info("Writing the simulation replay report")
    graph = _extract_graph_data(project)
    graph = _merge_transitions(graph)

    markings_path = project.path(artifacts.DataFile.REPORT_SIMULATION_DATA)
    markings_size_mb = markings_path.stat().st_size / (1024 * 1024)
    if markings_size_mb > MAX_MARKINGS_SIZE_MB:
        logger.warning(
            "%s is %d MB, over the %d MB limit."
            " Skipping the simulation replay report.",
            markings_path.name,
            markings_size_mb,
            MAX_MARKINGS_SIZE_MB,
        )
        return None

    markings_text = markings_path.read_text()
    markings_text = markings_text.removeprefix(
        "var __markings_data__="
    ).removesuffix(";")
    markings = json.loads(markings_text)

    step_count = len(markings["steps"])
    markings_file = project.path(artifacts.DataFile.REPORT_SIMULATION_DATA)
    markings_filename = markings_file.name
    last_event = None
    if markings["steps"]:
        last_event = markings["steps"][-1].get("current_event", {})
    last_time = last_event.get("end_time", 0) if last_event else 0

    return render.render(
        "simulation.html",
        project.path(artifacts.DataFile.REPORT_SIMULATION),
        **_graph_values(project, graph),
        object_relations_json=json.dumps(graph["object_relations"]),
        markings_url=markings_filename,
        step_count=str(step_count),
        max_step=str(max(0, step_count - 1)),
        last_time=str(last_time),
        activity_scopes_json=json.dumps(
            activity_scope.ActivityScopes.load(project).leading_type_by_activity
            if project.exists(artifacts.DataFile.ACTIVITY_SCOPES)
            else {}
        ),
    )


def visualize_ocpn(
    project: artifacts.Project,
) -> pathlib.Path:
    logger.info("Writing the process model report")
    graph = _extract_graph_data(project, load_object_relations=False)
    graph = _merge_transitions(graph)

    return render.render(
        "ocpn.html",
        project.path(artifacts.DataFile.REPORT_OCPN),
        **_graph_values(project, graph),
    )
