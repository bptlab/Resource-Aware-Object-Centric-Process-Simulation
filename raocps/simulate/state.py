import dataclasses

from raocps.core import artifacts
from raocps.model import process_model
from raocps.simulate import events, resource_pool
from raocps.simulate import marking as marking_module


@dataclasses.dataclass
class Node:
    object_id: str
    object_type: str
    related_object_ids_by_type: dict[str, list[str]]


@dataclasses.dataclass
class SimulationState:
    marking: marking_module.Marking
    event_queue: events.EventQueue
    node_map: dict[str, Node]
    resource_pool: resource_pool.ResourcePool
    waiting_queue: list[events.PendingActivity] = dataclasses.field(
        default_factory=list
    )
    synchronization_queue: list[events.SyncActivity] = dataclasses.field(
        default_factory=list
    )
    events_history: list[events.Event] = dataclasses.field(default_factory=list)


def build_object_graph_map(
    objects: tuple[process_model.GeneratedObject, ...],
) -> dict[str, Node]:
    node_map = {
        generated_object.object_id: Node(
            object_id=generated_object.object_id,
            object_type=generated_object.object_type,
            related_object_ids_by_type={},
        )
        for generated_object in objects
    }
    for generated_object in objects:
        node = node_map[generated_object.object_id]
        for related_object_id in generated_object.related_object_ids:
            related = node_map.get(related_object_id)
            if related is not None:
                node.related_object_ids_by_type.setdefault(
                    related.object_type, []
                ).append(related_object_id)
    return node_map


def init_simulation(
    project: artifacts.Project,
) -> tuple[SimulationState, process_model.ProcessModel]:
    assets = process_model.SimulationAssets.load(project)
    model = assets.model

    marking = marking_module.Marking(
        {object_type: net.place_ids for object_type, net in model.nets.items()}
    )
    for plan in model.synchronization_plans:
        for gate in plan.gates:
            marking.add_place(plan.driven, gate.place)

    state = SimulationState(
        marking=marking,
        event_queue=events.build_event_queue(assets.objects),
        node_map=build_object_graph_map(assets.objects),
        resource_pool=resource_pool.ResourcePool(
            assets.resource_profiles_by_type,
            assets.simulation_start,
            assets.calendar_granularity,
        ),
    )
    return state, model
