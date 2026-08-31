import dataclasses
import datetime
import typing as t

from raocps.core import artifacts
from raocps.model import (
    activity_scope,
    generation_parameters,
    petri,
    resource_profiles,
    synchronization,
)
from raocps.model import branching as branching_model


@dataclasses.dataclass(frozen=True)
class GeneratedObject:
    object_id: str
    object_type: str
    arrival_time: float
    related_object_ids: tuple[str, ...]
    attributes: dict[str, t.Any]

    @classmethod
    def from_dict(cls, data: dict[str, t.Any]) -> "GeneratedObject":
        return cls(
            object_id=data["object_id"],
            object_type=data["object_type"],
            arrival_time=float(data["arrival_time"]),
            related_object_ids=tuple(
                related["object_id"]
                for related_list in data.get("related_objects", {}).values()
                for related in related_list
            ),
            attributes=data.get("attributes", {}),
        )


def load_generated_objects(
    project: artifacts.Project,
) -> tuple[GeneratedObject, ...]:
    return tuple(
        GeneratedObject.from_dict(entry)
        for entry in project.load(artifacts.DataFile.GENERATED_OBJECTS)
    )


@dataclasses.dataclass(frozen=True)
class ProcessModel:
    nets: dict[str, petri.ObjectNet]
    synchronization_plans: tuple[synchronization.SynchronizationPlan, ...]
    activity_scopes: activity_scope.ActivityScopes
    branching: branching_model.Branching
    double_arcs: dict[str, dict[str, bool]]
    resource_requirements: dict[str, dict[str, int]]

    def leading_type_of(self, event_type: str) -> str | None:
        return self.activity_scopes.leading_type_of(event_type)

    def branches(
        self, object_type: str, place_id: str
    ) -> tuple[branching_model.Branch, ...]:
        return self.branching.branches(object_type, place_id)

    def has_double_arcs(self, object_type: str, event_type: str) -> bool:
        return self.double_arcs[object_type].get(event_type, False)

    def driven_by(
        self, object_type: str
    ) -> tuple[synchronization.SynchronizationPlan, ...]:
        return tuple(
            plan
            for plan in self.synchronization_plans
            if plan.driven == object_type
        )


@dataclasses.dataclass(frozen=True)
class SimulationAssets:
    model: ProcessModel
    objects: tuple[GeneratedObject, ...]
    resource_profiles_by_type: dict[
        str, dict[str, resource_profiles.ResourceProfile]
    ]
    simulation_start: datetime.datetime
    calendar_granularity: resource_profiles.CalendarGranularity

    @classmethod
    def load(cls, project: artifacts.Project) -> "SimulationAssets":
        ocpn = project.load(artifacts.DataFile.OCPN)
        generation = generation_parameters.GenerationParameters.load(project)
        resource_profiles_by_type = project.load(
            artifacts.DataFile.RESOURCE_PROFILES
        )

        model = ProcessModel(
            nets={
                object_type: petri.ObjectNet.from_dict(data)
                for object_type, data in ocpn["petri_nets"].items()
            },
            synchronization_plans=synchronization.from_list(
                ocpn["synchronization_plans"]
            ),
            activity_scopes=activity_scope.ActivityScopes.load(project),
            branching=branching_model.Branching.load(project),
            double_arcs=ocpn["double_arcs_on_activity"],
            resource_requirements=project.load(
                artifacts.DataFile.ACTIVITY_RESOURCE_REQUIREMENTS
            ),
        )
        return cls(
            model=model,
            objects=load_generated_objects(project),
            resource_profiles_by_type=resource_profiles_by_type,
            simulation_start=datetime.datetime.fromisoformat(
                generation.simulation_start
            ),
            calendar_granularity=resource_profiles.infer_granularity(
                resource_profiles_by_type
            ),
        )
