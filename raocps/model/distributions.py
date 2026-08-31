import dataclasses
import typing as t

import pydantic

from raocps.core import artifacts
from raocps.model import object_type_graph

#: The ids, by object type, that one object is related to.
type RelatedObjects = dict[str, set[str]]

#: Object type -> object id -> what that object relates to.  An object with
#: no relations at all still gets an entry, so it stays visible to anything
#: counting objects rather than relations.
type ObjectModel = dict[str, dict[str, RelatedObjects]]

#: Reserved key under which the artifact stores the component arrival rate.
_COMPONENTS_KEY = "connected_components"

#: Reserved key under which the artifact stores the per-object inter-arrival
#: gaps (OCPS's "Arrival Rates (independent)").
_INDEPENDENT_KEY = "independent_arrival_rates"


class PathCardinalities(pydantic.BaseModel):
    #: A list in the artifact, a hashable tuple once parsed, so that it can
    #: key the models the generator walks.
    path: object_type_graph.TypePath
    #: How many objects each object of the path's first type reached along it.
    cardinalities: list[int]


class SchemaDistributions(
    pydantic.RootModel[dict[str, list[PathCardinalities]]]
):
    def __contains__(self, object_type: str) -> bool:
        return object_type in self.root

    @property
    def object_types(self) -> list[str]:
        return sorted(self.root)

    @property
    def measured_depth(self) -> int:
        return max(
            (
                len(entry.path) - 1
                for entries in self.root.values()
                for entry in entries
            ),
            default=0,
        )

    def paths_for(
        self, object_type: str
    ) -> dict[object_type_graph.TypePath, list[int]]:
        return {
            entry.path: entry.cardinalities
            for entry in self.root.get(object_type, [])
        }

    @classmethod
    def from_paths(
        cls,
        by_object_type: dict[str, dict[object_type_graph.TypePath, list[int]]],
    ) -> "SchemaDistributions":
        return cls(
            {
                object_type: [
                    PathCardinalities(path=path, cardinalities=cardinalities)
                    for path, cardinalities in paths.items()
                ]
                for object_type, paths in by_object_type.items()
            }
        )

    @classmethod
    def load(cls, project: artifacts.Project) -> "SchemaDistributions":
        return cls.model_validate(
            project.load(artifacts.DataFile.SCHEMA_DISTRIBUTIONS)
        )

    def save(self, project: artifacts.Project) -> None:
        project.save(
            artifacts.DataFile.SCHEMA_DISTRIBUTIONS,
            self.model_dump(mode="json"),
        )


@dataclasses.dataclass
class TimingDistributions:
    #: Object type -> other type -> relative arrival times in seconds.
    by_object_type: dict[str, dict[str, list[float]]]
    component_arrival_rate: float = 1.0
    #: Object type -> gaps between consecutive arrivals of that type, in
    #: seconds. The seed type's gaps time the generated timeline.
    independent_arrival_rates: dict[str, list[float]] = dataclasses.field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, t.Any]:
        artifact: dict[str, t.Any] = {
            object_type: dict(distributions)
            for object_type, distributions in self.by_object_type.items()
        }
        artifact[_COMPONENTS_KEY] = {"lambda": self.component_arrival_rate}
        if self.independent_arrival_rates:
            artifact[_INDEPENDENT_KEY] = self.independent_arrival_rates
        return artifact

    @classmethod
    def from_dict(cls, raw: dict[str, t.Any]) -> "TimingDistributions":
        components = raw.get(_COMPONENTS_KEY, {})
        return cls(
            by_object_type={
                object_type: distributions
                for object_type, distributions in raw.items()
                if object_type not in (_COMPONENTS_KEY, _INDEPENDENT_KEY)
            },
            component_arrival_rate=components.get("lambda", 1.0),
            independent_arrival_rates=raw.get(_INDEPENDENT_KEY, {}),
        )


class ConnectedComponentsStats(pydantic.BaseModel):
    """How many connected components the log held, and how large they were.

    Read by generation to turn the mined per-component arrival rate into a
    per-object one -- see
    :func:`raocps.generation.parametrization.object_arrival_rate` -- and to
    bound how large a generated component may grow. A property of the log the
    model was mined from, which is why it lives in the model rather than among
    the run's generation parameters.
    """

    component_count: int = 0
    component_population: int = 0
    #: The smallest and largest connected component the log held, as a
    #: fraction of ``component_population``. Multiplying back by
    #: ``component_population`` recovers the log's absolute smallest and
    #: largest exactly, whatever population a run generates: a component is one
    #: case of the process, which stays roughly the same size whether ten cases
    #: are generated or ten thousand, rather than growing right along with the
    #: population and reproducing the very blow-up this bound exists to
    #: prevent.
    component_size_min_pct: float = 1.0
    component_size_max_pct: float = 1.0

    @classmethod
    def from_sizes(
        cls, component_sizes: list[int]
    ) -> "ConnectedComponentsStats":
        component_population = sum(component_sizes)
        return cls(
            component_count=len(component_sizes),
            component_population=component_population,
            component_size_min_pct=(
                min(component_sizes) / component_population
                if component_population
                else 1.0
            ),
            component_size_max_pct=(
                max(component_sizes) / component_population
                if component_population
                else 1.0
            ),
        )

    @classmethod
    def load(cls, project: artifacts.Project) -> "ConnectedComponentsStats":
        return cls.model_validate(
            project.load(artifacts.DataFile.CONNECTED_COMPONENTS_STATS)
        )

    def save(self, project: artifacts.Project) -> None:
        project.save(
            artifacts.DataFile.CONNECTED_COMPONENTS_STATS,
            self.model_dump(mode="json"),
        )
