import collections
import dataclasses
import datetime
import enum
import logging
import random
import typing as t

from raocps.core import artifacts, rng
from raocps.generation import (
    arrivals,
    cumulative_distribution,
    parametrization,
    support_distribution,
)
from raocps.model import (
    activity_scope,
    distributions,
    generation_parameters,
    object_type_graph,
)

logger = logging.getLogger(__name__)


#: A chain of object types, e.g. ``("order", "item", "package")``.
TypePath = object_type_graph.TypePath

#: Object type -> label -> a distribution that can be drawn from.
type FittedDistributions = dict[
    str, dict[str, parametrization.AttributeParameterization]
]

#: Object type -> path -> how much support one more relation has.
type SupportDistributions = dict[
    str, dict[TypePath, support_distribution.SupportDistribution]
]


class SearchPath(t.NamedTuple):
    path: "TypePath"
    extend_left: bool
    extend_right: bool
    cut_index: int


@dataclasses.dataclass(frozen=True)
class SearchLevel:
    entries: list[SearchPath]
    objects: dict["TypePath", list[list["ObjectInstance"]]]


#: Which objects each object was found to reach, along which type path.
#: Lazily evaluated, so it may name ``ObjectInstance`` before it exists.
type MergeMap = dict["ObjectInstance", dict[TypePath, list["ObjectInstance"]]]


CERTAIN_SUPPORT = 0.99


class PredictionMode(enum.Enum):
    NEW = "NEW"
    APPEND = "APPEND"


@dataclasses.dataclass(frozen=True)
class GenerationContext:
    object_types: list[str]
    execution_model_paths: dict[str, dict[int, list[TypePath]]]
    object_relationship_depth: int
    # Fitted, not raw: what discovery wrote out has already been through
    # ``GeneratorParametrization`` by the time it reaches here.
    support_distributions: SupportDistributions
    arrival_time_distributions: FittedDistributions
    object_attribute_distributions: FittedDistributions
    _counters: dict[str, int] = dataclasses.field(default_factory=dict)

    def next_object_id(self, object_type: str) -> str:
        self._counters[object_type] = self._counters.get(object_type, 0) + 1
        return f"{object_type}_{self._counters[object_type]}"

    def new_object(self, object_type: str) -> "ObjectInstance":
        return ObjectInstance(
            context=self,
            object_type=object_type,
            object_id=self.next_object_id(object_type),
        )


class ObjectInstance:
    def __init__(
        self,
        context: GenerationContext,
        object_type: str,
        object_id: str,
    ):
        self.context = context
        # ``predict_neighbor`` builds a candidate for every neighbour type it
        # tries and discards the ones it does not link, so the ids of the
        # objects that survive have gaps.
        self.object_id = object_id
        self.object_type = object_type
        self.attributes: dict[str, t.Any] = {}

        self.object_model: dict[str, set[ObjectInstance]] = {
            related_type: set() for related_type in context.object_types
        }
        self.locally_closed_types: dict[str, bool] = dict.fromkeys(
            context.object_types, False
        )
        self.global_model: dict[int, dict[TypePath, list[ObjectInstance]]] = {}
        self.arrival_time: float = 0.0
        self._assign_attributes()
        self._initialize_global_model()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ObjectInstance):
            return NotImplemented
        return self.object_id == other.object_id

    def __hash__(self) -> int:
        return hash(self.object_id)

    def _initialize_arrival_time(
        self,
        generator_object_type: str | None,
        arrival_time_base: float | None = None,
    ) -> float:
        """Legacy: superseded by
        :func:`raocps.generation.arrivals.assign_arrival_times`, kept for
        reference.  Drew the arrival off the object that created this one.
        """
        if arrival_time_base is None:
            arrival_time_base = 0.0
        if generator_object_type is None:
            return arrival_time_base
        distribution = self.context.arrival_time_distributions[
            self.object_type
        ][generator_object_type]
        return arrival_time_base + t.cast(float, distribution.draw())

    def _assign_attributes(self) -> None:
        distributions_by_attribute = (
            self.context.object_attribute_distributions.get(
                self.object_type, {}
            )
        )
        for attribute, distribution in distributions_by_attribute.items():
            self.attributes[attribute] = distribution.draw()

    def _initialize_global_model(self) -> None:
        self.global_model = {
            depth: {
                path: []
                for path in self.context.execution_model_paths.get(
                    self.object_type, {}
                ).get(depth, [])
            }
            for depth in range(self.context.object_relationship_depth + 1)
        }
        if (self.object_type,) in self.global_model.get(0, {}):
            self.global_model[0][(self.object_type,)] = [self]

    def close_type(self, object_type: str) -> None:
        self.locally_closed_types[object_type] = True

    @classmethod
    def merge(
        cls,
        parent: "ObjectInstance",
        child: "ObjectInstance",
        merge_map: MergeMap,
    ) -> None:
        parent.object_model[child.object_type].add(child)
        child.object_model[parent.object_type].add(parent)
        cls.update_global_models(merge_map)

    @classmethod
    def update_global_models(cls, merge_map: MergeMap) -> None:
        for object_instance, paths in merge_map.items():
            for path, any_objects in paths.items():
                depth = len(path) - 1
                if (
                    depth in object_instance.global_model
                    and path in object_instance.global_model[depth]
                ):
                    object_instance.global_model[depth][path].extend(
                        any_objects
                    )

    def to_json(self) -> dict[str, t.Any]:
        return {
            "object_id": self.object_id,
            "object_type": self.object_type,
            "attributes": self.attributes,
            "arrival_time": self.arrival_time,
            "related_objects": {
                object_type: [
                    {
                        "object_id": object_instance.object_id,
                        "object_type": object_instance.object_type,
                    }
                    for object_instance in sorted(
                        related_objects, key=lambda related: related.object_id
                    )
                ]
                for object_type, related_objects in self.object_model.items()
            },
        }


class SupportedObject(t.NamedTuple):
    object_instance: ObjectInstance
    support: float
    merge_map: "MergeMap"


@dataclasses.dataclass
class GlobalSupport:
    support: float
    #: The reachability the search turned up on the way, which the caller
    #: folds back into the global model if it accepts the link.
    merge_map: MergeMap


@dataclasses.dataclass
class ObjectLinkPrediction:
    predicted_type: str
    mode: PredictionMode
    selected_neighbor: ObjectInstance
    merge_map: MergeMap


def start_generation(project: artifacts.Project) -> None:
    logger.info("Generating the objects the simulation will run")
    schema_distributions = distributions.SchemaDistributions.load(project)
    timing_distributions = distributions.TimingDistributions.from_dict(
        project.load(artifacts.DataFile.TIMING_DISTRIBUTIONS)
    )
    object_attribute_distributions = project.load(
        artifacts.DataFile.OBJECT_ATTRIBUTE_DISTRIBUTIONS
    )

    known_types = activity_scope.ActivityScopes.load(project)

    object_types = list(schema_distributions.root)

    graph = object_type_graph.build_object_type_graph(
        object_types=object_types,
        known_types=known_types,
    )

    parameters = generation_parameters.GenerationParameters.load(project)

    generated_objects = generate_object_model(
        parameters,
        parametrization.GeneratorParametrization(
            object_types=object_types,
            schema_distributions=schema_distributions,
            object_attribute_distributions=object_attribute_distributions,
            timing_distributions=timing_distributions,
        ),
        graph=graph,
        object_types=object_types,
        object_relationship_depth=schema_distributions.measured_depth,
    )

    project.save(
        artifacts.DataFile.GENERATED_OBJECTS,
        [
            object_instance.to_json()
            for object_list in generated_objects.values()
            for object_instance in object_list
        ],
    )


def generate_object_model(
    parameters: generation_parameters.GenerationParameters,
    generator_parametrization: parametrization.GeneratorParametrization,
    graph: object_type_graph.ObjectTypeGraph,
    object_types: list[str],
    object_relationship_depth: int,
) -> dict[str, list[ObjectInstance]]:
    schema_distributions = generator_parametrization.support_distributions()
    arrival_time_distributions = generator_parametrization.timing_parameters

    rng.seed_all(parameters.seed)
    seed_type = parameters.object_type

    open_objects: dict[str, list[ObjectInstance]] = {
        object_type: [] for object_type in object_types
    }
    total_objects: dict[str, list[ObjectInstance]] = {
        object_type: [] for object_type in object_types
    }

    exec_paths = object_type_graph.compute_execution_paths(
        object_types, graph, object_relationship_depth
    )

    object_attribute_distributions = (
        generator_parametrization.attribute_parameters
    )

    context = GenerationContext(
        object_types=object_types,
        execution_model_paths=exec_paths,
        object_relationship_depth=object_relationship_depth,
        support_distributions=schema_distributions,
        arrival_time_distributions=arrival_time_distributions,
        object_attribute_distributions=object_attribute_distributions,
    )

    first_object = context.new_object(seed_type)
    open_objects[seed_type].append(first_object)
    total_objects[seed_type].append(first_object)
    buffer = collections.deque([first_object])

    while (
        buffer
        or len(total_objects[parameters.object_type]) < parameters.object_count
    ):
        if parameters.max_objects <= sum(
            len(items) for items in total_objects.values()
        ):
            if parameters.raise_on_max_objects:
                raise ValueError(
                    f"Reached the limit of {parameters.max_objects} objects "
                    f"before every object was closed"
                )
            break
        if not buffer:
            new_object = context.new_object(seed_type)
            open_objects[seed_type].append(new_object)
            total_objects[seed_type].append(new_object)
            buffer.append(new_object)

        current_object = buffer.popleft()

        current_object_type = current_object.object_type

        neighbor_types = graph.get_neighbors(current_object_type)

        if neighbor_types:
            prediction = predict_neighbor(
                current_object, neighbor_types, open_objects, graph
            )

            if prediction:
                if (
                    prediction.selected_neighbor
                    not in total_objects[prediction.predicted_type]
                ):
                    total_objects[prediction.predicted_type].append(
                        prediction.selected_neighbor
                    )

                ObjectInstance.merge(
                    current_object,
                    prediction.selected_neighbor,
                    prediction.merge_map,
                )

                # Both go back exactly once: each still has to be revisited
                # until its own types close.
                if prediction.selected_neighbor not in buffer:
                    buffer.insert(
                        random.randrange(len(buffer) + 1),
                        prediction.selected_neighbor,
                    )
                buffer.insert(random.randrange(len(buffer) + 1), current_object)
            else:
                open_objects[current_object_type] = [
                    candidate
                    for candidate in open_objects[current_object_type]
                    if candidate != current_object
                ]

    arrivals.assign_arrival_times(
        total_objects,
        seed_type=parameters.object_type,
        independent_arrival_parameters=(
            generator_parametrization.independent_arrival_parameters
        ),
        related_arrival_parameters=generator_parametrization.timing_parameters,
        simulation_start=datetime.datetime.fromisoformat(
            parameters.simulation_start
        ).timestamp(),
    )

    return total_objects


def _schedule_component_arrivals(
    components: list[list[ObjectInstance]],
    *,
    arrival_rate: float,
    object_arrival_rate: float,
    simulation_start: float,
) -> None:
    # Legacy: superseded by
    # ``raocps.generation.arrivals.assign_arrival_times``, kept for reference;
    # the replacement lets the seeds' own gaps carry the arrival rate.
    #
    # Spaced per object rather than per component, for the reasons
    # ``matching.schedule_component_arrivals`` gives.
    for component in components:
        earliest = min(
            object_instance.arrival_time for object_instance in component
        )
        for object_instance in component:
            object_instance.arrival_time -= earliest

    arrival = simulation_start
    for index, component in enumerate(components):
        if index:
            arrival += random.expovariate(
                object_arrival_rate / len(component)
                if object_arrival_rate
                else arrival_rate
            )
        for object_instance in component:
            object_instance.arrival_time += arrival


def _score_candidates(
    object_instance: ObjectInstance,
    new_object: ObjectInstance,
    open_objects: dict[str, list[ObjectInstance]],
    object_graph: object_type_graph.ObjectTypeGraph,
) -> list[SupportedObject]:
    """*new_object* first, then every open object of its type that is not
    already linked, each with the support linking it to *object_instance*
    would carry."""
    neighbor_object_type = new_object.object_type
    computed = compute_global_support(object_instance, new_object, object_graph)
    supported_objects = [
        SupportedObject(new_object, computed.support, computed.merge_map)
    ]

    # Shuffle so the same objects are not always preferred.
    random.shuffle(open_objects[neighbor_object_type])
    for open_neighbor in open_objects[neighbor_object_type]:
        if open_neighbor in object_instance.object_model[neighbor_object_type]:
            continue
        computed = compute_global_support(
            object_instance, open_neighbor, object_graph
        )
        supported_objects.append(
            SupportedObject(open_neighbor, computed.support, computed.merge_map)
        )

    return supported_objects


def _reachable_objects_of_type(
    object_instance: ObjectInstance, neighbor_object_type: str
) -> list[ObjectInstance]:
    """Every object of *neighbor_object_type* already reachable from
    *object_instance* along some path, minus the ones it is linked to."""
    reachable: dict[str, ObjectInstance] = {}
    for paths in object_instance.global_model.values():
        for path, objects in paths.items():
            if path[-1] != neighbor_object_type:
                continue
            for candidate in objects:
                if candidate is not object_instance:
                    reachable[candidate.object_id] = candidate

    already_linked = object_instance.object_model[neighbor_object_type]
    return [
        reachable[object_id]
        for object_id in sorted(reachable)
        if reachable[object_id] not in already_linked
    ]


def _share_reachable_neighbor(
    object_instance: ObjectInstance,
    neighbor_object_type: str,
    object_graph: object_type_graph.ObjectTypeGraph,
) -> SupportedObject | None:
    """Find a partner for a link the schema makes mandatory but that no open
    object can take.

    A path saturates on how many *distinct* objects it reaches, so a partner
    already on that path keeps it at its current width where a fresh object
    would widen it past the ceiling. Reusing one is what lets both the direct
    cardinality and the longer path hold at once — in a log where every item
    ships in exactly one package and an order never spans more than five, that
    is only satisfiable because items share packages.

    ``None`` if nothing reachable carries support either.
    """
    supported_objects = [
        SupportedObject(candidate, computed.support, computed.merge_map)
        for candidate, computed in (
            (
                candidate,
                compute_global_support(
                    object_instance, candidate, object_graph
                ),
            )
            for candidate in _reachable_objects_of_type(
                object_instance, neighbor_object_type
            )
        )
        if computed.support > 0
    ]
    if not supported_objects:
        return None

    by_candidate = {
        supported.object_instance: supported for supported in supported_objects
    }
    selected_neighbor = cumulative_distribution.CumulativeDistribution(
        {
            candidate: supported.support
            for candidate, supported in by_candidate.items()
        }
    ).sample()
    return by_candidate[selected_neighbor]


def predict_neighbor(
    object_instance: ObjectInstance,
    neighbor_types: list[str],
    open_objects: dict[str, list[ObjectInstance]],
    object_graph: object_type_graph.ObjectTypeGraph,
) -> ObjectLinkPrediction | None:
    open_types = [
        neighbor_type
        for neighbor_type in neighbor_types
        if not object_instance.locally_closed_types[neighbor_type]
    ]
    random.shuffle(open_types)
    for neighbor_object_type in open_types:
        new_object = object_instance.context.new_object(neighbor_object_type)
        supported_objects = _score_candidates(
            object_instance, new_object, open_objects, object_graph
        )
        max_support = max(supported.support for supported in supported_objects)

        random_value = random.random()
        direct_support = compute_emit_support(object_instance, new_object)
        if random_value > max_support and direct_support < CERTAIN_SUPPORT:
            object_instance.close_type(neighbor_object_type)
            continue
        if sum(supported.support for supported in supported_objects) <= 0:
            if direct_support >= CERTAIN_SUPPORT:
                shared = _share_reachable_neighbor(
                    object_instance, neighbor_object_type, object_graph
                )
                if shared is not None:
                    return ObjectLinkPrediction(
                        predicted_type=neighbor_object_type,
                        mode=PredictionMode.APPEND,
                        selected_neighbor=shared.object_instance,
                        merge_map=shared.merge_map,
                    )
                logger.warning(
                    "Giving up on a '%s' link for %s that the schema makes"
                    " mandatory: no object of that type, reachable or open,"
                    " has support left. It is generated without one.",
                    neighbor_object_type,
                    object_instance.object_id,
                )
            object_instance.close_type(neighbor_object_type)
            continue

        by_candidate = {
            supported.object_instance: supported
            for supported in supported_objects
        }
        selected_neighbor = cumulative_distribution.CumulativeDistribution(
            {
                candidate: supported.support
                for candidate, supported in by_candidate.items()
            }
        ).sample()
        selected = by_candidate[selected_neighbor]

        mode = (
            PredictionMode.NEW
            if selected_neighbor is new_object
            else PredictionMode.APPEND
        )
        if mode == PredictionMode.NEW:
            open_objects[neighbor_object_type].append(new_object)
        return ObjectLinkPrediction(
            predicted_type=selected_neighbor.object_type,
            mode=mode,
            selected_neighbor=selected_neighbor,
            merge_map=selected.merge_map,
        )
    return None


type PairSeed = tuple[str, ObjectInstance, ObjectInstance]


def _merge_border(
    merge_map: MergeMap,
    border_objects: list[ObjectInstance],
    other_side_objects: list[list[ObjectInstance]],
    this_path_side: TypePath,
    other_path_side: TypePath,
) -> tuple[float, float]:
    support = 1.0
    support_events = 0.0
    for border_object in border_objects:
        update_merge_map(
            merge_map,
            border_object,
            other_side_objects,
            this_path_side,
            other_path_side,
        )
        element_support, event_count = compute_element_support(
            border_object,
            other_side_objects,
            this_path_side,
            other_path_side,
        )
        support_events += event_count
        support = min(support, element_support)
    return support, support_events


def _extension_objects(
    border_objects: list[ObjectInstance],
    border_type: str,
    extension_type: str,
    pair_seeds: tuple[PairSeed, ...],
) -> list[ObjectInstance]:
    margin_path = (border_type, extension_type)
    new_objects: list[ObjectInstance] = []
    for margin_object in border_objects:
        new_objects += margin_object.global_model[1][margin_path]
    for seed_type, required_border_object, partner in pair_seeds:
        if (
            extension_type == seed_type
            and required_border_object in border_objects
        ):
            new_objects.append(partner)
    return list(dict.fromkeys(new_objects))


def _score_level(
    level: SearchLevel, merge_map: MergeMap
) -> tuple[float, float]:
    # Extending one side merges its border objects with everything on the
    # other side, and vice versa.
    support = 1.0
    support_events = 0.0
    for path, extend_left, extend_right, cut_index in level.entries:
        path_objects = level.objects[path]
        left_path_side = path[:cut_index]
        right_path_side = path[cut_index:]
        left_side_objects = path_objects[:cut_index]
        right_side_objects = path_objects[cut_index:]

        if extend_left:
            border_support, events = _merge_border(
                merge_map,
                path_objects[0],
                right_side_objects,
                left_path_side,
                right_path_side,
            )
            support_events += events
            support = min(support, border_support)
        if extend_right:
            border_support, events = _merge_border(
                merge_map,
                path_objects[-1],
                left_side_objects[::-1],
                right_path_side[::-1],
                left_path_side[::-1],
            )
            support_events += events
            support = min(support, border_support)

    return support, support_events


def _expand_level(
    level: SearchLevel,
    object_graph: object_type_graph.ObjectTypeGraph,
    pair_seeds: tuple[PairSeed, ...],
) -> SearchLevel:
    entries: list[SearchPath] = []
    objects: dict[TypePath, list[list[ObjectInstance]]] = {}

    for path, _extend_left, _extend_right, cut_index in level.entries:
        path_objects = level.objects[path]
        left_border_objects = path_objects[0]
        right_border_objects = path_objects[-1]

        if left_border_objects:
            for extension_type in object_graph.get_neighbors(path[0]):
                new_path = (extension_type, *path)
                entries.append(SearchPath(new_path, True, False, cut_index + 1))
                objects[new_path] = [
                    _extension_objects(
                        left_border_objects,
                        path[0],
                        extension_type,
                        pair_seeds,
                    ),
                    *path_objects,
                ]
        if right_border_objects:
            for extension_type in object_graph.get_neighbors(path[-1]):
                new_path = (*path, extension_type)
                entries.append(SearchPath(new_path, False, True, cut_index))
                objects[new_path] = [
                    *path_objects,
                    _extension_objects(
                        right_border_objects,
                        path[-1],
                        extension_type,
                        pair_seeds[::-1],
                    ),
                ]

    return SearchLevel(entries=entries, objects=objects)


def compute_global_support(
    left_object: ObjectInstance,
    right_object: ObjectInstance,
    object_graph: object_type_graph.ObjectTypeGraph,
) -> GlobalSupport:
    left_object_type = left_object.object_type
    right_object_type = right_object.object_type
    depth = left_object.context.object_relationship_depth
    path: TypePath = (left_object_type, right_object_type)
    level = SearchLevel(
        entries=[SearchPath(path, True, True, 1)],
        objects={path: [[left_object], [right_object]]},
    )
    global_support = 1.0
    support_events = 0.0
    merge_map: MergeMap = {}

    # Reaching the pair from one end again closes it into a cycle, which the
    # walk over ``global_model`` cannot see on its own.
    pair_seeds: tuple[PairSeed, ...] = (
        (right_object_type, left_object, right_object),
        (left_object_type, right_object, left_object),
    )

    for current_depth in range(1, depth + 1):
        support, events = _score_level(level, merge_map)
        support_events += events
        global_support = min(global_support, support)

        if current_depth < depth:
            level = _expand_level(level, object_graph, pair_seeds)

    if support_events == 0:
        raise ValueError(
            f"No support distribution covers a connection between"
            f" '{left_object_type}' and '{right_object_type}'"
        )
    return GlobalSupport(support=global_support, merge_map=merge_map)


def compute_element_support(
    object_instance: ObjectInstance,
    other_side_objects: list[list[ObjectInstance]],
    this_path_side: TypePath,
    other_path_side: TypePath,
) -> tuple[float, float]:
    object_type = object_instance.object_type
    support_distributions = object_instance.context.support_distributions
    element_support = 1.0
    event_count: float = 0.0
    for step, _other_type in enumerate(other_path_side):
        depth = len(this_path_side) + step
        subpath = tuple(
            list(this_path_side) + list(other_path_side[: (step + 1)])
        )
        current_objects = other_side_objects[step]
        current_model = object_instance.global_model[depth][subpath]
        current_number_at_object = len(current_model)
        additions = len(
            [
                any_object
                for any_object in current_objects
                if any_object not in current_model
            ]
        )
        additions_support = 1.0
        for addition in range(additions):
            if subpath not in support_distributions[object_type]:
                continue
            event_count += 1
            additions_support = additions_support * support_distributions[
                object_type
            ][subpath].get_support(current_number_at_object + addition + 1)
        element_support = min(element_support, additions_support)
    return element_support, event_count


def update_merge_map(
    merge_map: MergeMap,
    object_instance: ObjectInstance,
    other_side_objects: list[list[ObjectInstance]],
    this_path_side: TypePath,
    other_path_side: TypePath,
) -> None:
    for step, _object_type in enumerate(other_path_side):
        depth = len(this_path_side) + step
        subpath = tuple(
            list(this_path_side) + list(other_path_side[: (step + 1)])
        )
        reversed_subpath = subpath[::-1]
        current_objects = other_side_objects[step]
        additions = [
            any_object
            for any_object in current_objects
            if any_object not in object_instance.global_model[depth][subpath]
        ]
        reached = merge_map.setdefault(object_instance, {})
        reached[subpath] = list(
            dict.fromkeys(reached.get(subpath, []) + additions)
        )
        for addition in additions:
            reached_back = merge_map.setdefault(addition, {})
            reached_back[reversed_subpath] = list(
                dict.fromkeys(
                    [object_instance, *reached_back.get(reversed_subpath, [])]
                )
            )


def compute_emit_support(
    existing_object: ObjectInstance,
    new_object: ObjectInstance,
) -> float:
    existing_type = existing_object.object_type
    new_type = new_object.object_type
    support_distributions = existing_object.context.support_distributions
    depth = 1
    if (
        existing_object
        in new_object.global_model[depth][(new_type, existing_type)]
    ):
        return 1.0
    support_for_new_at_old = 1.0
    number_of_new_at_old = len(
        existing_object.global_model[depth][(existing_type, new_type)]
    )
    if (existing_type, new_type) in support_distributions[existing_type]:
        support_for_new_at_old = support_distributions[existing_type][
            (existing_type, new_type)
        ].get_support(number_of_new_at_old + 1)
    support_for_old_at_new = 1.0
    number_of_old_at_new = len(
        new_object.global_model[depth][(new_type, existing_type)]
    )
    if (new_type, existing_type) in support_distributions[new_type]:
        support_for_old_at_new = support_distributions[new_type][
            (new_type, existing_type)
        ].get_support(number_of_old_at_new + 1)
    return min(support_for_old_at_new, support_for_new_at_old)
