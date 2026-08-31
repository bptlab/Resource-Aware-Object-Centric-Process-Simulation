"""Population-first object generation.

:func:`raocps.generation.generator.generate_object_model` grows the object graph
one link at a time, so how many objects of each type exist is never decided --
it falls out of thousands of local draws. Nothing holds the population to the
mined schema, and the generated cardinalities come out above the mined ones.

This module inverts the order:

1. **Population.** The links across a relation have to come out the same counted
   from either end, so ``n_a * mean(a -> b) == n_b * mean(b -> a)`` and one
   object count fixes every other. Deriving the population instead of letting it
   emerge is what stops two types disagreeing about how many objects of a third
   there are.
2. **Degrees and matching.** Every object's degree is drawn straight from the
   mined cardinalities, the two sides of a relation are made to agree on the
   link total, and a bipartite graph with those degrees is realised. The
   one-step distributions therefore come back by construction, and no object is
   left without a relation the schema requires.
3. **Refinement.** Matching each relation on its own says nothing about how an
   object's neighbours *overlap*, which is what the longer paths measure. A
   double edge swap -- replacing links ``(a1, b1), (a2, b2)`` with
   ``(a1, b2), (a2, b1)`` -- leaves every degree, and so every one-step
   distribution, untouched while moving that overlap. Swaps that bring the
   longer-path distributions closer to the mined ones are kept.

Nothing here assumes a relation has a side of cardinality one: a relation is
many-to-many unless the mined cardinalities happen to say otherwise.

:func:`generate_object_model` takes the same arguments as the incremental
generator's and falls back to it when the mined schema does not pin a
population, so the two are interchangeable.
"""

import collections
import collections.abc
import dataclasses
import datetime
import logging
import random
import time
import typing as t

from raocps.core import artifacts, rng
from raocps.generation import arrivals, parametrization
from raocps.model import (
    activity_scope,
    distributions,
    generation_parameters,
    object_type_graph,
)

logger = logging.getLogger(__name__)

#: Observed cardinalities by object type and by the path they were counted
#: along -- what ``schema-distributions.json`` holds.
type Cardinalities = dict[str, dict[object_type_graph.TypePath, list[int]]]

#: An ordered pair of adjacent object types, keying one direction of a relation.
type TypePair = tuple[str, str]

#: ``links[(a_type, b_type)][a_index]`` is the set of b indices a reaches. Both
#: directions of every relation are held, kept in step with each other.
type Links = dict[TypePair, dict[int, set[int]]]

#: How many candidate partners a single link chooses between. Bounds matching at
#: linear cost in the number of links rather than quadratic in the population.
CANDIDATE_SAMPLE = 64

_EMPTY: frozenset[int] = frozenset()


@dataclasses.dataclass(frozen=True)
class Population:
    """A generated object population and the links between its objects."""

    counts: dict[str, int]
    links: Links


def start_generation(project: artifacts.Project) -> bool:
    """Generate the objects the simulation will run, and save them.

    ``False`` if the mined schema does not pin a population, leaving the objects
    unwritten so the caller can fall back to growing them link by link.
    """
    logger.info("Generating the objects the simulation will run")
    schema = distributions.SchemaDistributions.load(project)
    timing = distributions.TimingDistributions.from_dict(
        project.load(artifacts.DataFile.TIMING_DISTRIBUTIONS)
    )
    attributes = project.load(artifacts.DataFile.OBJECT_ATTRIBUTE_DISTRIBUTIONS)
    object_types = list(schema.root)
    graph = object_type_graph.build_object_type_graph(
        object_types=object_types,
        known_types=activity_scope.ActivityScopes.load(project),
    )
    parameters = generation_parameters.GenerationParameters.load(project)
    components = distributions.ConnectedComponentsStats.load(project)

    objects = generate_object_model(
        parameters,
        parametrization.GeneratorParametrization(
            object_types=object_types,
            schema_distributions=schema,
            object_attribute_distributions=attributes,
            timing_distributions=timing,
        ),
        graph=graph,
        object_types=object_types,
        object_relationship_depth=schema.measured_depth,
        mined_components=components,
    )
    if objects is None:
        return False

    project.save(
        artifacts.DataFile.GENERATED_OBJECTS,
        [
            member.to_json()
            for members in objects.values()
            for member in members
        ],
    )
    return True


def generate_object_model(
    parameters: generation_parameters.GenerationParameters,
    generator_parametrization: parametrization.GeneratorParametrization,
    graph: object_type_graph.ObjectTypeGraph,
    object_types: list[str],
    object_relationship_depth: int,
    mined_components: distributions.ConnectedComponentsStats,
) -> dict[str, list["GeneratedObject"]] | None:
    """Generate the object population the simulation will run.

    ``None`` when the mined schema does not pin a population -- a relation
    measured in only one direction, a type the seed type cannot reach, or no
    relations at all -- leaving the caller to grow the objects link by link
    instead.
    """
    rng.seed_all(parameters.seed)
    cardinalities = mined_cardinalities(generator_parametrization)
    population = derive(
        object_types=object_types,
        graph=graph,
        cardinalities=cardinalities,
        object_type=parameters.object_type,
        object_count=parameters.object_count,
        max_objects=parameters.max_objects,
        raise_on_max_objects=parameters.raise_on_max_objects,
        effort=parameters.refinement_effort,
        patience=parameters.refinement_patience,
        component_size_min_pct=mined_components.component_size_min_pct,
        component_size_max_pct=mined_components.component_size_max_pct,
        mined_component_count=mined_components.component_count,
        mined_component_population=mined_components.component_population,
        # How far the schema was measured is how far the placement is entitled
        # to consult it: the depth lives in the model, not the run.
        cluster_depth=object_relationship_depth,
    )
    if population is None:
        return None

    objects = _instantiate(population, object_types, generator_parametrization)
    arrivals.assign_arrival_times(
        objects,
        seed_type=parameters.object_type,
        independent_arrival_parameters=(
            generator_parametrization.independent_arrival_parameters
        ),
        related_arrival_parameters=generator_parametrization.timing_parameters,
        simulation_start=datetime.datetime.fromisoformat(
            parameters.simulation_start
        ).timestamp(),
    )
    return objects


class GeneratedObject:
    """One generated object and what it is related to.

    Deliberately not the incremental generator's ``ObjectInstance``: most of
    that class is bookkeeping for growing a graph link by link -- which types
    are still open, what each object can reach along which path -- and matching
    has none of those questions. Keeping its own object also keeps this module
    free of an import back into the generator.
    """

    def __init__(
        self,
        object_id: str,
        object_type: str,
        object_types: list[str],
        attributes: dict[str, t.Any],
    ) -> None:
        self.object_id = object_id
        self.object_type = object_type
        self.attributes = attributes
        self.arrival_time: float = 0.0
        #: Every type is present, empty or not, so a reader does not have to
        #: know which relations the schema happened to contain.
        self.related: dict[str, set[GeneratedObject]] = {
            related_type: set() for related_type in object_types
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GeneratedObject):
            return NotImplemented
        return self.object_id == other.object_id

    def __hash__(self) -> int:
        return hash(self.object_id)

    def to_json(self) -> dict[str, t.Any]:
        return {
            "object_id": self.object_id,
            "object_type": self.object_type,
            "attributes": self.attributes,
            "arrival_time": self.arrival_time,
            "related_objects": {
                object_type: [
                    {
                        "object_id": related.object_id,
                        "object_type": related.object_type,
                    }
                    for related in sorted(
                        related_objects, key=lambda related: related.object_id
                    )
                ]
                for object_type, related_objects in self.related.items()
            },
        }


def schedule_component_arrivals(
    components: list[list["GeneratedObject"]],
    *,
    arrival_rate: float,
    object_arrival_rate: float,
    simulation_start: float,
) -> None:
    """Offset each component onto the simulation clock.

    Legacy: superseded by
    :func:`raocps.generation.arrivals.assign_arrival_times`, kept for
    reference.  Spaces components by the mined per-component arrival rate;
    the replacement lets the seed objects' own gaps carry the arrival rate.

    Objects are spaced relative to their own component, and the components are
    spaced so that *objects* arrive at the rate the log was mined for: a
    component of a hundred objects waits a hundred times as long as one holding
    a single object. Spacing every component alike instead makes the length of
    the simulated log a function of how many pieces the graph was cut into, and
    swings the load between a component the size of the log and one the size of
    a case.

    Falls back to the mined per-component rate when the log pinned no
    per-object one -- a single component gives no gap to measure.
    """
    for component in components:
        earliest = min(member.arrival_time for member in component)
        for member in component:
            member.arrival_time -= earliest

    arrival = simulation_start
    for index, component in enumerate(components):
        if index:
            arrival += random.expovariate(
                object_arrival_rate / len(component)
                if object_arrival_rate
                else arrival_rate
            )
        for member in component:
            member.arrival_time += arrival


def mined_cardinalities(
    generator_parametrization: parametrization.GeneratorParametrization,
) -> Cardinalities:
    """The observed cardinalities, before they are turned into supports."""
    return {
        object_type: {
            path: [int(value) for value in parameterization.data]
            for path, parameterization in by_path.items()
        }
        for object_type, by_path in (
            generator_parametrization.cardinality_parameters.items()
        )
    }


def relations(
    object_types: list[str],
    graph: object_type_graph.ObjectTypeGraph,
) -> list[TypePair]:
    """Every relation in the type graph, once, as an ordered pair."""
    found = {
        (min(object_type, neighbor), max(object_type, neighbor))
        for object_type in object_types
        for neighbor in graph.get_neighbors(object_type)
        if neighbor != object_type
    }
    return sorted(found)


def quotas(
    object_types: list[str],
    pairs: list[TypePair],
    cardinalities: Cardinalities,
    object_type: str,
    object_count: int,
) -> dict[str, int] | None:
    """How many objects of each type to generate, or ``None`` if undecidable."""
    means: dict[TypePair, float] = {}
    for left, right in pairs:
        forward = cardinalities.get(left, {}).get((left, right))
        backward = cardinalities.get(right, {}).get((right, left))
        if not forward or not backward:
            logger.info(
                "Relation %s <-> %s was measured in one direction only,"
                " so the population cannot be derived from the schema",
                left,
                right,
            )
            return None
        means[(left, right)] = _mean(forward)
        means[(right, left)] = _mean(backward)

    scale: dict[str, float] = {object_type: float(object_count)}
    queue = collections.deque([object_type])
    while queue:
        current = queue.popleft()
        for pair in pairs:
            for near, far in (pair, pair[::-1]):
                if near != current:
                    continue
                if not means[(far, near)]:
                    return None
                implied = scale[near] * means[(near, far)] / means[(far, near)]
                if far in scale:
                    # A cycle in the type graph reaches the same type twice. The
                    # mined means agree on a real population, so a wide
                    # disagreement means this model will not close exactly.
                    if abs(scale[far] - implied) > 0.05 * max(scale[far], 1.0):
                        logger.warning(
                            "The mined cardinalities imply both %.0f and %.0f"
                            " objects of type '%s'; keeping %.0f",
                            scale[far],
                            implied,
                            far,
                            scale[far],
                        )
                    continue
                scale[far] = implied
                queue.append(far)

    if set(scale) != set(object_types):
        logger.info(
            "Object types %s cannot be reached from '%s' in the type graph",
            sorted(set(object_types) - set(scale)),
            object_type,
        )
        return None
    return {name: max(1, round(value)) for name, value in scale.items()}


def match(
    pairs: list[TypePair],
    counts: dict[str, int],
    cardinalities: Cardinalities,
    cluster_depth: int,
) -> Links:
    """Realise every relation from degrees drawn out of the mined schema.

    Relations are taken in a connected order so that all but the first are
    placed against the structure already there. Realising them independently
    would satisfy every one-step distribution and still scatter each object's
    neighbours across the population, which is what the longer paths measure --
    and a scatter that wide is far past what swapping links can walk back.
    """
    links: Links = {}
    for left, right in _relation_order(pairs):
        if not counts[left] or not counts[right]:
            links[(left, right)] = {i: set() for i in range(counts[left])}
            links[(right, left)] = {i: set() for i in range(counts[right])}
            continue
        degrees_left = _degrees(
            cardinalities[left][(left, right)], counts[left], counts[right]
        )
        degrees_right = _degrees(
            cardinalities[right][(right, left)], counts[right], counts[left]
        )
        _balance(
            degrees_left,
            degrees_right,
            _bounds(cardinalities[left][(left, right)], counts[right]),
            _bounds(cardinalities[right][(right, left)], counts[left]),
        )

        driver, other = _orientation(left, right, links)
        driver_degrees, other_degrees = (
            (degrees_left, degrees_right)
            if driver == left
            else (degrees_right, degrees_left)
        )
        placed = _realise_clustered(
            driver_degrees,
            other_degrees,
            _clusters(
                driver,
                other,
                links,
                cardinalities,
                len(driver_degrees),
                cluster_depth,
            ),
        )

        forward = placed if driver == left else _invert(placed, counts[left])
        links[(left, right)] = forward
        links[(right, left)] = _invert(forward, counts[right])
    return links


def _relation_order(pairs: list[TypePair]) -> list[TypePair]:
    """The relations, ordered so each one touches a type already placed."""
    ordered: list[TypePair] = []
    remaining = list(pairs)
    seen: set[str] = set()
    while remaining:
        pick = next(
            (pair for pair in remaining if seen & set(pair)), remaining[0]
        )
        remaining.remove(pick)
        ordered.append(pick)
        seen |= set(pick)
    return ordered


def _orientation(left: str, right: str, links: Links) -> TypePair:
    """Which side of a relation to place links from.

    The side already linked to something else is the one carrying the structure
    the new links have to respect, so it drives.
    """
    if any(near == left for near, _ in links):
        return left, right
    if any(near == right for near, _ in links):
        return right, left
    return left, right


#: What identifies a group: the mined path it was read off, and the object of
#: that path's first type the group hangs from.
type Group = tuple[object_type_graph.TypePath, int]


def _cluster_paths(
    driver: str,
    other: str,
    links: Links,
    cardinalities: Cardinalities,
    depth: int,
) -> list[object_type_graph.TypePath]:
    """The mined paths that can give a group a target width for this relation.

    A path qualifies when it ends in the relation being placed and every earlier
    relation on it is already placed, since only then can the objects it groups
    together be found in the graph so far.
    """
    found = [
        path
        for by_path in cardinalities.values()
        for path, observed in by_path.items()
        if observed
        and 3 <= len(path) <= depth + 1
        and path[-2:] == (driver, other)
        and all(
            (path[step], path[step + 1]) in links
            for step in range(len(path) - 2)
        )
    ]
    return sorted(found)


def _reached_along(
    path: object_type_graph.TypePath, links: Links
) -> dict[int, set[int]]:
    """For every object of ``path[0]``, the objects of ``path[-1]`` it reaches.

    Every object of the first type gets an entry, empty set included, so that a
    caller drawing per group draws the same number of times however the links
    happen to lie.
    """
    reached = {index: {index} for index in links[(path[0], path[1])]}
    for step in range(len(path) - 1):
        adjacency = links[(path[step], path[step + 1])]
        reached = {
            start: {
                far for near in current for far in adjacency.get(near, _EMPTY)
            }
            for start, current in reached.items()
        }
    return reached


def _clusters(
    driver: str,
    other: str,
    links: Links,
    cardinalities: Cardinalities,
    count: int,
    depth: int,
) -> list[list[tuple[Group, int]]]:
    """For every driver object, the groups it belongs to and their target width.

    A group is one object of an already-placed type together with all the driver
    objects it reaches -- immediately, or along a path of relations already
    placed. The mined path ending ``driver``, ``other`` says how many distinct
    *other* objects that whole group should end up spanning, which is exactly
    the clustering the longer paths measure. Without such a distribution the
    group carries no target and its members are spread as widely as the degrees
    allow.

    *depth* counts steps, as everywhere else. At two, a group is one immediate
    neighbour and its drivers, which is all the mined schema was ever consulted
    for; deeper, the same driver object belongs to several nested groups at once
    -- its document's, and its departure's -- and every one of them carries a
    width the population is steered towards while the links go down.
    """
    grouped: list[list[tuple[Group, int]]] = [[] for _ in range(count)]
    for path in _cluster_paths(driver, other, links, cardinalities, depth):
        observed = cardinalities[path[0]][path]
        for start, members in _reached_along(path[:-1], links).items():
            target = random.choice(observed)
            for member in members:
                if member < count:
                    grouped[member].append(((path, start), target))
    return grouped


def _invert(adjacency: dict[int, set[int]], count: int) -> dict[int, set[int]]:
    inverted: dict[int, set[int]] = {index: set() for index in range(count)}
    for index, others in adjacency.items():
        for other in others:
            inverted[other].add(index)
    return inverted


def refine(
    pairs: list[TypePair],
    counts: dict[str, int],
    cardinalities: Cardinalities,
    links: Links,
    effort: int,
    patience: int,
) -> None:
    """Swap links until the longer-path distributions stop improving.

    *effort* and *patience* have no defaults here on purpose:
    :class:`~raocps.model.generation_parameters.GenerationParameters` is where
    they are set, and a second set of defaults would quietly disagree with it.
    """
    scored = _Scored(counts, cardinalities, links)
    if not scored.tracked:
        return

    # The ceiling has to leave room for the patience to be reached, or a small
    # population can never show that it settled and every run of it reports
    # having run out with the fit still improving.
    budget = max(sum(counts.values()) * effort, patience + 1)

    started = time.monotonic()
    before = scored.distance()
    components = _label_components(counts, links)
    members: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
    for node, label in components.items():
        members[label].append(node)
    accepted = 0
    split = 0
    stale = 0
    proposed = 0
    # Both bounds count proposals rather than seconds, so the same seed and
    # model always give the same population back.
    while proposed < budget and stale < patience:
        proposed += 1
        move = _propose(pairs[random.randrange(len(pairs))], links, components)
        if move is None:
            stale += 1
            continue
        current = scored.distance()
        scored.swap(*move)
        if scored.distance() >= current - 1e-12:
            scored.swap(*_undo(move))
            stale += 1
            continue
        # A swap stays inside one component but can still cut it in two, and
        # arrivals are spaced per component: every split stretches the simulated
        # log, which the next pass mines back as the arrival rate. Checked only
        # once a swap is worth taking, and over the one component it can reach,
        # so the whole graph is never walked.
        if not _connected(members[components[(move[0], move[2])]], links):
            scored.swap(*_undo(move))
            split += 1
            stale += 1
            continue
        accepted += 1
        stale = 0

    after = scored.distance()
    elapsed = time.monotonic() - started
    converged = stale >= patience
    # Wall-clock time only ever reaches the log: the stopping rule counts
    # proposals, so the result does not depend on how fast the machine is.
    logger.info(
        "Fitted the object graph to the mined schema in %.1fs:"
        " %d swaps taken out of %d proposals tried (of %d allowed),"
        " %d refused for splitting a component,"
        " schema distance %.4f -> %.4f (%+.1f%%)",
        elapsed,
        accepted,
        proposed,
        budget,
        split,
        before,
        after,
        (after / before - 1) * 100 if before else 0.0,
    )
    if converged:
        logger.info(
            "The fit settled: %d proposals in a row changed nothing, after"
            " using %.0f%% of the proposals allowed. Raising"
            " refinement_patience fits closer for steeply more time",
            patience,
            100 * proposed / budget,
        )
    else:
        logger.warning(
            "Ran out of proposals with the fit still improving. Raise"
            " refinement_effort above %d to let it finish, or accept that the"
            " generated schema stays %.4f away from the mined one",
            effort,
            after,
        )


def derive(
    object_types: list[str],
    graph: object_type_graph.ObjectTypeGraph,
    cardinalities: Cardinalities,
    object_type: str,
    object_count: int,
    max_objects: int,
    raise_on_max_objects: bool,
    effort: int,
    patience: int,
    component_size_min_pct: float,
    component_size_max_pct: float,
    mined_component_count: int,
    mined_component_population: int,
    cluster_depth: int,
) -> Population | None:
    """Quota, match and refine, or ``None`` if the schema cannot drive it."""
    pairs = relations(object_types, graph)
    if not pairs:
        return None
    counts = quotas(
        object_types, pairs, cardinalities, object_type, object_count
    )
    if counts is None:
        return None

    # Fixed to the log's own population, not to whatever population this run
    # generates: a component is one case of the process, which is roughly the
    # same size whether ten cases are generated or ten thousand. Sizing it as
    # a share of the run's own total instead would grow it right along with
    # the population, reproducing the very blow-up this bound exists to
    # prevent. Expressed the other way round: as the generated total grows
    # past the log's, the *share* of it one component now claims keeps
    # shrinking, which is exactly what keeps its absolute size still.
    size_min = max(
        1, round(component_size_min_pct * mined_component_population)
    )
    size_max = max(
        size_min, round(component_size_max_pct * mined_component_population)
    )

    # Before the ceiling below, so that a request under the floor and over the
    # ceiling is reported as the contradiction it is rather than half-honoured.
    counts = _at_least_one_component(
        counts, size_min, object_type, object_count
    )

    total = sum(counts.values())
    if total > max_objects:
        if raise_on_max_objects:
            raise ValueError(
                f"The schema implies {total} objects for {object_count} of"
                f" '{object_type}', over the limit of {max_objects}"
            )
        counts = {
            name: max(1, round(value * max_objects / total))
            for name, value in counts.items()
        }
        total = sum(counts.values())
        logger.warning(
            "Scaled the population down to the limit of %d objects", max_objects
        )

    blocks = _blocks(
        counts, size_min, size_max, _requirements(pairs, cardinalities)
    )
    # Blocking can drop an object that no component could hold, so what the
    # blocks add up to is the population -- not what the quotas asked for.
    counts = {
        object_type: sum(block.get(object_type, 0) for block in blocks)
        for object_type in counts
    }
    _report_components(
        blocks,
        size_min,
        size_max,
        mined_component_count,
        mined_component_population,
    )
    links = _match_in_blocks(
        pairs, counts, blocks, cardinalities, cluster_depth
    )
    # Swaps are already confined to one component, so refining the whole
    # population at once cannot join two blocks back together.
    refine(pairs, counts, cardinalities, links, effort, patience)
    return Population(counts=counts, links=links)


def _at_least_one_component(
    counts: dict[str, int],
    size_min: int,
    object_type: str,
    object_count: int,
) -> dict[str, int]:
    """*counts*, raised until they add up to at least one whole component.

    A component is one case of the process -- an order with its items, a
    departure with its containers -- and cases are indivisible. A population
    below the smallest size a real case ever came in cannot be a fraction of
    one, only objects no case can complete: a handling unit with no container
    to be loaded into. The count asked for is raised to fit one whole
    component instead, which is not what the caller asked for and is
    therefore said out loud.
    """
    total = sum(counts.values())
    if total >= size_min:
        return counts

    scale = size_min / total
    raised = {
        name: max(1, round(count * scale)) for name, count in counts.items()
    }
    logger.warning(
        "The %d objects of '%s' asked for imply a population of %d, under the"
        " smallest component size the log held (%d objects): raising it to"
        " %d, %d of '%s', since a component cannot be generated in part",
        object_count,
        object_type,
        total,
        size_min,
        sum(raised.values()),
        raised[object_type],
        object_type,
    )
    return raised


@dataclasses.dataclass(frozen=True)
class Requirement:
    """A relation no object of *near* may be left without.

    Every *near* object needs at least *minimum* objects of type *far*, and one
    *far* object can serve at most *fan_out* of them: a degree is never drawn
    above the largest one ever observed, so that ceiling is what bounds how many
    links the partners inside a block can absorb between them.
    """

    near: str
    far: str
    minimum: int
    fan_out: int

    def servable(self, block: dict[str, int]) -> int:
        """How many *near* objects the *far* objects in *block* can satisfy.

        Partners being present is not enough: eleven containers each needing a
        transport document cannot be matched against one document that was never
        seen holding more than five, however the links inside are drawn.
        """
        partners = block.get(self.far, 0)
        if partners < self.minimum:
            return 0
        return partners * self.fan_out // self.minimum

    def surplus(self, block: dict[str, int]) -> int:
        """How many *near* objects *block* holds beyond what it can satisfy."""
        return max(0, block.get(self.near, 0) - self.servable(block))


def _requirements(
    pairs: list[TypePair], cardinalities: Cardinalities
) -> list[Requirement]:
    """The relations a block may not leave an object of the first type without.

    Both directions of the relation have to have been measured for the pair to
    carry a requirement at all, and :func:`quotas` has already given up on a
    schema where one of them was not.
    """
    needed = []
    for pair in pairs:
        for near, far in (pair, pair[::-1]):
            observed = cardinalities.get(near, {}).get((near, far))
            opposite = cardinalities.get(far, {}).get((far, near))
            if observed and opposite and min(observed) >= 1:
                needed.append(
                    Requirement(
                        near=near,
                        far=far,
                        minimum=min(observed),
                        fan_out=max(opposite),
                    )
                )
    return needed


def _target_sizes(total: int, size_min: int, size_max: int) -> tuple[int, int]:
    """The block-size range to draw from, clamped to a sane order and floor."""
    low = max(1, min(size_min, size_max, total))
    high = max(low, min(size_max, total))
    return low, high


def _blocks(
    counts: dict[str, int],
    size_min: int,
    size_max: int,
    requirements: list[Requirement],
) -> list[dict[str, int]]:
    """Split the population into blocks sized within *size_min*/*size_max*.

    Matching the whole population as one graph satisfies every cardinality and
    still leaves nearly all of it in a single connected component. Simulation
    cost grows with the size of the largest component rather than with the
    population, so one component holding everything is what makes a large run
    look like it has hung.

    A block's *size* is the only thing targeted here, drawn uniformly between
    the two bounds; its *composition* is left entirely to matching, which
    already draws the links inside a block from the schema's own cardinality
    and path distributions. Earlier this instead drew whole shapes literally
    observed in the log, which reproduced their sizes faithfully but confined
    every generated component's composition to one the log happened to
    contain -- ruling out, for instance, a package of five items when the log
    never held one, however well the schema's marginals would otherwise support
    it. Only the remainder left when a block's mix cannot serve itself has to be
    repaired, in :func:`_rehouse`.
    """
    total = sum(counts.values())
    if total <= 0:
        return []
    low, high = _target_sizes(total, size_min, size_max)

    remaining = dict(counts)
    blocks: list[dict[str, int]] = []
    while sum(remaining.values()) > 0:
        left = sum(remaining.values())
        if left <= high:
            blocks.append(dict(remaining))
            break
        target = min(random.randint(low, high), left)
        block = _proportional_share(remaining, target)
        blocks.append(block)
        for object_type, taken in block.items():
            remaining[object_type] -= taken

    return _rehouse(blocks, requirements)


def _proportional_share(
    remaining: dict[str, int], target: int
) -> dict[str, int]:
    """*target* objects out of *remaining*, split in the same proportion.

    Rounding every type's share independently can miss the target by a few
    objects either way; the largest-remainder method spends or reclaims the
    difference on the types its own rounding distorted least.
    """
    total = sum(remaining.values())
    if total <= 0:
        return dict.fromkeys(remaining, 0)
    exact = {
        object_type: target * count / total
        for object_type, count in remaining.items()
    }
    block = {
        object_type: min(remaining[object_type], int(value))
        for object_type, value in exact.items()
    }
    shortfall = target - sum(block.values())
    for object_type in sorted(
        remaining,
        key=lambda object_type: exact[object_type] - block[object_type],
        reverse=True,
    ):
        if shortfall <= 0:
            break
        if block[object_type] < remaining[object_type]:
            block[object_type] += 1
            shortfall -= 1
    return block


def _rehouse(
    blocks: list[dict[str, int]],
    requirements: list[Requirement],
) -> list[dict[str, int]]:
    """Make every block matchable, in the order that costs the least.

    Three remedies, each tried only where the one before it cannot help:

    1. **Relocate** single objects into a block with room for them. Both the
       population and the spread of component sizes survive, and this is what
       handles a block holding more of a type than its partners can serve.
    2. **Fold** a block that cannot satisfy itself whatever it sheds into
       another one. Two items and the package that needs three are servable
       nowhere on their own: relocating the package adds demand to its
       destination without the supply to meet it, while folding brings its items
       along, and six items support two packages where four could not. The
       population survives; one component comes out larger than any observed.
    3. **Drop** what is left when there is nothing to fold into.

    Folding was once the first answer rather than the last, and being the only
    remedy it grew a component past anything the log held whenever a remainder
    did not fit -- and could only ever grow one, since nothing splits a
    component again, so the clumping compounded over a mine-and-simulate round
    trip. Last in the order, it fires only where the alternative is returning
    fewer objects than were asked for.
    """
    blocks = [dict(block) for block in blocks]
    moved: collections.Counter[str] = collections.Counter()
    # Bounded, so that two blocks cannot trade the same objects forever.
    for _ in range(len(blocks)):
        if not _relocate(blocks, requirements, moved):
            break
    folded = _fold_unservable(blocks, requirements)
    dropped = _drop_unservable(blocks, requirements)

    if moved:
        logger.info(
            "Moved %d objects into a component with room for them: %s",
            sum(moved.values()),
            dict(sorted(moved.items())),
        )
    if folded:
        logger.info(
            "Folded %d component(s) that nothing could rehouse into a"
            " neighbour, which is why one comes out larger than any observed",
            folded,
        )
    if dropped:
        logger.warning(
            "Discarded %d objects no component could hold: %s. The population"
            " comes out that much short of what the schema implied",
            sum(dropped.values()),
            dict(sorted(dropped.items())),
        )
    return [block for block in blocks if any(block.values())]


def _room(requirement: Requirement, block: dict[str, int]) -> int:
    """How many more *near* objects *block* could take on."""
    return max(0, requirement.servable(block) - block.get(requirement.near, 0))


def _relocate(
    blocks: list[dict[str, int]],
    requirements: list[Requirement],
    moved: collections.Counter[str],
) -> bool:
    """One pass of rehousing unservable objects. ``True`` if anything moved."""
    any_moved = False
    for requirement in requirements:
        for block in blocks:
            surplus = requirement.surplus(block)
            # Emptiest first, so that a remainder spreads itself over the
            # components that can take it rather than piling into whichever
            # one comes first and growing past any component observed.
            for other in sorted(
                (other for other in blocks if other is not block),
                key=lambda other: -_room(requirement, other),
            ):
                if not surplus:
                    break
                take = min(surplus, _room(requirement, other))
                if take <= 0:
                    continue
                block[requirement.near] -= take
                other[requirement.near] += take
                moved[requirement.near] += take
                surplus -= take
                any_moved = True
    return any_moved


def _unservable(block: dict[str, int], requirements: list[Requirement]) -> bool:
    return any(requirement.surplus(block) for requirement in requirements)


def _fold_unservable(
    blocks: list[dict[str, int]], requirements: list[Requirement]
) -> int:
    """Fold each block that still cannot satisfy itself into the smallest one.

    The smallest, so that the component this grows is the one it distorts least.
    Folding can leave its host unservable in turn, which the loop then folds
    onwards; it terminates because every fold removes a block.
    """
    folded = 0
    while len(blocks) > 1:
        broken = next(
            (block for block in blocks if _unservable(block, requirements)),
            None,
        )
        if broken is None:
            break
        blocks.remove(broken)
        host = min(blocks, key=lambda block: sum(block.values()))
        for object_type, count in broken.items():
            host[object_type] = host.get(object_type, 0) + count
        folded += 1
    return folded


def _drop_unservable(
    blocks: list[dict[str, int]], requirements: list[Requirement]
) -> collections.Counter[str]:
    """Remove what no block can serve, until every block is matchable.

    Dropping an object thins out the partners of some other type, so this
    repeats until a pass finds nothing left to drop. It terminates because every
    pass that changes anything removes at least one object.
    """
    dropped: collections.Counter[str] = collections.Counter()
    while True:
        found = False
        for requirement in requirements:
            for block in blocks:
                surplus = requirement.surplus(block)
                if not surplus:
                    continue
                block[requirement.near] -= surplus
                dropped[requirement.near] += surplus
                found = True
        if not found:
            return dropped


def _report_components(
    blocks: list[dict[str, int]],
    size_min: int,
    size_max: int,
    mined_component_count: int,
    mined_component_population: int,
) -> None:
    """Log the component structure beside the one that was mined.

    Blocking is the only thing that decides it and nothing downstream can put it
    right, so the numbers belong where a run can be judged on them.
    """
    sizes = [sum(block.values()) for block in blocks]
    logger.info(
        "Matching %d objects as %d components, largest %d (%.0f%% of the"
        " population), targeted between %d and %d objects each; the log held"
        " %d components across %d objects",
        sum(sizes),
        len(sizes),
        max(sizes, default=0),
        100 * max(sizes, default=0) / (sum(sizes) or 1),
        size_min,
        size_max,
        mined_component_count,
        mined_component_population,
    )


def _match_in_blocks(
    pairs: list[TypePair],
    counts: dict[str, int],
    blocks: list[dict[str, int]],
    cardinalities: Cardinalities,
    cluster_depth: int,
) -> Links:
    """Match each block on its own, then read the blocks as one population."""
    links: Links = {
        (near, far): {index: set() for index in range(counts[near])}
        for near, far in [*pairs, *(pair[::-1] for pair in pairs)]
    }
    offsets = dict.fromkeys(counts, 0)
    joined = 0
    for block in blocks:
        placed = match(pairs, block, cardinalities, cluster_depth)
        joined += _join_block(pairs, block, placed)
        for (near, far), adjacency in placed.items():
            for index, others in adjacency.items():
                links[(near, far)][offsets[near] + index] = {
                    offsets[far] + other for other in others
                }
        for object_type, taken in block.items():
            offsets[object_type] += taken
    if joined:
        logger.info(
            "Joined %d pieces that matching left blocks split into, across %d"
            " blocks",
            joined,
            len(blocks),
        )
    return links


def _instantiate(
    population: Population,
    object_types: list[str],
    generator_parametrization: parametrization.GeneratorParametrization,
) -> dict[str, list[GeneratedObject]]:
    """Build the objects and link them as the match says."""
    attributes = generator_parametrization.attribute_parameters
    objects: dict[str, list[GeneratedObject]] = {
        object_type: [
            GeneratedObject(
                object_id=f"{object_type}_{index + 1}",
                object_type=object_type,
                object_types=object_types,
                attributes={
                    label: distribution.draw()
                    for label, distribution in attributes.get(
                        object_type, {}
                    ).items()
                },
            )
            for index in range(population.counts.get(object_type, 0))
        ]
        for object_type in object_types
    }
    for (near, far), adjacency in population.links.items():
        for index, others in adjacency.items():
            for other in others:
                objects[near][index].related[far].add(objects[far][other])
    return objects


def _assign_arrival_times(
    components: list[list[GeneratedObject]],
    parameters: generation_parameters.GenerationParameters,
    generator_parametrization: parametrization.GeneratorParametrization,
) -> None:
    """Space objects inside a component by the mined relative delays.

    Legacy: superseded by
    :func:`raocps.generation.arrivals.assign_arrival_times`, kept for
    reference.  Walks the offsets outwards from a component's root; the
    replacement has the seeds carry the timeline instead and reads the
    distributions in the correct direction.
    """
    delays = generator_parametrization.timing_parameters
    for component in components:
        root = next(
            (
                member
                for member in component
                if member.object_type == parameters.object_type
            ),
            component[0],
        )
        root.arrival_time = 0.0
        seen = {root.object_id}
        queue = collections.deque([root])
        while queue:
            current = queue.popleft()
            for related_type in sorted(current.related):
                distribution = delays.get(current.object_type, {}).get(
                    related_type
                )
                for neighbor in sorted(
                    current.related[related_type],
                    key=lambda member: member.object_id,
                ):
                    if neighbor.object_id in seen:
                        continue
                    seen.add(neighbor.object_id)
                    drawn = distribution.draw() if distribution else 0.0
                    offset = (
                        float(drawn) if isinstance(drawn, int | float) else 0.0
                    )
                    neighbor.arrival_time = current.arrival_time + offset
                    queue.append(neighbor)


#: A swap, as :func:`_propose` describes it: the relation, the two objects
#: trading partners, and the partner each one gives up.
type Swap = tuple[str, str, int, int, int, int]


def _apply(move: Swap, links: Links) -> None:
    """Trade two links, with no objective to keep in step with them."""
    left, right, first, second, first_partner, second_partner = move
    forward = links[(left, right)]
    backward = links[(right, left)]
    forward[first].discard(first_partner)
    forward[first].add(second_partner)
    forward[second].discard(second_partner)
    forward[second].add(first_partner)
    backward[first_partner].discard(first)
    backward[first_partner].add(second)
    backward[second_partner].discard(second)
    backward[second_partner].add(first)


def _undo(move: Swap) -> Swap:
    """The swap that puts *move* back.

    Repeating a swap does not undo it -- it would discard a partner the object
    no longer holds and re-add one it already has. The partners have to change
    places instead.
    """
    left, right, first, second, first_partner, second_partner = move
    return (left, right, first, second, second_partner, first_partner)


def _mean(values: t.Sequence[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def _degrees(observed: list[int], count: int, ceiling: int) -> list[int]:
    """*count* degrees drawn from *observed*, none above *ceiling*.

    A degree counts *distinct* neighbours, so it can never exceed how many
    objects of the other type exist -- which bites when a small population is
    generated from a schema mined off a large one.
    """
    return [min(random.choice(observed), ceiling) for _ in range(count)]


def _bounds(observed: list[int], ceiling: int) -> tuple[int, int]:
    """The degrees a side may hold: never outside what was ever observed.

    Balancing has to stay inside the observed range or it invents cardinalities
    the schema rules out -- an item belonging to two orders where every mined
    item belonged to exactly one.
    """
    return min(observed), min(max(observed), ceiling)


def _balance(
    left: list[int],
    right: list[int],
    left_bounds: tuple[int, int],
    right_bounds: tuple[int, int],
) -> None:
    """Nudge two degree sequences onto a common link total.

    Both sides count the same links, so their sums have to agree before any
    bipartite graph with those degrees can exist. Nudging single degrees
    distorts the drawn distributions far less than rescaling all of them, but
    only degrees the schema leaves room to move can be nudged at all.
    """
    for _ in range(50 * (len(left) + len(right))):
        gap = sum(left) - sum(right)
        if not gap:
            return
        grow, grow_bounds = (
            (right, right_bounds) if gap > 0 else (left, left_bounds)
        )
        shrink, shrink_bounds = (
            (left, left_bounds) if gap > 0 else (right, right_bounds)
        )
        index = random.randrange(len(grow))
        if grow[index] < grow_bounds[1]:
            grow[index] += 1
            continue
        index = random.randrange(len(shrink))
        if shrink[index] > shrink_bounds[0]:
            shrink[index] -= 1
    logger.warning(
        "Could not balance the degree sequences within the observed"
        " cardinalities: %d links stay unmatched",
        abs(sum(left) - sum(right)),
    )


def _realise_clustered(
    driver: list[int],
    other: list[int],
    clusters: list[list[tuple[Group, int]]],
) -> dict[int, set[int]]:
    """A bipartite graph whose links cluster the way the mined paths ask.

    Each group keeps the set of *other* objects its members have reached. While
    that set is short of the group's target width the next link prefers an
    object the group has not used, and once the target is met it prefers one the
    group already holds. That is what makes an object's neighbours overlap
    instead of scattering, while the degrees -- and so every one-step
    distribution -- stay exactly as drawn.
    """
    if not any(clusters):
        return _realise(driver, other)

    adjacency: dict[int, set[int]] = {
        index: set() for index in range(len(driver))
    }
    capacity = list(other)
    reached: dict[Group, set[int]] = collections.defaultdict(set)
    available = [index for index, room in enumerate(capacity) if room > 0]

    def group_key(index: int) -> Group:
        groups = clusters[index]
        # An empty path, so that a driver object belonging to no group at all
        # still sorts against one that does instead of comparing str to tuple.
        return min((group for group, _ in groups), default=((), -1))

    order = sorted(
        range(len(driver)),
        key=lambda index: (group_key(index), -driver[index], index),
    )
    shortfall = 0
    for index in order:
        groups = clusters[index]
        for _ in range(driver[index]):
            available = [
                candidate for candidate in available if capacity[candidate] > 0
            ]
            tightest = _tightest(groups, reached)
            held = reached[tightest[0]] if tightest else _EMPTY
            # Every group's partners stay eligible even though only one group
            # steers: narrowing what may be chosen, rather than what is
            # preferred, leaves links with nowhere to go.
            eligible = {
                member for group, _ in groups for member in reached[group]
            }
            # The shortlist is a random sample, so what the groups already hold
            # has to be added to it explicitly. Leaving reuse to chance is what
            # spread a group past its target width.
            candidates = [
                candidate
                for candidate in dict.fromkeys(
                    [
                        *_sample(available, CANDIDATE_SAMPLE),
                        *(
                            member
                            for member in eligible
                            if capacity[member] > 0
                        ),
                    ]
                )
                if candidate not in adjacency[index]
            ]
            if not candidates:
                shortfall += 1
                continue
            widening = tightest is not None and len(held) < tightest[1]
            preferred = [
                candidate
                for candidate in candidates
                if (candidate not in held) is widening
            ]
            chosen = max(
                preferred or candidates,
                key=lambda candidate: capacity[candidate],
            )
            adjacency[index].add(chosen)
            capacity[chosen] -= 1
            for group, _ in groups:
                reached[group].add(chosen)
    if shortfall:
        logger.warning(
            "%d links could not be placed without repeating a neighbour",
            shortfall,
        )
    return adjacency


def _tightest(
    groups: list[tuple[Group, int]], reached: dict[Group, set[int]]
) -> tuple[Group, int] | None:
    """The group of *groups* furthest from the width it was asked for.

    Letting the whole set vote on whether to widen -- take a fresh partner --
    made a group that had overshot its target voiceless: the vote was true while
    *any* group was still short, so a group that had already met its width kept
    on widening on the others' behalf and could never pull back. Every group
    added was one more standing vote to widen, which is why drawing groups from
    deeper paths, where an object belongs to a hundred of them, placed links no
    better than drawing none at all.

    Letting the group furthest from its target decide makes the pressure run
    both ways: one that has overshot pulls towards reuse exactly as one that is
    short pushes towards a fresh partner. The distance is measured relative to
    the target, since the fit weighs every path alike and a group asked for
    forty partners is not more wrong than one asked for three merely for being
    larger.
    """
    return max(
        groups,
        key=lambda entry: (
            abs(len(reached[entry[0]]) - entry[1]) / max(entry[1], 1)
        ),
        default=None,
    )


def _sample(candidates: list[int], limit: int) -> list[int]:
    """At most *limit* candidates, so a link costs the same on any population.

    Scanning every object of the other type per link would make matching
    quadratic; a random shortlist keeps the choice unbiased and the cost flat.
    """
    if len(candidates) <= limit:
        return candidates
    return random.sample(candidates, limit)


def _realise(left: list[int], right: list[int]) -> dict[int, set[int]]:
    """A simple bipartite graph with the given degrees on each side.

    Connecting the object with the largest remaining degree to the objects with
    the largest remaining degrees opposite is the bipartite Havel-Hakimi
    construction: if any graph realises these degrees, this finds one. Ties are
    broken at random so the result is not systematically ordered.
    """
    adjacency: dict[int, set[int]] = {
        index: set() for index in range(len(left))
    }
    remaining = [[degree, index] for index, degree in enumerate(right)]
    shortfall = 0
    for index in sorted(range(len(left)), key=lambda i: (-left[i], i)):
        random.shuffle(remaining)
        remaining.sort(key=lambda entry: -entry[0])
        available = [entry for entry in remaining if entry[0] > 0]
        take = min(left[index], len(available))
        shortfall += left[index] - take
        for entry in available[:take]:
            adjacency[index].add(entry[1])
            entry[0] -= 1
    if shortfall:
        logger.warning(
            "%d links could not be placed without repeating a neighbour",
            shortfall,
        )
    return adjacency


def _join_block(
    pairs: list[TypePair],
    counts: dict[str, int],
    links: Links,
) -> int:
    """Swap links until the block is one component, returning the swaps taken.

    Matching places links to satisfy cardinalities, which does not oblige it to
    leave a block in one piece -- so a run ends up with more components than the
    blocks it drew, and since arrivals are spaced per component the extra ones
    stretch the simulated log.

    Done per block rather than once over the whole population on purpose. The
    objects of one block belong together by construction, so joining them
    reproduces the component the block was drawn from; merging whichever
    components a global pass happened to pick is preferential attachment
    instead -- a random link owner is drawn in proportion to the size of its
    component -- and that grew the largest component from 795 objects to 2299 on
    order-management, against a mined largest of 795.
    """
    labels = _label_components(counts, links)
    sizes = collections.Counter(labels.values())
    joined = 0
    # One swap joins two pieces, so this terminates; it stops early on a piece
    # that shares no relation with any other and so cannot be joined at all.
    while len(sizes) > 1:
        # Smallest first: a stray of two objects belongs to the block's body,
        # not the other way round, and joining it leaves the body's shape alone.
        piece = min(sizes, key=lambda label: (sizes[label], label))
        move = _join_move(pairs, links, labels, piece)
        if move is None:
            break
        _apply(move, links)
        into = labels[(move[0], move[3])]
        for node, label in labels.items():
            if label == piece:
                labels[node] = into
        sizes[into] += sizes.pop(piece)
        joined += 1
    return joined


def _neighbours(
    node: tuple[str, int], links: Links
) -> collections.abc.Iterator[tuple[str, int]]:
    name, index = node
    for (near, far), adjacency in links.items():
        if near != name:
            continue
        for other in adjacency.get(index, _EMPTY):
            yield (far, other)


def _connected(members: list[tuple[str, int]], links: Links) -> bool:
    """Whether *members* still hang together, walked inside that set alone."""
    if len(members) <= 1:
        return True
    inside = set(members)
    seen = {members[0]}
    stack = [members[0]]
    while stack:
        for neighbour in _neighbours(stack.pop(), links):
            if neighbour in inside and neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    return len(seen) == len(inside)


def _label_components(
    counts: dict[str, int], links: Links
) -> dict[tuple[str, int], int]:
    """A component label per object, so swaps can be kept inside one.

    A swap that joined two components would thin out the population the
    simulation schedules arrivals over, which is measured per component. Splits
    are refused in :func:`refine` rather than here, so the labels a run starts
    with stay true for the whole of it.
    """
    parent: dict[tuple[str, int], tuple[str, int]] = {
        (name, index): (name, index)
        for name, count in counts.items()
        for index in range(count)
    }

    def find(node: tuple[str, int]) -> tuple[str, int]:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for (near, far), adjacency in links.items():
        for index, others in adjacency.items():
            for other in others:
                first, second = find((near, index)), find((far, other))
                if first != second:
                    parent[first] = second

    labels: dict[tuple[str, int], int] = {}
    roots: dict[tuple[str, int], int] = {}
    for node in parent:
        labels[node] = roots.setdefault(find(node), len(roots))
    return labels


def _join_move(
    pairs: list[TypePair],
    links: Links,
    labels: dict[tuple[str, int], int],
    piece: int,
) -> Swap | None:
    """A swap that joins the piece labelled *piece* to some other piece.

    Searched from the piece rather than proposed at random: a piece holding two
    objects out of sixty is almost never hit by two random draws, and it is
    exactly the small strays that have to be joined.
    """
    for left, right in random.sample(pairs, len(pairs)):
        forward = links[(left, right)]
        inside: list[int] = []
        outside: list[int] = []
        for index, others in forward.items():
            if others:
                target = inside if labels[(left, index)] == piece else outside
                target.append(index)
        if not inside or not outside:
            continue
        first = inside[random.randrange(len(inside))]
        second = outside[random.randrange(len(outside))]
        only_first = sorted(forward[first] - forward[second])
        only_second = sorted(forward[second] - forward[first])
        if not only_first or not only_second:
            continue
        return (
            left,
            right,
            first,
            second,
            only_first[random.randrange(len(only_first))],
            only_second[random.randrange(len(only_second))],
        )
    return None


def _propose(
    pair: TypePair,
    links: Links,
    components: dict[tuple[str, int], int],
) -> tuple[str, str, int, int, int, int] | None:
    """A double edge swap that keeps the graph simple and components apart.

    The first partner has to belong to the first object only, and the second to
    the second only, or the swap would either do nothing or leave one object
    holding the same neighbour twice.
    """
    left, right = pair
    forward = links[(left, right)]
    owners = [index for index, others in forward.items() if others]
    if len(owners) < 2:
        return None
    first = owners[random.randrange(len(owners))]
    second = owners[random.randrange(len(owners))]
    if (
        first == second
        or components[(left, first)] != components[(left, second)]
    ):
        return None
    only_first = sorted(forward[first] - forward[second])
    only_second = sorted(forward[second] - forward[first])
    if not only_first or not only_second:
        return None
    return (
        left,
        right,
        first,
        second,
        only_first[random.randrange(len(only_first))],
        only_second[random.randrange(len(only_second))],
    )


class _Histogram:
    """A histogram that keeps its own distance to a mined distribution.

    A swap moves a few objects between bins, so the distance is updated from the
    bins that changed rather than recomputed over the whole population.
    """

    def __init__(self, target: dict[int, float], population: int) -> None:
        self.counts: collections.Counter[int] = collections.Counter()
        self.target = target
        self.population = population
        self.distance = 0.0

    def settle(self) -> None:
        self.distance = (
            sum(
                abs(
                    self.counts.get(key, 0) / self.population
                    - self.target.get(key, 0.0)
                )
                for key in set(self.counts) | set(self.target)
            )
            / 2
        )

    def _term(self, key: int) -> float:
        return abs(
            self.counts.get(key, 0) / self.population
            - self.target.get(key, 0.0)
        )

    def move(self, source: int, destination: int) -> None:
        if source == destination:
            return
        before = self._term(source) + self._term(destination)
        self.counts[source] -= 1
        self.counts[destination] += 1
        self.distance += (
            self._term(source) + self._term(destination) - before
        ) / 2


class _Scored:
    """The links, plus every mined path distribution they are judged against.

    Only the objects whose value a swap can have changed are recomputed. Which
    those are is found by walking the path backwards from the swapped objects to
    the path's own starting type, so it holds for a path of any length without
    assuming anything about the relations along it.
    """

    def __init__(
        self,
        counts: dict[str, int],
        cardinalities: Cardinalities,
        links: Links,
    ) -> None:
        self.links = links
        self.tracked: dict[object_type_graph.TypePath, _Histogram] = {}
        self.values: dict[object_type_graph.TypePath, list[int]] = {}

        for object_type, by_path in cardinalities.items():
            if object_type not in counts:
                continue
            for path, observed in by_path.items():
                # A one-step distribution is fixed by the degrees, which a swap
                # preserves, so tracking it would only add a constant.
                if len(path) < 3 or not observed:
                    continue
                # A type every component had to drop comes through with a count
                # of zero, and a histogram over no objects has nothing to say.
                if any(not counts.get(step) for step in path):
                    continue
                values = [
                    self._value(path, index)
                    for index in range(counts[object_type])
                ]
                histogram = _Histogram(_target(observed), counts[object_type])
                histogram.counts.update(values)
                histogram.settle()
                self.tracked[path] = histogram
                self.values[path] = values

    def _value(self, path: object_type_graph.TypePath, index: int) -> int:
        current: set[int] = {index}
        for step in range(len(path) - 1):
            adjacency = self.links.get((path[step], path[step + 1]), {})
            following: set[int] = set()
            for member in current:
                following |= adjacency.get(member, _EMPTY)
            if not following:
                return 0
            current = following
        return len(current)

    def distance(self) -> float:
        return sum(histogram.distance for histogram in self.tracked.values())

    def swap(
        self,
        left: str,
        right: str,
        first: int,
        second: int,
        first_partner: int,
        second_partner: int,
    ) -> None:
        """Trade two links. Undone by :func:`_undo`, not by repeating."""
        changed = {
            left: {first, second},
            right: {first_partner, second_partner},
        }
        relation = {left, right}
        # An object can reach the swapped links in the graph before the swap, or
        # in the graph after it, and either way its value moves. Collecting only
        # the ones reachable afterwards leaves the others holding a stale value,
        # and every later update then moves the wrong histogram bin.
        affected = {
            path: self._affected(path, relation, changed)
            for path in self.tracked
        }

        forward = self.links[(left, right)]
        backward = self.links[(right, left)]
        forward[first].discard(first_partner)
        forward[first].add(second_partner)
        forward[second].discard(second_partner)
        forward[second].add(first_partner)
        backward[first_partner].discard(first)
        backward[first_partner].add(second)
        backward[second_partner].discard(second)
        backward[second_partner].add(first)

        for path, histogram in self.tracked.items():
            for index in affected[path] | self._affected(
                path, relation, changed
            ):
                previous = self.values[path][index]
                current = self._value(path, index)
                if previous != current:
                    self.values[path][index] = current
                    histogram.move(previous, current)

    def _affected(
        self,
        path: object_type_graph.TypePath,
        relation: set[str],
        changed: dict[str, set[int]],
    ) -> set[int]:
        """Objects of ``path[0]`` whose value the swap can have changed."""
        affected: set[int] = set()
        for step in range(len(path) - 1):
            if {path[step], path[step + 1]} != relation:
                continue
            current = set(changed.get(path[step], set()))
            for back in range(step, 0, -1):
                adjacency = self.links.get((path[back], path[back - 1]), {})
                earlier: set[int] = set()
                for member in current:
                    earlier |= adjacency.get(member, _EMPTY)
                if not earlier:
                    current = earlier
                    break
                current = earlier
            affected |= current
        return affected


def _target(observed: list[int]) -> dict[int, float]:
    counts = collections.Counter(observed)
    return {value: count / len(observed) for value, count in counts.items()}
