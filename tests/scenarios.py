"""The event logs the pipeline is exercised against.

Defined as data rather than as code so that the golden tests, the invariant
checks and ``main.py`` all drive the pipeline from one description instead of
each keeping its own commented-out block.
"""

import dataclasses
import enum
import typing as t


class Tier(enum.Enum):
    """How expensive a scenario is, and therefore how often it is run."""

    FAST = "fast"
    SLOW = "slow"


@dataclasses.dataclass(frozen=True)
class Generation:
    """Arguments for :func:`raocps.define_generation_parameters`.

    Every field except the seed is optional: leaving one unset keeps whatever
    the pipeline derives from the log itself.
    """

    seed: str = "test"
    object_count: int | None = None
    max_objects: int | None = None
    object_type: str | None = None

    def as_kwargs(self) -> dict[str, t.Any]:
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if (value := getattr(self, field.name)) is not None
        }


@dataclasses.dataclass(frozen=True)
class Scenario:
    name: str
    ocel: str
    tier: Tier
    resource_object_types: tuple[str, ...] = ()
    objects_to_delete: tuple[str, ...] = ()
    events_to_delete: tuple[str, ...] = ()
    generation: Generation = Generation()
    #: How far the schema distributions are measured out from each object type,
    #: a property of the model rather than of the run. ``None`` measures to the
    #: diameter of the object type graph.
    object_relationship_depth: int | None = None
    # Feeding a simulated log back through the pipeline. The deletions are not
    # repeated: those object and event types are already gone from the log the
    # first pass produced.
    second_pass: Generation | None = None
    #: Whether the second pass reads the activity times the first pass recorded
    #: instead of guessing them back from inter-event gaps.
    read_activity_times: bool = False
    #: Keep object types that no event touches, so the model can still account
    #: for objects the log never activates.
    allow_silent_objects: bool = False


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="simple-testset",
        ocel="data/simple-testset.sqlite",
        tier=Tier.FAST,
        resource_object_types=("employee",),
        # The log holds 10 items across 3 packages, so generating a single item
        # left nothing for the schema distributions to be compared against.
        generation=Generation(object_count=10, max_objects=50),
        second_pass=Generation(object_count=10, max_objects=50),
        # The one scenario carrying the activity lifecycle through the round
        # trip, so that reading recorded times is covered as well as guessing
        # them. It has resources, which is what makes the two differ.
        read_activity_times=True,
    ),
    Scenario(
        name="triple-choice",
        ocel="data/triplechoicewithseq.jsonocel",
        tier=Tier.FAST,
        generation=Generation(
            object_count=30,
            max_objects=1000,
            object_type="blue_object",
        ),
        second_pass=Generation(object_count=30, max_objects=1000),
        object_relationship_depth=4,
    ),
    Scenario(
        name="order-management",
        ocel="data/order-management.sqlite",
        tier=Tier.SLOW,
        resource_object_types=("employees",),
        objects_to_delete=("products", "customers"),
        generation=Generation(
            object_count=100,
            max_objects=1000,
            object_type="items",
        ),
        second_pass=Generation(object_count=100, max_objects=1000),
        object_relationship_depth=4,
    ),
    Scenario(
        name="container-logistics",
        ocel="data/container_logistics-denoised.sqlite",
        tier=Tier.SLOW,
        resource_object_types=("Forklift", "Truck", "Vehicle"),
        generation=Generation(
            object_count=3,
            max_objects=1000,
            object_type="Customer Order",
        ),
        second_pass=Generation(object_count=3, max_objects=1000),
        allow_silent_objects=True,
    ),
    Scenario(
        name="running-example",
        ocel="data/running-example.jsonocel",
        tier=Tier.FAST,
        resource_object_types=("buyer", "packer"),
        generation=Generation(object_count=30, object_type="order"),
        second_pass=Generation(object_count=30, object_type="order"),
        allow_silent_objects=True,
    ),
)
