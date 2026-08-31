# Our own nets rather than pm4py's: pm4py hashes its nodes by ``id(self)``, so
# collections of them iterate in memory order and make a run irreproducible.
# Here nodes reference each other by id, which cannot exhibit that.

import collections
import dataclasses
import typing as t

import pydantic

#: Transitions are numbered rather than named: pm4py names them with uuid4.
TRANSITION_ID = "t{:04d}"


class Transition(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    id: str
    #: ``None`` for a silent transition, which fires without emitting an event.
    activity: str | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    @property
    def is_silent(self) -> bool:
        return self.activity is None

    @property
    def event_type(self) -> str:
        return self.activity if self.activity is not None else self.id


class Place(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    id: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    @property
    def is_sink(self) -> bool:
        return not self.outputs

    @property
    def is_choice(self) -> bool:
        return len(self.outputs) > 1


@dataclasses.dataclass(frozen=True)
class ObjectNet:
    places: tuple[Place, ...]
    transitions: tuple[Transition, ...]
    initial: tuple[str, ...]
    final: tuple[str, ...]
    _by_place: dict[str, Place] = dataclasses.field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _by_transition: dict[str, Transition] = dataclasses.field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _by_event_type: dict[str, tuple[Transition, ...]] = dataclasses.field(
        init=False, repr=False, compare=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        self._by_place.update({place.id: place for place in self.places})
        self._by_transition.update(
            {transition.id: transition for transition in self.transitions}
        )
        by_event_type: dict[str, list[Transition]] = collections.defaultdict(
            list
        )
        for transition in self.transitions:
            by_event_type[transition.event_type].append(transition)
        self._by_event_type.update(
            {
                event_type: tuple(transitions)
                for event_type, transitions in by_event_type.items()
            }
        )

    def place(self, place_id: str) -> Place:
        return self._by_place[place_id]

    def transition(self, transition_id: str) -> Transition:
        return self._by_transition[transition_id]

    def transition_for(self, event_type: str) -> tuple[Transition, ...]:
        return self._by_event_type.get(event_type, ())

    @property
    def place_ids(self) -> tuple[str, ...]:
        return tuple(place.id for place in self.places)

    @property
    def sinks(self) -> tuple[Place, ...]:
        return tuple(place for place in self.places if place.is_sink)

    @property
    def choice_places(self) -> tuple[Place, ...]:
        return tuple(place for place in self.places if place.is_choice)

    def to_dict(self) -> dict[str, t.Any]:
        # Place adjacency is left out: it is implied by the transitions.
        # Sorted by id so the serialisation is canonical even if something
        # upstream handed the net its nodes in an order that is not.
        return {
            "places": sorted(self.place_ids),
            "transitions": [
                transition.model_dump()
                for transition in sorted(self.transitions, key=lambda tr: tr.id)
            ],
            "initial": sorted(self.initial),
            "final": sorted(self.final),
        }

    def with_exit_loop(
        self,
        *,
        activity: str,
        skip_gate_labels: t.Iterable[str],
        exit_gate_label: str,
        place_id: str,
    ) -> "ObjectNet":
        """A copy in which ``exit_gate_label`` cannot fire until the activity
        or one of its skip gates has."""
        feeders = {activity, *skip_gate_labels}
        transitions = [
            transition.model_copy(
                update={
                    "outputs": tuple(sorted((*transition.outputs, place_id)))
                }
            )
            if transition.activity in feeders
            else transition
            for transition in self.transitions
        ]

        exit_transitions = self.transition_for(exit_gate_label)
        if len(exit_transitions) == 0:
            transitions.append(
                Transition(
                    id=self._next_transition_id(),
                    activity=exit_gate_label,
                    inputs=(place_id,),
                    outputs=(),
                )
            )
        elif len(exit_transitions) > 1:
            raise ValueError(
                f"More than one transition for event type '{exit_gate_label}'"
            )
        else:
            exit_transition = exit_transitions[0]
            transitions = [
                transition.model_copy(
                    update={
                        "inputs": tuple(sorted((*transition.inputs, place_id)))
                    }
                )
                if transition.id == exit_transition.id
                else transition
                for transition in transitions
            ]

        ordered = tuple(transitions)
        return ObjectNet(
            places=places_from_transitions(
                [*self.place_ids, place_id], ordered
            ),
            transitions=ordered,
            initial=self.initial,
            final=self.final,
        )

    def _next_transition_id(self) -> str:
        taken = {transition.id for transition in self.transitions}
        index = len(taken)
        while TRANSITION_ID.format(index) in taken:
            index += 1
        return TRANSITION_ID.format(index)

    @classmethod
    def from_dict(cls, data: dict[str, t.Any]) -> "ObjectNet":
        transitions = tuple(
            Transition.model_validate(entry) for entry in data["transitions"]
        )
        return cls(
            places=places_from_transitions(data["places"], transitions),
            transitions=transitions,
            initial=tuple(data["initial"]),
            final=tuple(data["final"]),
        )


def places_from_transitions(
    place_ids: t.Iterable[str], transitions: tuple[Transition, ...]
) -> tuple[Place, ...]:
    """Derive place adjacency, so it cannot contradict the transitions."""
    inputs: dict[str, list[str]] = collections.defaultdict(list)
    outputs: dict[str, list[str]] = collections.defaultdict(list)
    for transition in transitions:
        for place_id in transition.inputs:
            outputs[place_id].append(transition.id)
        for place_id in transition.outputs:
            inputs[place_id].append(transition.id)
    return tuple(
        Place(
            id=place_id,
            inputs=tuple(sorted(inputs[place_id])),
            outputs=tuple(sorted(outputs[place_id])),
        )
        for place_id in sorted(place_ids)
    )
