import typing as t

import pydantic

GATE_PREFIX = "sync_gate_"
BRIDGE_PREFIX = "bridge_"


def gate_label(count: int) -> str:
    return f"{GATE_PREFIX}{count}"


def is_gate(label: str | None) -> bool:
    return label is not None and label.startswith(GATE_PREFIX)


def is_bridge(label: str | None) -> bool:
    return label is not None and label.startswith(BRIDGE_PREFIX)


class SynchronizationGate(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    place: str
    #: Driven activities that take a token out, and so have to wait for one.
    driven_consumes: tuple[str, ...]
    #: Driven activities that put one back.
    driven_produces: tuple[str, ...]
    #: Driver activities that release the gate.
    driver_produces: tuple[str, ...]


class SynchronizationPlan(pydantic.BaseModel):
    model_config = pydantic.ConfigDict()

    driver: str
    driven: str
    activity: str
    gates: tuple[SynchronizationGate, ...]


def to_list(
    plans: t.Iterable[SynchronizationPlan],
) -> list[dict[str, t.Any]]:
    return [plan.model_dump() for plan in plans]


def from_list(data: list[dict[str, t.Any]]) -> tuple[SynchronizationPlan, ...]:
    return tuple(SynchronizationPlan.model_validate(entry) for entry in data)
