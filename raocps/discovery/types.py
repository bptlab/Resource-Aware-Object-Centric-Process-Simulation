import dataclasses
import typing as t

import pydantic

from raocps.model import branching, petri, synchronization


class LoopExit(pydantic.BaseModel):
    """A loop in one object type that another object type has to wait out."""

    model_config = pydantic.ConfigDict(frozen=True)

    leader_object_type: str
    looper_object_type: str
    activity: str
    exit_gate_leader: list[str]
    skip_gates: tuple[str, ...]
    exit_place: str


class OCPN(t.TypedDict):
    object_types: list[str]
    activities_ot: dict[str, t.Any]
    start_activities: dict[str, t.Any]
    end_activities: dict[str, t.Any]
    edges: dict[str, t.Any]
    petri_nets: t.NotRequired[dict[str, t.Any]]
    double_arcs_on_activity: t.NotRequired[dict[str, dict[str, bool]]]
    token_based_replay_results: t.NotRequired[dict[str, t.Any]]
    synchronization_plans: t.NotRequired[list[t.Any]]
    loop_exits: t.NotRequired[list[LoopExit]]


@dataclasses.dataclass(frozen=True)
class DiscoveryResult:
    # Smaller than OCPN: holding on to the ocdfg intermediates and the replay
    # diagnostics would keep pm4py objects alive past the one place that knows
    # how to handle them.
    nets: dict[str, petri.ObjectNet]
    branching: branching.Branching
    double_arcs: dict[str, dict[str, bool]]
    synchronization_plans: tuple[synchronization.SynchronizationPlan, ...]

    def to_dict(self) -> dict[str, t.Any]:
        return {
            "petri_nets": {
                object_type: net.to_dict()
                for object_type, net in self.nets.items()
            },
            "double_arcs_on_activity": self.double_arcs,
            "synchronization_plans": synchronization.to_list(
                self.synchronization_plans
            ),
        }
