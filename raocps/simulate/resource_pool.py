import dataclasses
import datetime
import random

from raocps.model import resource_profiles


@dataclasses.dataclass(frozen=True)
class PartialAssignment:
    assigned: dict[str, list[str]]
    outstanding: dict[str, int]
    #: The resource the rest were chosen around. ``None`` means nothing could
    #: be assigned and the activity has to wait.
    anchor: tuple[str, str] | None


@dataclasses.dataclass
class Resource:
    object_id: str
    resource_type: str
    capabilities: dict[str, list[float]]
    calendar: dict[tuple[str, str], bool] = dataclasses.field(
        default_factory=dict
    )
    partners: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    available: bool = True


def could_have_enough_partners(
    partners: dict[str, list[str]],
    requirements: dict[str, int],
    self_type: str | None = None,
) -> bool:
    for resource_type, needed in requirements.items():
        available = len(partners.get(resource_type, []))
        if self_type is not None and resource_type == self_type:
            available += 1
        if available < needed:
            return False
    return True


class ResourcePool:
    def __init__(
        self,
        profiles: dict[str, dict[str, resource_profiles.ResourceProfile]],
        simulation_start: datetime.datetime,
        calendar_granularity: resource_profiles.CalendarGranularity,
    ) -> None:
        resource_profiles.check_granularity(profiles, calendar_granularity)

        self.resources: dict[str, Resource] = {}
        self.simulation_start = simulation_start
        self.calendar_granularity = calendar_granularity

        for resource_type, ids in profiles.items():
            for resource_id, profile in ids.items():
                calendar = {
                    resource_profiles.decode_slot_key(slot_key): slot_hours
                    for slot_key, slot_hours in profile.get(
                        "calendar", {}
                    ).items()
                }
                self.resources[resource_id] = Resource(
                    object_id=resource_id,
                    capabilities=profile["capabilities"],
                    calendar=calendar,
                    partners=profile.get("partners", {}),
                    resource_type=resource_type,
                )

    def __len__(self) -> int:
        return len(self.resources)

    def __getitem__(self, resource_id: str) -> Resource:
        return self.resources[resource_id]

    def __contains__(self, resource_id: str) -> bool:
        return resource_id in self.resources

    def _candidate_pools(
        self,
        activity: str,
        requirements: dict[str, int],
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        # Returned in a stable order, plus a shuffled copy of each that
        # partner lookups test against, so a run does not always fall back on
        # the same resources.
        available: dict[str, list[str]] = {}
        for resource_type in requirements:
            candidates: list[str] = []
            for resource_id, resource in self.resources.items():
                if (
                    resource.resource_type == resource_type
                    and resource.available
                    and activity in resource.capabilities
                    and could_have_enough_partners(
                        resource.partners, requirements, resource.resource_type
                    )
                ):
                    candidates.append(resource_id)
            available[resource_type] = sorted(candidates)

        available_sets: dict[str, list[str]] = {}
        for resource_type, candidates in available.items():
            shuffled = list(candidates)
            random.shuffle(shuffled)
            available_sets[resource_type] = shuffled

        return available, available_sets

    def _anchor_pools(
        self,
        anchor: str,
        requirements: dict[str, int],
        anchor_type: str,
        available_sets: dict[str, list[str]],
    ) -> list[tuple[str, list[str], int]]:
        partners = self.resources[anchor].partners
        pools: list[tuple[str, list[str], int]] = []
        for resource_type in requirements:
            # The anchor covers one resource of its own type, so that
            # requirement is one lower than the activity asks for.
            needed = requirements[resource_type]
            if resource_type == anchor_type:
                needed -= 1
            pool = sorted(
                partner
                for partner in partners.get(resource_type, [])
                if partner in available_sets[resource_type]
            )
            pools.append((resource_type, pool, needed))
        return pools

    def _assign_around_anchors(
        self,
        activity: str,
        requirements: dict[str, int],
        *,
        allow_partial: bool,
    ) -> PartialAssignment | None:
        available, available_sets = self._candidate_pools(
            activity, requirements
        )
        anchor_type = next(iter(requirements))

        best: PartialAssignment | None = None
        for anchor in available[anchor_type]:
            assigned: dict[str, list[str]] = {}
            outstanding: dict[str, int] = {}
            complete = True

            for resource_type, pool, needed in self._anchor_pools(
                anchor, requirements, anchor_type, available_sets
            ):
                if len(pool) < needed and not allow_partial:
                    complete = False
                    break
                take = min(needed, len(pool)) if allow_partial else needed
                assigned[resource_type] = (
                    random.sample(pool, take) if take else []
                )
                if resource_type == anchor_type:
                    assigned[resource_type].append(anchor)
                outstanding[resource_type] = requirements[resource_type] - len(
                    assigned[resource_type]
                )

            if not complete:
                continue

            candidate = PartialAssignment(
                assigned=assigned,
                outstanding=outstanding,
                anchor=(anchor_type, anchor),
            )
            if not allow_partial:
                return candidate
            if best is None or sum(outstanding.values()) < sum(
                best.outstanding.values()
            ):
                best = candidate

        return best

    def find_available(
        self,
        activity: str,
        requirements: dict[str, int],
    ) -> dict[str, list[str]] | None:
        if not requirements:
            return {}
        found = self._assign_around_anchors(
            activity, requirements, allow_partial=False
        )
        return found.assigned if found is not None else None

    def reserve(self, resources: dict[str, list[str]]) -> None:
        for resource_ids in resources.values():
            for resource_id in resource_ids:
                self.resources[resource_id].available = False

    def find_and_assign_partial(
        self,
        activity: str,
        requirements: dict[str, int],
    ) -> PartialAssignment:
        best = self._assign_around_anchors(
            activity, requirements, allow_partial=True
        )
        if best is not None:
            return best
        return PartialAssignment(
            assigned={}, outstanding=requirements, anchor=None
        )


# A logged activity has to take some time. The activity it waits for finishes at
# the instant this one becomes enabled, since silent transitions and gates are
# instantaneous, so a duration of zero would put cause and effect on the same
# timestamp and leave the object's trace unordered where it is a sequence.
# Activities on parallel branches may still coincide, which is what tells a
# miner reading the log back that they are concurrent.
#
# Floored on the way out rather than on ``raw_duration``: a second of *working*
# time would advance to the next open calendar slot instead, quantising events
# onto slot boundaries.
MINIMUM_ACTIVITY_DURATION = 1.0


def draw_duration(
    resource_pool: ResourcePool,
    activity: str,
    assigned: dict[str, list[str]],
    current_time: float,
) -> float:
    resource_ids = [
        resource_id
        for type_resource_ids in assigned.values()
        for resource_id in type_resource_ids
    ]
    durations: list[float] = []
    for resource_id in resource_ids:
        times = resource_pool[resource_id].capabilities.get(activity, [])
        if times:
            durations.append(random.choice(times))
    if not durations:
        times = resource_pool[
            resource_profiles.DEFAULT_RESOURCE
        ].capabilities.get(activity, [])
        drawn = random.choice(times) if times else 0.0
        return max(MINIMUM_ACTIVITY_DURATION, drawn)
    raw_duration = sum(durations) / len(durations)

    def all_available(slot_key: resource_profiles.SlotKey) -> bool:
        return all(
            resource_pool[resource_id].calendar.get(slot_key, False)
            for resource_id in resource_ids
        )

    start_datetime = datetime.datetime.fromtimestamp(current_time, datetime.UTC)
    end_datetime = resource_profiles.advance_working(
        start_datetime,
        raw_duration,
        resource_pool.calendar_granularity,
        all_available,
    )
    return max(
        MINIMUM_ACTIVITY_DURATION,
        (end_datetime - start_datetime).total_seconds(),
    )
