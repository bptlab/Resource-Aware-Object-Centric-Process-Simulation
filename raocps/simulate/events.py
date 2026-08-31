import heapq

import pydantic

from raocps.model import activity_scope, process_model


class ActivityEvent(pydantic.BaseModel):
    objects: dict[str, list[str]]
    event_type: str


class Event(ActivityEvent):
    id: str
    #: When the objects were ready. Equal to *start_time* unless the activity
    #: then had to wait for a resource, so their difference is that waiting.
    enable_time: float
    start_time: float
    end_time: float
    resources: dict[str, list[str]] = pydantic.Field(default_factory=dict)
    is_silent: bool = False


class PendingActivity(ActivityEvent):
    outstanding: dict[str, int]
    assigned: dict[str, list[str]]
    anchor: tuple[str, str] | None
    timestamp: float


class SyncActivity(ActivityEvent):
    partner_object_type: str


class EventQueue:
    def __init__(self) -> None:
        self.heap: list[tuple[float, str, Event]] = []

    def push(self, event: Event) -> None:
        heapq.heappush(self.heap, (event.end_time, event.id, event))

    def pop(self) -> Event | None:
        if not self.heap:
            return None
        _end_time, _id, event = heapq.heappop(self.heap)
        return event

    def __len__(self) -> int:
        return len(self.heap)


def build_event_id(
    event_type: str,
    objects: dict[str, list[str]],
    known_types: activity_scope.ActivityScopes,
) -> str:
    if event_type == "arrival":
        first_object_ids = next(iter(objects.values()))
        return f"arrival_{first_object_ids[0]}"
    leading = known_types.leading_type_of(event_type)
    if leading is not None and leading in objects:
        object_ids = objects[leading]
        suffix = "_".join(object_ids)
        return f"{event_type}_{suffix}"
    first_object_ids = next(iter(objects.values()))
    return f"{event_type}_{first_object_ids[0]}"


def build_event_queue(
    objects: tuple[process_model.GeneratedObject, ...],
) -> EventQueue:
    queue = EventQueue()
    for generated_object in objects:
        involved = {generated_object.object_type: [generated_object.object_id]}
        queue.push(
            Event(
                id=build_event_id(
                    "arrival", involved, activity_scope.ActivityScopes({})
                ),
                enable_time=generated_object.arrival_time,
                start_time=generated_object.arrival_time,
                end_time=generated_object.arrival_time,
                objects=involved,
                event_type="arrival",
            )
        )
    return queue
