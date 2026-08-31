import typing as t

from raocps.simulate import events
from raocps.simulate import state as state_module


def _snapshot_event_queue(queue: events.EventQueue) -> list[dict[str, t.Any]]:
    events = []
    for _end_time, _event_id, event in sorted(
        queue.heap, key=lambda queue_entry: queue_entry[0]
    ):
        events.append(event.model_dump())
    return events


def _snapshot_waiting_queue(
    queue: list[events.PendingActivity],
) -> list[dict[str, t.Any]]:
    return [pending.model_dump(exclude={"anchor"}) for pending in queue]


def _snapshot_synchronization_queue(
    queue: list[events.SyncActivity],
) -> list[dict[str, t.Any]]:
    return [
        {
            "event_type": pending.event_type,
            "objects": pending.objects,
            "partner_otype": pending.partner_object_type,
        }
        for pending in queue
    ]


def make_step_snapshot(
    state: state_module.SimulationState, current_event: events.Event | None
) -> dict[str, t.Any]:
    step: dict[str, t.Any] = {"marking": state.marking.flatten()}
    if current_event is not None:
        step["current_event"] = current_event.model_dump()
    if state.event_queue.heap:
        step["event_queue"] = _snapshot_event_queue(state.event_queue)
    if state.waiting_queue:
        step["waiting_queue"] = _snapshot_waiting_queue(state.waiting_queue)
    if state.synchronization_queue:
        step["sync_queue"] = _snapshot_synchronization_queue(
            state.synchronization_queue
        )
    return step
