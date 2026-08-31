import dataclasses
import datetime
import logging
import pathlib
import typing as t

import pandas as pd
import pm4py

from raocps.core import artifacts, io
from raocps.model import resource_profiles

logger = logging.getLogger(__name__)

#: Resource type -> resource id -> which slots it was seen working in.
type Calendars = dict[str, dict[str, dict[resource_profiles.SlotKey, bool]]]


@dataclasses.dataclass
class ResourceEventType:
    event_id: str
    original_event_type: str
    timestamp: datetime.datetime
    start_time: datetime.datetime
    resources: dict[str, set[str]] = dataclasses.field(default_factory=dict)


def _compute_working_time(
    start_datetime: datetime.datetime,
    end_datetime: datetime.datetime,
    calendars: Calendars,
    event_resources: dict[str, set[str]],
    granularity: resource_profiles.CalendarGranularity,
) -> float:
    def all_available(slot_key: resource_profiles.SlotKey) -> bool:
        return all(
            calendars[resource_type][resource_id].get(slot_key, False)
            for resource_type, resource_ids in event_resources.items()
            for resource_id in resource_ids
        )

    return resource_profiles.working_time(
        start_datetime, end_datetime, granularity, all_available
    )


def _as_datetime(value: t.Any) -> datetime.datetime:
    # ``ocel:timestamp`` arrives parsed, but ``ocel:start_time`` is a custom
    # attribute that pm4py hands back as whatever the log stored.
    return pd.Timestamp(value).to_pydatetime()


def event_resource_mapping(
    ocel: pm4py.OCEL,
    *,
    resource_object_types: list[str],
) -> list[ResourceEventType]:
    resource_types = set(resource_object_types)
    events_by_id = {
        str(event_id): (str(activity), timestamp, start_time)
        for event_id, activity, timestamp, start_time in ocel.events[
            ["ocel:eid", "ocel:activity", "ocel:timestamp", "ocel:start_time"]
        ].itertuples(index=False, name=None)
    }

    event_resource: dict[str, ResourceEventType] = {}
    for event_id, object_id, object_type in ocel.relations[
        ["ocel:eid", "ocel:oid", "ocel:type"]
    ].itertuples(index=False, name=None):
        event_id = str(event_id)
        resource_event = event_resource.get(event_id)
        if resource_event is None:
            if event_id not in events_by_id:
                raise ValueError(
                    f"Event {event_id} has no event type in the OCEL"
                )
            activity, timestamp, start_time = events_by_id[event_id]
            if pd.isna(timestamp) or pd.isna(start_time):
                raise ValueError(f"Event {event_id} has no timestamp")
            resource_event = ResourceEventType(
                event_id=event_id,
                original_event_type=activity,
                timestamp=_as_datetime(timestamp),
                start_time=_as_datetime(start_time),
            )
            event_resource[event_id] = resource_event

        if object_type in resource_types:
            resource_event.resources.setdefault(str(object_type), set()).add(
                str(object_id)
            )

    return list(event_resource.values())


def save_resource_profiles(
    *,
    resource_ids: dict[str, list[str]],
    event_resource: list[ResourceEventType],
    save_path: pathlib.Path,
    granularity: resource_profiles.CalendarGranularity,
) -> None:
    profiles: dict[str, dict[str, resource_profiles.ResourceProfile]] = {
        resource_type: {
            resource_id: resource_profiles.ResourceProfile(
                capabilities={}, calendar={}, partners={}
            )
            for resource_id in ids
        }
        for resource_type, ids in resource_ids.items()
    }
    profiles[resource_profiles.DEFAULT_RESOURCE] = {
        resource_profiles.DEFAULT_RESOURCE: resource_profiles.ResourceProfile(
            capabilities={}, calendar={}, partners={}
        )
    }

    week_slots = resource_profiles.week_slots(granularity)
    calendars: Calendars = {
        resource_type: {
            resource_id: dict.fromkeys(week_slots, False) for resource_id in ids
        }
        for resource_type, ids in resource_ids.items()
    }
    partner_sets: dict[str, dict[str, dict[str, dict[str, None]]]] = {
        resource_type: {resource_id: {} for resource_id in ids}
        for resource_type, ids in resource_ids.items()
    }

    # Pass 1: calendars and partners.
    for resource_event in event_resource:
        slot_key = resource_profiles.get_slot_key(
            resource_event.timestamp, granularity
        )

        for resource_type, ids in resource_event.resources.items():
            for resource_id in ids:
                calendars[resource_type][resource_id][slot_key] = True

                partners = partner_sets[resource_type][resource_id]
                for other_type, other_ids in resource_event.resources.items():
                    if other_type == resource_type:
                        filtered = [
                            object_id
                            for object_id in sorted(other_ids)
                            if object_id != resource_id
                        ]
                    else:
                        filtered = sorted(other_ids)
                    if filtered:
                        partners.setdefault(other_type, {}).update(
                            dict.fromkeys(filtered)
                        )

    # Pass 2: processing times, which need the calendars from pass 1.
    for resource_event in event_resource:
        timestamp = resource_event.timestamp
        start_time = resource_event.start_time

        if resource_event.resources:
            processing_time = _compute_working_time(
                start_time,
                timestamp,
                calendars,
                resource_event.resources,
                granularity,
            )
        else:
            processing_time = (timestamp - start_time).total_seconds()

        if resource_event.resources:
            worked = [
                profiles[resource_type][resource_id]
                for resource_type, ids in resource_event.resources.items()
                for resource_id in ids
            ]
        else:
            worked = [
                profiles[resource_profiles.DEFAULT_RESOURCE][
                    resource_profiles.DEFAULT_RESOURCE
                ]
            ]

        for profile in worked:
            profile["capabilities"].setdefault(
                resource_event.original_event_type, []
            ).append(processing_time)

    for resource_type, res_ids in resource_ids.items():
        for resource_id in res_ids:
            profile = profiles[resource_type][resource_id]
            profile["calendar"] = {
                resource_profiles.encode_slot_key(slot): active
                for slot, active in calendars[resource_type][
                    resource_id
                ].items()
            }
            profile["partners"] = {
                other_type: list(partner_ids)
                for other_type, partner_ids in partner_sets[resource_type][
                    resource_id
                ].items()
            }

    io.save_json_file(save_path, profiles)


def save_activity_resource_requirements(
    *,
    event_resource: list[ResourceEventType],
    save_path: pathlib.Path,
) -> None:
    # NOTE: for now we always take the max number of resources an activity was
    # seen with, so it is never asked to run with fewer. Saving a distribution
    # and drawing from it would fit the log better, but we keep it simple.
    requirements: dict[str, dict[str, int]] = {}
    for resource_event in event_resource:
        activity = resource_event.original_event_type
        if activity not in requirements:
            requirements[activity] = {}
        for resource_type, ids in resource_event.resources.items():
            count = len(ids)
            if count > requirements[activity].get(resource_type, 0):
                requirements[activity][resource_type] = count

    io.save_json_file(save_path, requirements)


def extract_resources(
    ocel: pm4py.OCEL,
    resource_object_types: list[str],
    project: artifacts.Project,
    granularity: resource_profiles.CalendarGranularity,
) -> pm4py.OCEL:
    """Learn what the resource objects did, then take them out of the log."""
    logger.info(
        "Extracting the resource types %s from the log on %d minute calendar"
        " slots",
        resource_object_types,
        granularity.minutes,
    )
    resource_ids = {
        resource: ocel.objects[ocel.objects["ocel:type"] == resource][
            "ocel:oid"
        ]
        .astype(str)
        .tolist()
        for resource in resource_object_types
    }
    for resource, ids in resource_ids.items():
        if not ids:
            raise ValueError(
                f"Resource type '{resource}' has no instances in the log."
                f" It holds {sorted(ocel.objects['ocel:type'].unique())}"
            )

    event_resource = event_resource_mapping(
        ocel, resource_object_types=resource_object_types
    )
    save_resource_profiles(
        resource_ids=resource_ids,
        event_resource=event_resource,
        save_path=project.path(artifacts.DataFile.RESOURCE_PROFILES),
        granularity=granularity,
    )
    save_activity_resource_requirements(
        event_resource=event_resource,
        save_path=project.path(
            artifacts.DataFile.ACTIVITY_RESOURCE_REQUIREMENTS
        ),
    )

    return pm4py.filter_ocel_object_types(
        ocel, resource_object_types, positive=False
    )
