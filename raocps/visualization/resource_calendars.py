import json
import logging
import pathlib
import typing as t

from raocps.core import artifacts
from raocps.model import resource_profiles
from raocps.visualization import render

logger = logging.getLogger(__name__)

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def visualize(
    project: artifacts.Project,
    granularity: resource_profiles.CalendarGranularity,
) -> pathlib.Path:
    logger.info("Writing the resource report")
    profiles = project.load(artifacts.DataFile.RESOURCE_PROFILES)

    slots_by_day: dict[str, list[resource_profiles.SlotKey]] = {}
    for slot in resource_profiles.week_slots(granularity):
        slots_by_day.setdefault(slot[0], []).append(slot)

    resources: dict[str, t.Any] = {}
    for resource_type, resource_ids in profiles.items():
        for resource_id, data in resource_ids.items():
            if resource_id == resource_profiles.DEFAULT_RESOURCE:
                continue
            calendar = data.get("calendar", {})
            grid: list[list[int]] = [
                [
                    1
                    if calendar.get(
                        resource_profiles.encode_slot_key(slot), False
                    )
                    else 0
                    for slot in slots_by_day[day]
                ]
                for day in resource_profiles.WEEKDAYS
            ]

            capabilities = data.get("capabilities", {})
            activity_stats: dict[str, t.Any] = {}
            for activity, durations in capabilities.items():
                if not durations:
                    continue
                durations_sorted: list[float] = sorted(durations)
                duration_count = len(durations_sorted)
                activity_stats[activity] = {
                    "count": duration_count,
                    "min": round(durations_sorted[0], 1),
                    "max": round(durations_sorted[-1], 1),
                    "mean": round(sum(durations) / duration_count, 1),
                    "values": [
                        round(duration, 1) for duration in durations_sorted
                    ],
                }

            partners = data.get("partners", {})

            resources[resource_id] = {
                "type": resource_type,
                "calendar": grid,
                "capabilities": activity_stats,
                "partners": partners,
            }

    return render.render(
        "resource-calendars.html",
        project.path(artifacts.DataFile.REPORT_RESOURCES),
        project_name=str(project.directory),
        data_json=json.dumps(resources),
        weekdays_json=json.dumps(WEEKDAYS),
        slots_per_hour=str(granularity.slots_per_hour),
    )
