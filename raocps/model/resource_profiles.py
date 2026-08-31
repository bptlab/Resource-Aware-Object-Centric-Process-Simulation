import collections.abc
import dataclasses
import datetime
import enum
import typing as t

#: Stands in for "no particular resource is required".
DEFAULT_RESOURCE = "default"

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


class CalendarGranularity(enum.IntEnum):
    # An ``IntEnum`` so that it survives the round trip through JSON as a
    # plain number of minutes.
    QUARTER_HOUR = 15
    HALF_HOUR = 30
    HOUR = 60

    @property
    def minutes(self) -> int:
        return int(self)

    @property
    def slots_per_hour(self) -> int:
        return 60 // int(self)

    @property
    def delta(self) -> datetime.timedelta:
        return datetime.timedelta(minutes=int(self))


DEFAULT_GRANULARITY = CalendarGranularity.QUARTER_HOUR

#: A weekday name and a ``HH:MM`` slot start, e.g. ``("Monday", "09:15")``.
type SlotKey = tuple[str, str]

#: Whether a calendar counts the given slot as working time.
type SlotAvailability = collections.abc.Callable[[SlotKey], bool]


class ResourceProfile(t.TypedDict):
    #: Observed durations per activity, which is also what it is able to do.
    capabilities: dict[str, list[float]]
    #: Which weekly slots the resource was ever seen working in.
    calendar: dict[str, bool]
    #: Other resources it shared an activity with, by object type.
    partners: dict[str, list[str]]


def week_slots(granularity: CalendarGranularity) -> list[SlotKey]:
    return [
        (day, f"{hour:02d}:{minute:02d}")
        for day in WEEKDAYS
        for hour in range(24)
        for minute in range(0, 60, granularity.minutes)
    ]


def get_slot_key(
    slot_datetime: datetime.datetime, granularity: CalendarGranularity
) -> SlotKey:
    day_name = WEEKDAYS[slot_datetime.weekday()]
    minute = (slot_datetime.minute // granularity.minutes) * granularity.minutes
    return (day_name, f"{slot_datetime.hour:02d}:{minute:02d}")


def encode_slot_key(slot: SlotKey) -> str:
    return f"{slot[0]} {slot[1]}"


def decode_slot_key(key: str) -> SlotKey:
    day, time = key.split(" ", 1)
    return (day, time)


def _encoded_week_slots(granularity: CalendarGranularity) -> set[str]:
    return {encode_slot_key(slot) for slot in week_slots(granularity)}


def granularity_of(calendar: dict[str, bool]) -> CalendarGranularity | None:
    for granularity in CalendarGranularity:
        if calendar.keys() == _encoded_week_slots(granularity):
            return granularity
    return None


def infer_granularity(
    profiles: dict[str, dict[str, ResourceProfile]],
) -> CalendarGranularity:
    """The slot width the calendars in ``profiles`` were discovered on.

    Mining builds every calendar on the same granularity, so the first one that
    pins a slot width decides. A log with no resources leaves every calendar
    empty, nothing is measured, and the default stands in -- the simulation
    never consults a calendar then anyway.
    """
    for by_resource_id in profiles.values():
        for profile in by_resource_id.values():
            found = granularity_of(profile.get("calendar", {}))
            if found is not None:
                return found
    return DEFAULT_GRANULARITY


def check_granularity(
    profiles: dict[str, dict[str, ResourceProfile]],
    granularity: CalendarGranularity,
) -> None:
    expected = _encoded_week_slots(granularity)
    for by_resource_id in profiles.values():
        for resource_id, profile in by_resource_id.items():
            calendar = profile.get("calendar", {})
            # The default resource stands in for "no resource" and never
            # gets a calendar, so it has nothing to disagree with.
            if not calendar:
                continue
            if calendar.keys() == expected:
                continue
            found = granularity_of(calendar)
            raise ValueError(
                f"The calendar of resource '{resource_id}' was discovered on"
                f" {found.minutes if found else 'unrecognised'} minute slots,"
                f" but the simulation expects"
                f" {granularity.minutes} minute slots. Re-run"
                f" mine_simulation_model with calendar_granularity="
                f"CalendarGranularity.{granularity.name} to rebuild the"
                f" resource profiles."
            )


@dataclasses.dataclass(frozen=True)
class SlotSpan:
    key: SlotKey
    #: A walk starts wherever it was asked to rather than on a slot boundary,
    #: so the first span it yields can be shorter than the granularity.
    start: datetime.datetime
    end: datetime.datetime

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


def slot_start(
    moment: datetime.datetime, granularity: CalendarGranularity
) -> datetime.datetime:
    minute = (moment.minute // granularity.minutes) * granularity.minutes
    return moment.replace(minute=minute, second=0, microsecond=0)


def walk_slots(
    start: datetime.datetime, granularity: CalendarGranularity
) -> collections.abc.Iterator[SlotSpan]:
    # Unbounded, because the two callers stop on different conditions: one on
    # reaching an end instant, the other on having spent a work budget.
    cursor = start
    while True:
        end = slot_start(cursor, granularity) + granularity.delta
        yield SlotSpan(
            key=get_slot_key(cursor, granularity), start=cursor, end=end
        )
        cursor = end


def working_time(
    start: datetime.datetime,
    end: datetime.datetime,
    granularity: CalendarGranularity,
    is_available: SlotAvailability,
) -> float:
    total = 0.0
    for span in walk_slots(start, granularity):
        if span.start >= end:
            break
        covered = (min(span.end, end) - span.start).total_seconds()
        if covered <= 0:
            break
        if is_available(span.key):
            total += covered
    return total


def advance_working(
    start: datetime.datetime,
    duration: float,
    granularity: CalendarGranularity,
    is_available: SlotAvailability,
) -> datetime.datetime:
    # Slots that are not available still pass on the clock, so the instant
    # returned is *duration* plus the time spent waiting closed slots out.
    remaining = duration
    cursor = start
    for span in walk_slots(start, granularity):
        if remaining <= 0:
            break
        step = min(span.seconds, remaining)
        if is_available(span.key):
            remaining -= step
        if remaining > 0:
            cursor = span.end
        else:
            cursor = span.start + datetime.timedelta(seconds=step)
    return cursor
