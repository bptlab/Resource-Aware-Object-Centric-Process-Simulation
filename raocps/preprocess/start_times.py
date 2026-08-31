import logging

import pandas as pd
import pm4py

from raocps.core import artifacts

logger = logging.getLogger(__name__)


def _read_lifecycle_column(
    ocel: pm4py.objects.ocel.obj.OCEL, column: str, *, into: str
) -> None:
    events_table = ocel.events.copy()
    if column not in events_table.columns:
        raise ValueError(
            f"The log has no '{column}' column to read event times from. Its"
            f" events hold {sorted(events_table.columns)}"
        )
    # Inferred per value: a SQLite round trip writes whole seconds without a
    # fractional part and the rest with one, so no single format parses a
    # column, let alone one of a foreign log whose format is not ours to pick.
    read = pd.to_datetime(events_table[column], format="mixed")
    # A SQLite round trip brings ``ocel:timestamp`` back aware of its zone and
    # an attribute column back as text, so the two only subtract cleanly once
    # the one just parsed is put in the zone the timestamps are already in.
    zone = getattr(events_table["ocel:timestamp"].dtype, "tz", None)
    if zone is not None and read.dt.tz is None:
        read = read.dt.tz_localize(zone)
    elif zone is None and read.dt.tz is not None:
        read = read.dt.tz_localize(None)
    missing = int(read.isna().sum())
    if missing:
        raise ValueError(
            f"Column '{column}' has no time for {missing} of {len(read)} events"
        )
    events_table[into] = read
    ocel.events = events_table
    logger.info("Read %d event times from '%s'", len(read), column)


def compute_start_times(
    ocel: pm4py.objects.ocel.obj.OCEL,
    resource_object_types: list[str] | None = None,
    begin_time_column: str | None = None,
    enable_time_column: str | None = None,
) -> None:
    """Give every event an ``ocel:start_time``, read from the log or guessed.

    Guessing stands in for a column the log does not have. A log that records
    when its activities began -- one this package simulated, or a real one with
    a start/complete lifecycle -- is better read than guessed at: the guess
    below measures the gap since the last event touching any of the same
    objects, so it returns service time *plus* whatever waiting preceded it, and
    mining that back as service time is what makes durations contract from one
    pass to the next.
    """
    if enable_time_column is not None:
        _read_lifecycle_column(
            ocel, enable_time_column, into="ocel:enable_time"
        )
    if begin_time_column is not None:
        _read_lifecycle_column(ocel, begin_time_column, into="ocel:start_time")
        return

    extended_table = ocel.get_extended_table()
    extended_table = extended_table.sort_values("ocel:timestamp").reset_index(
        drop=True
    )

    object_type_columns = artifacts.object_type_columns(extended_table)

    object_last_seen: dict[str, pd.Timestamp] = {}
    start: pd.Timestamp = extended_table.iloc[0]["ocel:timestamp"]
    for resource in resource_object_types or []:
        resource_ids = ocel.objects[ocel.objects["ocel:type"] == resource][
            "ocel:oid"
        ].tolist()
        object_last_seen.update(dict.fromkeys(resource_ids, start))

    start_times: list[pd.Timestamp | None] = []

    event_time: pd.Timestamp
    for event_time, *row_objects in zip(
        extended_table["ocel:timestamp"],
        *(extended_table[column] for column in object_type_columns),
        strict=True,
    ):
        all_object_ids: set[str] = set()
        for objects_list in row_objects:
            if isinstance(objects_list, list):
                all_object_ids.update(objects_list)

        if not all_object_ids:
            start_times.append(None)
            continue

        # An object appearing for the first time was not busy until now, so it
        # says nothing about when the activity could have started; the objects
        # already in flight do. Letting a new one force ``event_time`` instead
        # gives every activity that creates something a duration of zero.
        last_seen = [
            object_last_seen[object_id]
            for object_id in all_object_ids
            if object_id in object_last_seen
        ]
        start_time = max(last_seen) if last_seen else event_time

        start_times.append(start_time)

        for object_id in all_object_ids:
            object_last_seen[object_id] = event_time

    extended_table["ocel:start_time"] = start_times

    start_time_map = extended_table.set_index("ocel:eid")[
        "ocel:start_time"
    ].to_dict()

    events_table = ocel.events.copy()
    events_table["ocel:start_time"] = events_table["ocel:eid"].map(
        start_time_map
    )

    ocel.events = events_table
