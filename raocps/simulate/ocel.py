import collections
import logging
import pathlib
import sqlite3

import pandas as pd
import pm4py
import pm4py.objects.ocel.validation.ocel20_rel_validation

from raocps.core import artifacts
from raocps.model import process_model, silent_objects
from raocps.simulate import events as sim_events

logger = logging.getLogger(__name__)


def _dedup_ids(
    events: list[sim_events.Event],
) -> list[tuple[str, sim_events.Event]]:
    counts = collections.Counter(event.id for event in events)

    seen: dict[str, int] = {}
    result: list[tuple[str, sim_events.Event]] = []
    for event in events:
        event_id = event.id
        if counts[event_id] == 1:
            result.append((event_id, event))
        else:
            occurrence = seen.get(event_id, 0) + 1
            seen[event_id] = occurrence
            result.append((f"{event_id}_{occurrence}", event))
    return result


def _build_objects_table(
    generated_objects: tuple[process_model.GeneratedObject, ...],
    seen_from_events: dict[tuple[str, str], bool],
    silent_types: set[str],
) -> pd.DataFrame:
    generated_index = {
        (generated_object.object_id, generated_object.object_type)
        for generated_object in generated_objects
    }
    records = []
    for generated_object in generated_objects:
        if generated_object.object_type in silent_types:
            continue
        record = {
            "ocel:oid": generated_object.object_id,
            "ocel:type": generated_object.object_type,
        }
        record.update(generated_object.attributes)
        records.append(record)
    extra = [
        {"ocel:oid": object_id, "ocel:type": object_type}
        for (object_id, object_type) in seen_from_events
        if (object_id, object_type) not in generated_index
    ]
    records.extend(extra)
    return pd.DataFrame(records)


def _silent_object_ids(
    generated_objects: tuple[process_model.GeneratedObject, ...],
    silent_types: set[str],
) -> set[str]:
    return {
        generated_object.object_id
        for generated_object in generated_objects
        if generated_object.object_type in silent_types
    }


def _build_generated_o2o_table(
    generated_objects: tuple[process_model.GeneratedObject, ...],
    silent_ids: set[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ocel:oid": generated_object.object_id,
                "ocel:oid_2": related_object_id,
                "ocel:qualifier": None,
            }
            for generated_object in generated_objects
            if generated_object.object_id not in silent_ids
            for related_object_id in generated_object.related_object_ids
            if related_object_id not in silent_ids
        ]
    )


def _build_resource_o2o_table(
    filtered_events: list[sim_events.Event],
    silent_types: set[str],
) -> pd.DataFrame:
    seen = set()
    records = []
    for event in filtered_events:
        for _resource_type, resource_ids in event.resources.items():
            if not resource_ids:
                continue
            for resource_id in resource_ids:
                for object_type, object_ids in event.objects.items():
                    if object_type in silent_types:
                        continue
                    for object_id in object_ids:
                        key = (resource_id, object_id)
                        if key in seen:
                            continue
                        seen.add(key)
                        records.append(
                            {
                                "ocel:oid": resource_id,
                                "ocel:oid_2": object_id,
                                "ocel:qualifier": None,
                            }
                        )
    return pd.DataFrame(records)


_PRIMARY_KEY_COLUMNS: dict[str, list[str]] = {
    "event_map_type": ["ocel_type"],
    "object_map_type": ["ocel_type"],
    "event": ["ocel_id"],
    "object": ["ocel_id"],
    "event_object": ["ocel_event_id", "ocel_object_id", "ocel_qualifier"],
    "object_object": ["ocel_source_id", "ocel_target_id", "ocel_qualifier"],
}

_FOREIGN_KEY_DEFINITIONS: dict[str, list[tuple[str, str, str]]] = {
    "event": [("ocel_type", "event_map_type", "ocel_type")],
    "object": [("ocel_type", "object_map_type", "ocel_type")],
    "event_object": [
        ("ocel_event_id", "event", "ocel_id"),
        ("ocel_object_id", "object", "ocel_id"),
    ],
    "object_object": [
        ("ocel_source_id", "object", "ocel_id"),
        ("ocel_target_id", "object", "ocel_id"),
    ],
}

_CORE_ORDER = [
    "event_map_type",
    "object_map_type",
    "event",
    "object",
    "event_object",
    "object_object",
]


def _enforce_ocel2_constraints(file_path: str) -> None:
    connection = sqlite3.connect(file_path)
    cursor = connection.cursor()

    table_names = [
        row[0]
        for row in cursor.execute(
            "SELECT tbl_name FROM sqlite_master WHERE type='table'"
        )
    ]
    table_data: dict[str, pd.DataFrame] = {}
    table_schemas: dict[str, list[tuple[str, str]]] = {}
    for table in table_names:
        table_data[table] = pd.read_sql(f'SELECT * FROM "{table}"', connection)
        table_schemas[table] = [
            (column[1], column[2])
            for column in connection.execute(f'PRAGMA table_info("{table}")')
        ]
    connection.close()
    pathlib.Path(file_path).unlink()

    connection = sqlite3.connect(file_path)
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys = OFF")

    def _sort_key(table: str) -> int:
        return (
            _CORE_ORDER.index(table)
            if table in _CORE_ORDER
            else len(_CORE_ORDER)
        )

    for table in sorted(table_data, key=_sort_key):
        columns = table_schemas[table]
        primary_key = _PRIMARY_KEY_COLUMNS.get(table)
        if primary_key is None and table.startswith("event_"):
            primary_key = ["ocel_id"]
        if primary_key is None and table.startswith("object_"):
            primary_key = ["ocel_id"]

        foreign_keys = _FOREIGN_KEY_DEFINITIONS.get(table)
        if foreign_keys is None and table.startswith("event_"):
            foreign_keys = [("ocel_id", "event", "ocel_id")]
        if foreign_keys is None and table.startswith("object_"):
            foreign_keys = [("ocel_id", "object", "ocel_id")]

        existing_columns = {column for column, _ in columns}
        effective_primary_key = [
            column
            for column in (primary_key or [])
            if column in existing_columns
        ]
        effective_foreign_keys = [
            (from_column, referenced_table, referenced_column)
            for from_column, referenced_table, referenced_column in (
                foreign_keys or []
            )
            if from_column in existing_columns
        ]

        column_definitions = ", ".join(
            f'"{column}" {column_type}' for column, column_type in columns
        )
        parts = [f'CREATE TABLE "{table}" ({column_definitions}']
        if effective_primary_key:
            primary_key_clause = ", ".join(
                f'"{column}"' for column in effective_primary_key
            )
            parts.append(f", PRIMARY KEY ({primary_key_clause})")
        for (
            from_column,
            referenced_table,
            referenced_column,
        ) in effective_foreign_keys:
            parts.append(
                f', FOREIGN KEY ("{from_column}") REFERENCES '
                f'"{referenced_table}"("{referenced_column}")'
            )
        parts.append(")")
        statement = "".join(parts)
        cursor.execute(statement)

        frame = table_data[table]
        if not frame.empty:
            frame.to_sql(table, connection, if_exists="append", index=False)

    cursor.execute("PRAGMA foreign_keys = ON")
    connection.close()

    _, unsatisfied = pm4py.objects.ocel.validation.ocel20_rel_validation.apply(
        file_path
    )
    if unsatisfied:
        logger.warning(
            "OCEL 2.0 constraints still unsatisfied after enforcement: %s",
            unsatisfied,
        )


def build_sim_ocel(
    project: artifacts.Project,
    all_events: list[sim_events.Event],
    save_activity_times: bool = False,
) -> None:
    logger.info("Building an OCEL log out of the simulated events")
    filtered = [
        event
        for event in all_events
        if event.event_type != "arrival" and not event.is_silent
    ]

    if not filtered:
        message = (
            "No events remain after filtering arrivals and silent transitions"
        )
        raise ValueError(message)

    # The objects mining invented to drive an activity it found no leading type
    # for. They are scaffolding rather than observed behaviour, so the log the
    # run is judged on must not hold them.
    silent_types = silent_objects.SilentObjectTypes.load(project).object_types

    events_records = []
    relations_records = []
    objects_referenced: dict[tuple[str, str], bool] = {}
    events_left_bare = 0

    for event_id, event in _dedup_ids(filtered):
        activity = event.event_type
        timestamp = pd.to_datetime(event.end_time, unit="s")

        record = {
            "ocel:eid": event_id,
            "ocel:activity": activity,
            "ocel:timestamp": timestamp,
        }
        if save_activity_times:
            record[artifacts.BEGIN_TIME_COLUMN] = pd.to_datetime(
                event.start_time, unit="s"
            )
            record[artifacts.ENABLE_TIME_COLUMN] = pd.to_datetime(
                event.enable_time, unit="s"
            )
        events_records.append(record)
        if not event.resources and not any(
            object_ids
            for object_type, object_ids in event.objects.items()
            if object_type not in silent_types
        ):
            events_left_bare += 1

        for object_type, object_ids in event.objects.items():
            if object_type in silent_types:
                continue
            for object_id in object_ids:
                objects_referenced[(object_id, object_type)] = True
                relations_records.append(
                    {
                        "ocel:eid": event_id,
                        "ocel:oid": object_id,
                        "ocel:qualifier": None,
                        "ocel:activity": activity,
                        "ocel:timestamp": timestamp,
                        "ocel:type": object_type,
                    }
                )

        for resource_type, resource_ids in event.resources.items():
            for resource_id in resource_ids:
                objects_referenced[(resource_id, resource_type)] = True
                relations_records.append(
                    {
                        "ocel:eid": event_id,
                        "ocel:oid": resource_id,
                        "ocel:qualifier": None,
                        "ocel:activity": activity,
                        "ocel:timestamp": timestamp,
                        "ocel:type": resource_type,
                    }
                )

    if events_left_bare:
        logger.warning(
            "%d events took part in nothing but silent objects, so they are"
            " written with no objects at all",
            events_left_bare,
        )

    events_table = pd.DataFrame(events_records)
    relations_table = pd.DataFrame(relations_records)

    generated_objects = process_model.load_generated_objects(project)
    silent_ids = _silent_object_ids(generated_objects, silent_types)

    objects_table = _build_objects_table(
        generated_objects, objects_referenced, silent_types
    )

    o2o_table_parts = [
        _build_generated_o2o_table(generated_objects, silent_ids)
    ]
    if filtered:
        o2o_table_parts.append(
            _build_resource_o2o_table(filtered, silent_types)
        )
    object_relations_table = pd.concat(
        o2o_table_parts, ignore_index=True
    ).drop_duplicates()

    ocel = pm4py.OCEL(
        events=events_table,
        objects=objects_table,
        relations=relations_table,
        o2o=object_relations_table,
    )

    out_path = project.path(artifacts.DataFile.SIMULATED_OCEL)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm4py.write_ocel2(ocel, out_path.as_posix())
    _enforce_ocel2_constraints(out_path.as_posix())
