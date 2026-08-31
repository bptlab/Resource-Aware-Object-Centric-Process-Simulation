"""Pinning pipeline output so a refactor has to prove it changed nothing.

Artifacts are compared as normalised content rather than as file bytes: a
mismatching hash only says "something moved", while a content diff points at
the rows that actually moved.  Which is the whole point during a refactor.
"""

import difflib
import hashlib
import json
import pathlib
import sqlite3
import typing as t

from raocps.core import artifacts, io
from raocps.model import petri

DataFile = artifacts.DataFile

# What the simulation is actually judged on. These must not move unless a
# behavioural change was intended.
BEHAVIOUR: tuple[DataFile, ...] = (
    DataFile.SIMULATED_OCEL,
    DataFile.GENERATED_OBJECTS,
    DataFile.FINAL_MARKING,
)

# Cheap intermediate outputs. They do not define correctness on their own, but
# pinning them localises a failure to one pipeline stage instead of leaving
# the whole run suspect.
STAGES: tuple[DataFile, ...] = (
    DataFile.ACTIVITY_SCOPES,
    DataFile.BRANCHING_PROBABILITIES,
    DataFile.SCHEMA_DISTRIBUTIONS,
    DataFile.TIMING_DISTRIBUTIONS,
    DataFile.OBJECT_ATTRIBUTE_DISTRIBUTIONS,
    DataFile.ACTIVITY_RESOURCE_REQUIREMENTS,
)

# The discovered net. Expected to churn when its representation changes, so it
# is kept apart from the behavioural artifacts.
STRUCTURE: tuple[DataFile, ...] = (DataFile.OCPN,)

# Too large to keep in the repository, but still worth noticing when it moves.
DIGEST_ONLY: tuple[DataFile, ...] = (DataFile.RESOURCE_PROFILES,)

PINNED: tuple[DataFile, ...] = BEHAVIOUR + STAGES + STRUCTURE


def _sqlite_content(path: pathlib.Path) -> dict[str, list[dict[str, t.Any]]]:
    """Every table as sorted rows, so row order in the file cannot matter."""
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    tables = [
        name
        for (name,) in connection.execute(
            "select name from sqlite_master where type='table' order by name"
        )
    ]
    content: dict[str, list[dict[str, t.Any]]] = {}
    for table in tables:
        rows = [
            dict(row) for row in connection.execute(f'select * from "{table}"')
        ]
        rows.sort(key=lambda row: _serialise(row))
        content[table] = rows
    connection.close()
    return content


def _serialise(content: t.Any) -> str:
    return json.dumps(content, indent=1, sort_keys=True, default=str)


def artifact_content(project_dir: pathlib.Path, datafile: DataFile) -> t.Any:
    path = artifacts.path(project_dir, datafile)
    if path.suffix == ".sqlite":
        return _sqlite_content(path)
    return json.loads(path.read_text(encoding="utf-8"))


def golden_name(datafile: DataFile) -> str:
    """``ocel-simulated.sqlite`` -> ``ocel-simulated``; ``check`` adds .json."""
    return pathlib.Path(datafile.value).stem


def digests(project_dir: pathlib.Path) -> dict[str, str]:
    return {
        datafile.value: hashlib.sha256(
            artifacts.path(project_dir, datafile).read_bytes()
        ).hexdigest()
        for datafile in DIGEST_ONLY
    }


def check(
    golden_dir: pathlib.Path,
    name: str,
    content: t.Any,
    *,
    regenerate: bool,
) -> None:
    """Compare ``content`` against its golden file, or rewrite it."""
    path = golden_dir / f"{name}.json"
    actual = _serialise(content) + "\n"

    if regenerate:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")
        return

    if not path.exists():
        raise AssertionError(
            f"No golden file at {path}. Create it with:\n"
            f"    uv run pytest --regen-golden"
        )

    expected = path.read_text(encoding="utf-8")
    if actual == expected:
        return

    diff = "\n".join(
        list(
            difflib.unified_diff(
                expected.splitlines(),
                actual.splitlines(),
                fromfile=f"golden/{name}",
                tofile=f"actual/{name}",
                lineterm="",
            )
        )[:60]
    )
    raise AssertionError(
        f"{name} differs from its golden file.\n\n{diff}\n\n"
        f"If this change is intended, re-record with:\n"
        f"    uv run pytest --regen-golden"
    )


def sink_places_by_type(project_dir: pathlib.Path) -> dict[str, set[str]]:
    ocpn = io.load_json_file(artifacts.path(project_dir, DataFile.OCPN))
    return {
        object_type: {
            place.id for place in petri.ObjectNet.from_dict(petri_data).sinks
        }
        for object_type, petri_data in ocpn["petri_nets"].items()
    }


def assert_every_generated_object_reaches_sink(
    project_dir: pathlib.Path,
) -> None:
    """A finished simulation must land each generated object exactly once in
    the sink of its type.  Loop and bypass bookkeeping tokens may rest in
    non-sink places when the simulation runs out of work, so they are not part
    of the assertion."""
    generated = io.load_json_file(
        artifacts.path(project_dir, DataFile.GENERATED_OBJECTS)
    )
    expected: dict[str, set[str]] = {}
    for record in generated:
        expected.setdefault(record["object_type"], set()).add(
            record["object_id"]
        )

    final_marking = io.load_json_file(
        artifacts.path(project_dir, DataFile.FINAL_MARKING)
    )
    sinks = sink_places_by_type(project_dir)
    found: dict[str, set[str]] = {}
    for key, object_ids in final_marking.items():
        object_type, place_name = key.split(".", 1)
        if object_type not in expected:
            continue
        if place_name in sinks[object_type]:
            found.setdefault(object_type, set()).update(object_ids)

    for object_type, ids in expected.items():
        in_sink = found.get(object_type, set())
        missing = ids - in_sink
        extra = in_sink - ids
        assert not missing and not extra, (
            f"{object_type}: each generated object must have one token in the"
            f" sink, missing {sorted(missing)}, extra {sorted(extra)}"
        )
