import dataclasses
import enum
import logging
import pathlib
import typing as t

import pandas as pd
import pm4py

from raocps.core import io

logger = logging.getLogger(__name__)

OBJECT_TYPE_PREFIX = "ocel:type:"

#: Where a simulated log carries the rest of an activity's lifecycle.
#: ``ocel:timestamp`` holds the moment it terminated; these two hold the moment
#: it became enabled -- its objects were ready -- and the moment it began, once
#: its resources were free as well. Their difference is the waiting the
#: simulation put there, and mining reads BEGIN so that it measures service time
#: rather than service time plus that waiting.
BEGIN_TIME_COLUMN = "ocel:timestamp:begin"
ENABLE_TIME_COLUMN = "ocel:timestamp:enable"


class DataFile(enum.Enum):
    OCEL_2 = "ocel2.sqlite"
    OCPN = "simulation-model/ocpn.json"
    ACTIVITY_SCOPES = "simulation-model/activity-scopes.json"
    BRANCHING_PROBABILITIES = "simulation-model/branching-probabilities.json"
    ACTIVITY_RESOURCE_REQUIREMENTS = (
        "simulation-model/activity-resource-requirements.json"
    )
    RESOURCE_PROFILES = "simulation-model/resource-profiles.json"
    SCHEMA_DISTRIBUTIONS = "simulation-model/schema-distributions.json"
    CONNECTED_COMPONENTS_STATS = (
        "simulation-model/connected-components-stats.json"
    )
    TIMING_DISTRIBUTIONS = "simulation-model/timing-distributions.json"
    OBJECT_ATTRIBUTE_DISTRIBUTIONS = (
        "simulation-model/object-attribute-distributions.json"
    )
    GENERATION_PARAMETERS = "simulation-model/generation-parameters.json"
    SILENT_OBJECT_TYPES = "simulation-model/silent-object-types.json"

    SIMULATED_OCEL = "results/ocel-simulated.sqlite"
    GENERATED_OBJECTS = "results/generated-objects.json"
    FINAL_MARKING = "results/final-marking.json"

    # Reports, written as a small static site.
    REPORT_INDEX = "reports/index.html"
    REPORT_OCPN = "reports/ocpn.html"
    REPORT_SIMULATION = "reports/simulation.html"
    REPORT_SIMULATION_DATA = "reports/simulation-data.js"
    REPORT_OBJECTS_GENERATED = "reports/objects-generated.html"
    REPORT_OBJECTS_ORIGINAL = "reports/objects-original.html"
    REPORT_SCHEMA_DISTRIBUTIONS = "reports/schema-distributions.html"
    REPORT_SCHEMA_COMPARISON = "reports/schema-comparison.html"
    REPORT_RESOURCES = "reports/resources.html"
    REPORT_D3 = "reports/d3.v7.min.js"


def path(project_dir: pathlib.Path, datafile: DataFile) -> pathlib.Path:
    return project_dir / datafile.value


@dataclasses.dataclass(frozen=True)
class Project:
    directory: pathlib.Path

    def path(self, datafile: DataFile) -> pathlib.Path:
        return path(self.directory, datafile)

    def exists(self, datafile: DataFile) -> bool:
        return self.path(datafile).exists()

    def load(self, datafile: DataFile) -> t.Any:
        return io.load_json_file(self.path(datafile))

    def save(self, datafile: DataFile, value: object) -> None:
        io.save_json_file(self.path(datafile), value)


def object_type_column(object_type: str) -> str:
    return f"{OBJECT_TYPE_PREFIX}{object_type}"


def object_type_columns(extended_table: pd.DataFrame) -> list[str]:
    return [
        column
        for column in extended_table.columns
        if column.startswith(OBJECT_TYPE_PREFIX)
    ]


def object_types(extended_table: pd.DataFrame) -> list[str]:
    return [
        column.removeprefix(OBJECT_TYPE_PREFIX)
        for column in object_type_columns(extended_table)
    ]


def read_source_ocel(
    ocel_path: pathlib.Path, ocel_version: int = 2
) -> pm4py.OCEL:
    logger.info("Reading the OCEL from %s", ocel_path)
    if ocel_version > 1:
        ocel = pm4py.read_ocel2(ocel_path.as_posix())
    else:
        ocel = pm4py.read_ocel(ocel_path.as_posix())
    if ocel_path.suffix != ".sqlite":
        # pm4py's non-SQLite readers hand these back in hash order.
        ocel.relations = ocel.relations.sort_values(
            by=list(ocel.relations.columns), kind="stable", ignore_index=True
        )
    return ocel
