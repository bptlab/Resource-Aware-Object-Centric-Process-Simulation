import logging
import pathlib
import tempfile

import pm4py

from raocps import visualization
from raocps.core import artifacts
from raocps.discovery import ocpn, training
from raocps.generation import generator, matching
from raocps.model import resource_profiles
from raocps.preprocess import leading_type_detection, resources, start_times
from raocps.simulate import engine, ocel
from raocps.visualization import (
    index,
    object_graphs,
    petri_nets,
    resource_calendars,
    schema_distributions,
)

logger = logging.getLogger(__name__)


def _create_project_dir(ocel_path: pathlib.Path) -> pathlib.Path:
    stem = ocel_path.stem
    parent = ocel_path.parent
    attempt = 0
    while True:
        candidate = parent / f"{stem}-simulation-{attempt}"
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
        attempt += 1


def _check_present(
    present: set[str], requested: list[str], label: str, ocel_path: pathlib.Path
) -> None:
    missing = sorted(set(requested) - present)
    if missing:
        raise ValueError(
            f"The {label} {missing} are missing from {ocel_path.as_posix()}."
            f" It holds {sorted(present)}"
        )


def _preprocessing(
    ocel_path: pathlib.Path,
    objects_to_delete: list[str] | None,
    resource_object_types: list[str],
    events_to_delete: list[str] | None = None,
    event_begin_time_column: str | None = None,
    event_enable_time_column: str | None = None,
    ocel_version: int = 2,
) -> pm4py.OCEL:
    if objects_to_delete is None:
        objects_to_delete = []
    if events_to_delete is None:
        events_to_delete = []

    # The one log this run did not produce itself, so the only one worth
    # validating.

    with tempfile.TemporaryDirectory() as t:
        if ocel_version < 2:
            ocel = artifacts.read_source_ocel(
                ocel_path, ocel_version=ocel_version
            )
            temp_ocel_path = pathlib.Path(t) / "converted.jsonocel"
            pm4py.write_ocel2(ocel, temp_ocel_path.as_posix())
            ocel_path = temp_ocel_path

        if ocel_path.suffix == ".sqlite":
            pm4py.objects.ocel.validation.ocel20_rel_validation.apply(
                ocel_path.as_posix()
            )

        ocel = artifacts.read_source_ocel(ocel_path)
        ocel.relations = ocel.relations.sort_values(
            by=list(ocel.relations.columns), kind="stable", ignore_index=True
        )
        _check_present(
            set(ocel.objects["ocel:type"].unique()),
            objects_to_delete,
            "object types",
            ocel_path,
        )
        _check_present(
            set(ocel.events["ocel:activity"].unique()),
            events_to_delete,
            "event types",
            ocel_path,
        )
    if objects_to_delete:
        ocel = pm4py.filter_ocel_object_types(
            ocel, objects_to_delete, positive=False
        )
    if events_to_delete:
        ocel = pm4py.filter_ocel_event_attribute(
            ocel, "ocel:activity", events_to_delete, positive=False
        )

    start_times.compute_start_times(
        ocel,
        resource_object_types,
        begin_time_column=event_begin_time_column,
        enable_time_column=event_enable_time_column,
    )
    return ocel


def mine_simulation_model(
    ocel_path: pathlib.Path | str,
    resource_object_types: list[str],
    objects_to_delete: list[str] | None = None,
    events_to_delete: list[str] | None = None,
    reports: visualization.Reports = visualization.Reports.ALL,
    calendar_granularity: resource_profiles.CalendarGranularity = (
        resource_profiles.DEFAULT_GRANULARITY
    ),
    object_relationship_depth: int | None = None,
    allow_silent_objects: bool = False,
    event_begin_time_column: str | None = None,
    event_enable_time_column: str | None = None,
    ocel_version: int = 2,
) -> pathlib.Path:
    ocel_path = pathlib.Path(ocel_path)
    project = artifacts.Project(_create_project_dir(ocel_path))
    logger.info(
        "Mining a simulation model from %s into %s",
        ocel_path,
        project.directory,
    )

    ocel = _preprocessing(
        ocel_path=ocel_path,
        objects_to_delete=objects_to_delete,
        resource_object_types=resource_object_types,
        events_to_delete=events_to_delete,
        event_begin_time_column=event_begin_time_column,
        event_enable_time_column=event_enable_time_column,
        ocel_version=ocel_version,
    )

    ocel = resources.extract_resources(
        ocel=ocel,
        resource_object_types=resource_object_types,
        project=project,
        granularity=calendar_granularity,
    )
    ocel = leading_type_detection.add_silent_object_types(
        ocel=ocel,
        project=project,
        allow_silent_objects=allow_silent_objects,
    )
    # Nothing below writes the log back, and nothing writes columns onto the
    # extended table either, so both are shared.
    extended_table = ocel.get_extended_table()

    leading_type_detection.extract_activity_scopes(extended_table).save(project)
    if reports.any_reports:
        resource_calendars.visualize(project, calendar_granularity)

    training.create_generator_parameters(
        project=project,
        ocel=ocel,
        extended_table=extended_table,
        object_relationship_depth=object_relationship_depth,
    )
    ocpn.discover_and_save(project, ocel)
    if reports.any_reports:
        petri_nets.visualize_ocpn(project)
        object_graphs.visualize_original(project, extended_table)
        index.build(project)

    return project.directory


def simulate(
    project_dir: pathlib.Path | str,
    reports: visualization.Reports = visualization.Reports.ALL,
    save_activity_times: bool = False,
) -> None:
    project = artifacts.Project(pathlib.Path(project_dir))
    logger.info("Simulating the model in %s", project.directory)

    # Matching the whole population at once reproduces the mined cardinalities
    # directly, so it is what runs. Growing the graph link by link is the
    # fallback for a schema it cannot derive a population from.
    if not matching.start_generation(project=project):
        generator.start_generation(project=project)
    if reports.any_reports:
        object_graphs.visualize_generated(project)
        schema_distributions.visualize(project)
        schema_distributions.visualize_comparison(project)

    simulated_events = engine.run_simulation(
        project=project, record_steps=reports.simulation_steps
    )
    if reports.simulation_steps:
        petri_nets.visualize_simulation(project)

    ocel.build_sim_ocel(
        project=project,
        all_events=simulated_events,
        save_activity_times=save_activity_times,
    )
    if reports.any_reports:
        index.build(project)
        logger.info(
            "open %s", project.path(artifacts.DataFile.REPORT_INDEX).as_posix()
        )
