"""Driving a scenario through the pipeline inside a throwaway directory."""

import pathlib
import shutil

import scenarios

import raocps
from raocps.core import artifacts

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def first_pass(
    scenario: scenarios.Scenario, workdir: pathlib.Path
) -> pathlib.Path:
    """Run the pipeline on the scenario's original log.

    The log is copied into ``workdir`` first, because the pipeline puts the
    simulation model next to its input and would otherwise litter ``data/``.
    """
    source = REPO_ROOT / scenario.ocel
    log = workdir / source.name
    shutil.copy2(source, log)

    project_dir = raocps.mine_simulation_model(
        ocel_path=log,
        resource_object_types=list(scenario.resource_object_types),
        objects_to_delete=list(scenario.objects_to_delete),
        events_to_delete=list(scenario.events_to_delete),
        object_relationship_depth=scenario.object_relationship_depth,
        allow_silent_objects=scenario.allow_silent_objects,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir, **scenario.generation.as_kwargs()
    )
    raocps.simulate(
        project_dir=project_dir,
        save_activity_times=scenario.read_activity_times,
    )
    return project_dir


def second_pass(
    scenario: scenarios.Scenario,
    first_pass_dir: pathlib.Path,
    workdir: pathlib.Path,
) -> pathlib.Path:
    """Feed the log the first pass simulated back into the pipeline.

    Nothing is deleted this time round: the object and event types named by
    the scenario are already absent from the simulated log.
    """
    if scenario.second_pass is None:
        raise ValueError(f"scenario {scenario.name} has no second pass")

    simulated = artifacts.path(
        first_pass_dir, artifacts.DataFile.SIMULATED_OCEL
    )
    log = workdir / f"{scenario.name}-second-pass.sqlite"
    shutil.copy2(simulated, log)

    project_dir = raocps.mine_simulation_model(
        ocel_path=log,
        resource_object_types=list(scenario.resource_object_types),
        event_begin_time_column=(
            raocps.BEGIN_TIME_COLUMN if scenario.read_activity_times else None
        ),
        event_enable_time_column=(
            raocps.ENABLE_TIME_COLUMN if scenario.read_activity_times else None
        ),
        allow_silent_objects=scenario.allow_silent_objects,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir, **scenario.second_pass.as_kwargs()
    )
    raocps.simulate(
        project_dir=project_dir,
        save_activity_times=scenario.read_activity_times,
    )
    return project_dir
