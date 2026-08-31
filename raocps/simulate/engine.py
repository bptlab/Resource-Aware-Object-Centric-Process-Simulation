import json
import logging
import typing as t

from raocps.core import artifacts, rng
from raocps.model import generation_parameters
from raocps.simulate import events, firing, replay
from raocps.simulate import state as state_module

logger = logging.getLogger(__name__)


def run_simulation(
    project: artifacts.Project, record_steps: bool = False
) -> list[events.Event]:
    """``record_steps`` additionally keeps a marking snapshot after every
    step, which is what the replay report is drawn from."""
    logger.info("Running the simulation")
    parameters = generation_parameters.GenerationParameters.load(project)
    rng.seed_all(parameters.seed)

    state, model = state_module.init_simulation(project)

    steps: list[dict[str, t.Any]] = []

    def record(current_event: events.Event | None) -> None:
        if not record_steps:
            return
        snapshot = replay.make_step_snapshot(state, current_event)
        snapshot["index"] = len(steps)
        steps.append(snapshot)

    record(None)
    while firing.simulation_step(state, model):
        record(state.events_history[-1])

    project.save(artifacts.DataFile.FINAL_MARKING, state.marking.flatten())

    if not record_steps:
        return state.events_history

    markings_path = project.path(artifacts.DataFile.REPORT_SIMULATION_DATA)
    markings_path.parent.mkdir(parents=True, exist_ok=True)
    markings_path.write_text(
        "var __markings_data__="
        + json.dumps({"steps": steps}, separators=(",", ":"))
        + ";"
    )
    return state.events_history
