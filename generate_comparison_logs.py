import logging.config
import pathlib
import shutil

import log_config
import raocps
from raocps.visualization import Reports

logging.config.dictConfig(log_config.log_config())


TARGET_DIR = pathlib.Path("five-seeds")

SEEDS = ["1", "2", "3", "4", "5"]


def generate_log(seed: str) -> None:
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/order-management-without-resources.sqlite",
        resource_object_types=[],
        calendar_granularity=raocps.CalendarGranularity.HOUR,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        seed=seed,
        object_type="orders",
        object_count=2000,
        max_objects=13000,
    )
    raocps.simulate(
        project_dir=project_dir, reports=Reports.WITHOUT_SIMULATION_STEPS
    )
    shutil.copy2(
        project_dir / "results" / "ocel-simulated.sqlite",
        TARGET_DIR / f"order-management-without-resources-seed{seed}.sqlite",
    )


if __name__ == "__main__":
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        generate_log(seed)
