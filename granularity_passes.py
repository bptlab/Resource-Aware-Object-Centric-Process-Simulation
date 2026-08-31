import logging.config
import pathlib
import shutil
import typing as t

import log_config
import raocps

logging.config.dictConfig(log_config.log_config())


BASE_DIR = pathlib.Path("calendar-granularities")

#: How many mine/simulate round trips to chain per granularity. One pass shows
#: whether the round trip is faithful at all; several show whether what it
#: distorts settles or compounds.
PASSES = 5

GRANULARITIES = (
    raocps.CalendarGranularity.QUARTER_HOUR,
    raocps.CalendarGranularity.HALF_HOUR,
    raocps.CalendarGranularity.HOUR,
)


def repeated_passes(
    *,
    source_file: pathlib.Path,
    target_dir: pathlib.Path,
    resource_object_types: list[str],
    objects_to_delete: list[str],
    calendar_granularity: raocps.CalendarGranularity,
    allow_silent_objects: bool = False,
    events_to_delete: list[str] | None = None,
    passes: int = PASSES,
    **generation: t.Any,
) -> None:
    # The log is copied in first so that every artifact of every pass lands
    # under its granularity directory, beside the log it was mined from.
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / source_file.name
    shutil.copy2(source_file, log_file)

    for index in range(1, passes + 1):
        project_dir = raocps.mine_simulation_model(
            ocel_path=log_file,
            resource_object_types=resource_object_types,
            # Whatever the first pass deleted never reached the simulated log.
            objects_to_delete=objects_to_delete if index == 1 else [],
            events_to_delete=events_to_delete if index == 1 else [],
            allow_silent_objects=allow_silent_objects,
            calendar_granularity=calendar_granularity,
        )
        raocps.define_generation_parameters(
            project_dir=project_dir,
            **generation,
        )
        raocps.simulate(
            project_dir=project_dir,
            reports=raocps.Reports.WITHOUT_SIMULATION_STEPS,
        )
        log_file = target_dir / f"{source_file.stem}-pass{index}.sqlite"
        shutil.copy2(
            project_dir / "results" / "ocel-simulated.sqlite", log_file
        )


if __name__ == "__main__":
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    for granularity in GRANULARITIES:
        suffix = f"{granularity.value}min"

        # Container Logistics.
        repeated_passes(
            source_file=pathlib.Path(
                "data/container_logistics-denoised.sqlite"
            ),
            target_dir=BASE_DIR / f"container-logistics-{suffix}",
            resource_object_types=["Forklift", "Truck", "Vehicle"],
            objects_to_delete=[],
            allow_silent_objects=True,
            calendar_granularity=granularity,
            seed="test",
            object_type="Customer Order",
            object_count=573,
            max_objects=20000,
        )
        # Order Management
        repeated_passes(
            source_file=pathlib.Path("data/order-management.sqlite"),
            target_dir=BASE_DIR / f"order-management-{suffix}",
            resource_object_types=["employees"],
            objects_to_delete=["products", "customers"],
            calendar_granularity=granularity,
            seed="test",
            object_type="orders",
            object_count=2000,
            max_objects=13000,
        )
