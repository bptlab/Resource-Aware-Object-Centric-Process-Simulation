import logging.config

import log_config
import raocps

logging.config.dictConfig(log_config.log_config())


if __name__ == "__main__":
    # Container Logistics
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/container_logistics-denoised.sqlite",
        resource_object_types=["Forklift", "Truck", "Vehicle"],
        objects_to_delete=[],
        allow_silent_objects=True,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        object_count=3,
        max_objects=1000,
        object_type="Customer Order",
    )
    raocps.simulate(project_dir=project_dir)

    # Order Management
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/order-management.sqlite",
        resource_object_types=["employees"],
        objects_to_delete=["products", "customers"],
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        seed="test",
        object_type="orders",
        object_count=10,
        max_objects=1000,
    )
    raocps.simulate(project_dir=project_dir)

    # Triple Choice
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/triplechoicewithseq.jsonocel",
        resource_object_types=[],
        object_relationship_depth=4,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        seed="test",
        object_count=10,
        max_objects=1000,
        object_type="blue_object",
    )
    raocps.simulate(project_dir=project_dir)

    # Example in Paper
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/running-example.jsonocel",
        resource_object_types=["buyer", "packer"],
        allow_silent_objects=True,
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        seed="test",
        object_count=30,
        object_type="order",
    )
    raocps.simulate(project_dir=project_dir)

    # Simple Test
    project_dir = raocps.mine_simulation_model(
        ocel_path="data/simple-testset.jsonocel",
        resource_object_types=["employee"],
    )
    raocps.define_generation_parameters(
        project_dir=project_dir,
        seed="test",
        object_count=100,
        object_type="package",
    )
    raocps.simulate(project_dir=project_dir)
