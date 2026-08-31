import logging
import pathlib
import typing as t

import pm4py
import pydantic

from raocps.core import artifacts

logger = logging.getLogger(__name__)


class GenerationParameters(pydantic.BaseModel):
    object_type: str
    seed: str
    object_count: int
    simulation_start: str = "2026-01-19T00:00:00"
    max_objects: int = 2000
    raise_on_max_objects: bool = True
    #: Both count *proposals* rather than seconds, so a seed always reproduces
    #: the same population however fast the machine is.
    #: Ceiling on the link swaps proposed while fitting the generated object
    #: graph to the mined schema, per generated object, so that the work
    #: available scales with the size of the problem. Reaching it is reported as
    #: a warning: the fit was still improving when it ran out.
    refinement_effort: int = 40
    #: How many proposals in a row may change nothing before the fit counts as
    #: settled. An absolute count, because it measures how much silence is
    #: convincing rather than how much work there is to do. Raising it fits
    #: closer for steeply diminishing returns -- twenty times this value roughly
    #: halves the remaining distance for ten times the time.
    refinement_patience: int = 2000

    def save(self, project: artifacts.Project) -> None:
        project.save(
            artifacts.DataFile.GENERATION_PARAMETERS, self.model_dump()
        )

    @classmethod
    def load(cls, project: artifacts.Project) -> "GenerationParameters":
        return cls.model_validate(
            project.load(artifacts.DataFile.GENERATION_PARAMETERS)
        )

    @classmethod
    def load_if_present(
        cls, project: artifacts.Project
    ) -> "GenerationParameters | None":
        if not project.exists(artifacts.DataFile.GENERATION_PARAMETERS):
            return None
        try:
            return cls.load(project)
        except pydantic.ValidationError:
            logger.warning(
                "Ignoring %s: it does not match the parameters this version"
                " expects, deriving them from the log instead",
                project.path(artifacts.DataFile.GENERATION_PARAMETERS),
            )
            return None

    @classmethod
    def from_log(
        cls,
        ocel: pm4py.OCEL,
        object_types: list[str],
    ) -> "GenerationParameters":
        sorted_object_types = sorted(object_types)
        default_object_type = sorted_object_types[0]

        object_type_count = len(
            ocel.objects[ocel.objects["ocel:type"] == default_object_type]
        )
        default_count = max(1, round(0.1 * object_type_count))

        return cls(
            object_type=default_object_type,
            seed="test",
            object_count=default_count,
        )


def define_generation_parameters(
    *,
    project_dir: pathlib.Path | str,
    object_type: str | None = None,
    seed: str | None = None,
    object_count: int | None = None,
    max_objects: int | None = None,
    simulation_start: str | None = None,
    raise_on_max_objects: bool | None = None,
    refinement_effort: int | None = None,
    refinement_patience: int | None = None,
) -> GenerationParameters:

    project = artifacts.Project(pathlib.Path(project_dir))

    overrides: dict[str, t.Any] = {
        "object_type": object_type,
        "seed": seed,
        "object_count": object_count,
        "max_objects": max_objects,
        "simulation_start": simulation_start,
        "raise_on_max_objects": raise_on_max_objects,
        "refinement_effort": refinement_effort,
        "refinement_patience": refinement_patience,
    }
    # What mining left on disk is the starting point, so naming one field here
    # does not reset the rest.
    generation_parameters_value = GenerationParameters.load(project).model_copy(
        update={
            name: value
            for name, value in overrides.items()
            if value is not None
        }
    )

    generation_parameters_value.save(project)
    return generation_parameters_value
