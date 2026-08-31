"""The object types mining invents to give an activity a leading type.

An activity needs one object type that appears exactly once in every one of its
events: that object is what the simulation drives the activity with. The usual
reason a log has no such type for an activity is that the type that did drive it
was declared a resource and lifted out -- a departure driven by one vehicle
leaves behind only the containers, of which there are many.

With ``allow_silent_objects`` set, mining invents one instead of giving up: one
object per occurrence of the activity, related to whatever else that occurrence
touched. Being unique per event by construction, it is a valid leading type.

Those objects are real to the simulation and absent from its log -- they stand
in for something the log never recorded, so writing them out would be inventing
observations. This module records which types they are, so that the half of the
pipeline that removes them agrees with the half that added them.
"""

import re

import pydantic

from raocps.core import artifacts

PREFIX = "silent_"


def type_name(activity: str) -> str:
    """The silent object type for *activity*, without whitespace in it."""
    return PREFIX + re.sub(r"\s+", "_", activity.strip())


def unique_type_name(activity: str, taken: set[str]) -> str:
    """:func:`type_name`, made to differ from every name in *taken*.

    Squeezing whitespace can map two activities onto one name, and an object
    type the log already holds can collide with either.
    """
    candidate = type_name(activity)
    suffix = 1
    while candidate in taken:
        suffix += 1
        candidate = f"{type_name(activity)}_{suffix}"
    return candidate


class SilentObjectTypes(pydantic.RootModel[dict[str, str]]):
    """Activity -> the silent object type invented to lead it."""

    @property
    def object_types(self) -> set[str]:
        return set(self.root.values())

    def save(self, project: artifacts.Project) -> None:
        project.save(artifacts.DataFile.SILENT_OBJECT_TYPES, self.model_dump())

    @classmethod
    def load(cls, project: artifacts.Project) -> "SilentObjectTypes":
        """What mining invented, or nothing if it invented nothing.

        Tolerant of the file being absent, unlike the other artifacts: a project
        mined before silent objects existed has no such file, and it holds none.
        """
        if not project.exists(artifacts.DataFile.SILENT_OBJECT_TYPES):
            return cls({})
        return cls.model_validate(
            project.load(artifacts.DataFile.SILENT_OBJECT_TYPES)
        )
