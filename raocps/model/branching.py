import dataclasses
import typing as t

import pydantic

from raocps.core import artifacts


class Branch(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    #: Carried in memory but not written out: it is the key a branch sits at.
    event_type: str
    percentage: float
    tokens: int
    total_tokens: int

    def to_dict(self) -> dict[str, t.Any]:
        return self.model_dump(exclude={"event_type"})

    @classmethod
    def from_dict(cls, event_type: str, data: dict[str, t.Any]) -> "Branch":
        return cls.model_validate({**data, "event_type": event_type})


@dataclasses.dataclass(frozen=True)
class Branching:
    by_object_type: dict[str, dict[str, tuple[Branch, ...]]]

    def branches(self, object_type: str, place_id: str) -> tuple[Branch, ...]:
        return self.by_object_type.get(object_type, {}).get(place_id, ())

    def to_dict(self) -> dict[str, t.Any]:
        return {
            object_type: {
                place_id: {
                    branch.event_type: branch.to_dict() for branch in branches
                }
                for place_id, branches in places.items()
            }
            for object_type, places in self.by_object_type.items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, t.Any]) -> "Branching":
        return cls(
            {
                object_type: {
                    place_id: tuple(
                        Branch.from_dict(event_type, info)
                        for event_type, info in branches.items()
                    )
                    for place_id, branches in places.items()
                }
                for object_type, places in data.items()
            }
        )

    @classmethod
    def load(cls, project: artifacts.Project) -> "Branching":
        return cls.from_dict(
            project.load(artifacts.DataFile.BRANCHING_PROBABILITIES)
        )

    def save(self, project: artifacts.Project) -> None:
        project.save(artifacts.DataFile.BRANCHING_PROBABILITIES, self.to_dict())
