import pydantic

from raocps.core import artifacts


class ActivityScope(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)

    leading_type: str
    allowed_types: tuple[str, ...]
    candidates: tuple[str, ...]


class ActivityScopes(pydantic.RootModel[dict[str, ActivityScope]]):
    def __contains__(self, activity: str) -> bool:
        return activity in self.root

    def __getitem__(self, activity: str) -> ActivityScope:
        return self.root[activity]

    def leading_type_of(self, activity: str) -> str | None:
        entry = self.root.get(activity)
        return entry.leading_type if entry is not None else None

    @property
    def leading_type_by_activity(self) -> dict[str, str]:
        return {
            activity: entry.leading_type
            for activity, entry in self.root.items()
        }

    @property
    def allowed_types_by_activity(self) -> dict[str, list[str]]:
        return {
            activity: list(entry.allowed_types)
            for activity, entry in self.root.items()
        }

    @property
    def object_types(self) -> set[str]:
        return {
            object_type
            for entry in self.root.values()
            for object_type in (entry.leading_type, *entry.allowed_types)
        }

    def with_activity(
        self, activity: str, entry: ActivityScope
    ) -> "ActivityScopes":
        if activity in self.root:
            return self
        return ActivityScopes({**self.root, activity: entry})

    @classmethod
    def load(cls, project: artifacts.Project) -> "ActivityScopes":
        return cls.model_validate(
            project.load(artifacts.DataFile.ACTIVITY_SCOPES)
        )

    def save(self, project: artifacts.Project) -> None:
        project.save(artifacts.DataFile.ACTIVITY_SCOPES, self.model_dump())
