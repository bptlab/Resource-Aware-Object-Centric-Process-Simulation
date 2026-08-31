class Marking:
    """Which object ids sit in which place, per object type.

    A place holds a multiset: the same id may sit in one place more than once.
    """

    def __init__(self, place_ids_by_type: dict[str, tuple[str, ...]]) -> None:
        self._tokens: dict[str, dict[str, dict[str, int]]] = {
            object_type: {place_id: {} for place_id in place_ids}
            for object_type, place_ids in place_ids_by_type.items()
        }

    def add_place(self, object_type: str, place_id: str) -> None:
        self._tokens.setdefault(object_type, {}).setdefault(place_id, {})

    def add(self, object_type: str, place_id: str, object_id: str) -> None:
        tokens = self._tokens[object_type].setdefault(place_id, {})
        tokens[object_id] = tokens.get(object_id, 0) + 1

    def remove(self, object_type: str, place_id: str, object_id: str) -> int:
        tokens = self._tokens[object_type].get(place_id, {})
        count = tokens.get(object_id, 0)
        if count <= 0:
            raise ValueError(
                f"{object_type}/{place_id} holds no token for {object_id}"
            )
        if count == 1:
            del tokens[object_id]
        else:
            tokens[object_id] = count - 1
        return 1

    def count(self, object_type: str, place_id: str, object_id: str) -> int:
        return self._tokens[object_type].get(place_id, {}).get(object_id, 0)

    def object_ids(self, object_type: str, place_id: str) -> set[str]:
        tokens = self._tokens[object_type].get(place_id, {})
        return {object_id for object_id, count in tokens.items() if count > 0}

    def flatten(self) -> dict[str, list[str]]:
        flat: dict[str, list[str]] = {}
        for object_type, places in self._tokens.items():
            for place_id, tokens in places.items():
                object_ids = [
                    object_id
                    for object_id, count in tokens.items()
                    for _ in range(count)
                ]
                if object_ids:
                    flat[f"{object_type}.{place_id}"] = sorted(object_ids)
        return flat
