import json
import pathlib
import typing as t


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, o: t.Any) -> t.Any:
        if isinstance(o, set):
            return sorted(o, key=str)
        return super().default(o)


def save_json_file(save_path: pathlib.Path, value: object) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, cls=CustomJSONEncoder, indent=2)


def load_json_file(save_path: pathlib.Path) -> t.Any:
    with save_path.open(encoding="utf-8") as file:
        return json.load(file)
