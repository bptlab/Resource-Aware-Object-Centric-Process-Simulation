# Templates in ``templates/`` use ``__PLACEHOLDER__`` for substitution and
# ``<!-- include: _partial.html -->`` to pull in a shared fragment.

import importlib.resources
import pathlib
import re

_PLACEHOLDER = re.compile(r"__[A-Z0-9_]+__")
_INCLUDE = re.compile(r"<!-- include: ([\w.\-]+) -->")


def load(template: str) -> str:
    text = (
        importlib.resources.files("raocps.visualization")
        .joinpath("templates", template)
        .read_text(encoding="utf-8")
    )
    return _INCLUDE.sub(lambda match: load(match.group(1)), text)


def render(
    template: str, output_path: pathlib.Path, **values: str
) -> pathlib.Path:
    """Keyword names map to placeholders: ``data_json`` fills
    ``__DATA_JSON__``."""
    html = load(template)
    for key, value in values.items():
        html = html.replace(f"__{key.upper()}__", value)

    unfilled = sorted(set(_PLACEHOLDER.findall(html)))
    if unfilled:
        raise ValueError(
            f"{template} still contains {unfilled} after rendering. "
            f"Pass them to render(), lowercased and without the underscores: "
            f"{[placeholder.strip('_').lower() for placeholder in unfilled]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
