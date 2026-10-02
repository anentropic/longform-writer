"""Genre catalogue: genre name -> prompt name -> guidance text injected into that prompt."""

from typing import TYPE_CHECKING

import yaml
from pydantic import TypeAdapter, ValidationError

if TYPE_CHECKING:
    from pathlib import Path

type GenreGuidance = dict[str, str]

_GENRES_ADAPTER = TypeAdapter(dict[str, dict[str, str] | None])


def load_genres(path: Path) -> dict[str, GenreGuidance]:
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ValueError(f"Cannot read genres file {path}: {e}") from e
    try:
        genres = _GENRES_ADAPTER.validate_python(raw or {})
    except ValidationError as e:
        raise ValueError(f"Invalid genres file {path}:\n{e}") from e
    return {
        name: {prompt: text for prompt, text in (guidance or {}).items() if text.strip()}
        for name, guidance in genres.items()
    }
