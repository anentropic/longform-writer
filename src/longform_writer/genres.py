"""Genre catalogue: each genre has an example story prompt and per-prompt guidance."""

from typing import TYPE_CHECKING, Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

if TYPE_CHECKING:
    from pathlib import Path


class Genre(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    example: str | None = None
    """An example story prompt, pre-filled in the UI when the genre is chosen."""
    background: str | None = None
    """Background context, pre-filled in the UI and injected before the story prompt."""
    steps: dict[str, str] = Field(default_factory=dict[str, str])
    """Prompt name -> guidance injected into that prompt's {genre_guidance} slot."""

    @field_validator("example", "background")
    @classmethod
    def _blank_text_is_none(cls, value: str | None) -> str | None:
        return value.strip() if value and value.strip() else None

    @field_validator("steps", mode="before")
    @classmethod
    def _drop_blank_guidance(cls, value: Any) -> Any:
        # `steps:` with no value parses as None
        if value is None:
            return {}
        if isinstance(value, dict):
            steps = cast("dict[Any, Any]", value)
            return {k: v for k, v in steps.items() if not (v is None or str(v).strip() == "")}
        return value


_GENRES_ADAPTER = TypeAdapter(dict[str, Genre | None])


def load_genres(path: Path) -> dict[str, Genre]:
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ValueError(f"Cannot read genres file {path}: {e}") from e
    try:
        genres = _GENRES_ADAPTER.validate_python(raw or {})
    except ValidationError as e:
        raise ValueError(f"Invalid genres file {path}:\n{e}") from e
    return {name: genre or Genre() for name, genre in genres.items()}
