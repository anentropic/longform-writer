"""The base for this package's pydantic models."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict


class CheckedModel(BaseModel):
    """
    Strict to the type checker, and as lax as ever when it runs.

    pydantic turns `"5"` into `5`, so a type checker would otherwise accept any
    string for an `int` field. `strict` is only true while type checking.
    """

    model_config = ConfigDict(strict=TYPE_CHECKING)
