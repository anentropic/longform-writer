"""Pydantic AI wiring: the writer agent, OpenRouter models and per-step model settings."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from longform_writer.domain import StepSettings

type ModelFactory = Callable[[str], Model]

# No instructions: the benchmark method uses a bare conversation with no system prompt.
writer_agent = Agent(output_type=str, name="longform-writer")


class OpenRouterModels:
    """Model factory that shares one provider (and HTTP client) across model ids."""

    def __init__(self, api_key: str) -> None:
        self._provider = OpenRouterProvider(api_key=api_key, app_title="longform-writer")
        self._models: dict[str, Model] = {}

    def __call__(self, model_id: str) -> Model:
        if model_id not in self._models:
            self._models[model_id] = OpenRouterModel(model_id, provider=self._provider)
        return self._models[model_id]


def make_model_settings(settings: StepSettings) -> OpenRouterModelSettings:
    """Build model settings; per-model extras from config may add any OpenRouter setting."""
    extras = dict(settings.extras)
    extra_body = cast("dict[str, Any]", extras.pop("extra_body", None) or {})
    merged: dict[str, Any] = {
        **extras,
        "temperature": settings.temperature,
        # min_p isn't a standard OpenAI param; OpenRouter accepts it in the body
        "extra_body": {**extra_body, "min_p": settings.min_p},
    }
    if settings.max_tokens is not None:  # else the model's own output limit
        merged["max_tokens"] = settings.max_tokens
    return cast("OpenRouterModelSettings", merged)
