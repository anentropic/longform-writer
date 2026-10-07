"""Pydantic AI wiring: the writer agent, OpenRouter models and per-step model settings."""

import logging
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai import Agent, ModelRequest
from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage, ModelResponse
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.settings import ModelSettings

    from longform_writer.domain import StepSettings

logger = logging.getLogger(__name__)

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
            model = OpenRouterModel(model_id, provider=self._provider)
            self._models[model_id] = LoggedModel(model)
        return self._models[model_id]


class LoggedModel(WrapperModel):
    """
    A model that logs each request as it's sent, and its reply (or failure) when it's done.

    Every request: an agent's own retries (e.g. an output validator's) included.
    """

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        name = self.model_name
        max_tokens = (model_settings or {}).get("max_tokens")
        logger.info(
            "Request to %s: %d messages, ~%s chars, max_tokens %s",
            name,
            len(messages),
            f"{_chars(messages):,}",
            "none" if max_tokens is None else max_tokens,
        )
        start = time.monotonic()
        try:
            response = await super().request(messages, model_settings, model_request_parameters)
        except Exception as e:
            logger.info(
                "No reply from %s after %.1fs: %s: %s",
                name,
                time.monotonic() - start,
                type(e).__name__,
                e,
            )
            raise
        logger.info(
            "Reply from %s in %.1fs: %s tokens in, %s out, finish %s",
            name,
            time.monotonic() - start,
            f"{response.usage.input_tokens:,}",
            f"{response.usage.output_tokens:,}",
            response.finish_reason or "unknown",
        )
        return response


def _chars(messages: Sequence[ModelMessage]) -> int:
    """About how much text the messages carry, instructions included."""
    total = 0
    for message in messages:
        if isinstance(message, ModelRequest) and message.instructions:
            total += len(message.instructions)
        for part in message.parts:
            content: object = getattr(part, "content", "")
            total += len(content) if isinstance(content, str) else len(str(content))
    return total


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
