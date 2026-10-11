"""Pydantic AI wiring: the writer agent, OpenRouter models and per-step model settings."""

import asyncio
import logging
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

from pydantic_ai import Agent, ModelRequest, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.settings import ModelSettings

    from longform_writer.domain import StepSettings

logger = logging.getLogger(__name__)

type ModelFactory = Callable[[str], Model]

# No instructions: the benchmark method uses a bare conversation with no system prompt.
writer_agent = Agent(output_type=str, name="longform-writer")


class OpenRouterModels:
    """Model factory that shares one provider (and HTTP client) across model ids."""

    def __init__(self, api_key: str, *, unforced_tool_choice: Collection[str] = ()) -> None:
        """`unforced_tool_choice`: models whose providers refuse a required tool call."""
        self._provider = OpenRouterProvider(api_key=api_key, app_title="longform-writer")
        self._unforced = frozenset(unforced_tool_choice)
        self._models: dict[str, Model] = {}

    def __call__(self, model_id: str) -> Model:
        if model_id not in self._models:
            # an output tool's call is then asked for with `auto`, and checked for, not required
            model = OpenRouterModel(
                model_id,
                provider=self._provider,
                profile={"supports_forced_tool_choice": False}
                if model_id in self._unforced
                else None,
            )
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
        except BaseException as e:  # cancelled (by Cancel) too: it's re-raised either way
            logger.info(
                "No reply from %s after %.1fs: %s",
                name,
                time.monotonic() - start,
                "cancelled"
                if isinstance(e, asyncio.CancelledError)
                else f"{type(e).__name__}: {e}",
            )
            raise
        # the provider's own reason too (e.g. `refusal`, behind OpenRouter's `content_filter`)
        native = (response.provider_details or {}).get("finish_reason")
        logger.info(
            "Reply from %s in %.1fs: %s tokens in, %s out, finish %s%s",
            name,
            time.monotonic() - start,
            f"{response.usage.input_tokens:,}",
            f"{response.usage.output_tokens:,}",
            response.finish_reason or "unknown",
            f" ({native})" if native and native != response.finish_reason else "",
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


def make_model_settings(
    settings: StepSettings, *, session_id: str | None = None
) -> OpenRouterModelSettings:
    """
    Build model settings; per-model extras from config may add any OpenRouter setting.

    `session_id` (`session_id`) has OpenRouter keep routing a conversation to the provider
    holding its prompt cache.
    """
    extras = dict(settings.extras)
    extra_body = cast("dict[str, Any]", extras.pop("extra_body", None) or {})
    merged: dict[str, Any] = {
        **extras,
        "temperature": settings.temperature,
        # min_p isn't a standard OpenAI param; OpenRouter accepts it in the body
        "extra_body": {
            **extra_body,
            "min_p": settings.min_p,
            **({"session_id": session_id} if session_id else {}),
        },
    }
    if settings.max_tokens is not None:  # else the model's own output limit
        merged["max_tokens"] = settings.max_tokens
    if settings.reasoning is not None:
        merged["openrouter_reasoning"] = {
            **_other_reasoning_keys(merged.get("openrouter_reasoning")),
            "effort": settings.reasoning,
        }
    elif settings.max_tokens is not None and isinstance(
        reasoning := merged.get("openrouter_reasoning"), dict
    ):
        merged["openrouter_reasoning"] = _fit_budget(
            cast("dict[str, Any]", reasoning), settings.max_tokens
        )
    return cast("OpenRouterModelSettings", merged)


def session_id(run_id: str, conversation: str, model_id: str) -> str:
    """
    OpenRouter's session for one of a run's conversations (`story`, `editor`, `revise`).

    One per model too: each provider caches a model's prompts apart. Without one, OpenRouter
    only keeps to a provider after a cache hit, so the first follow-up may go elsewhere.
    """
    return f"{run_id}:{conversation}:{model_id}"[:256]  # OpenRouter's limit


def provider_of(response: ModelResponse) -> str | None:
    """The provider OpenRouter sent a request to (e.g. Google, Google AI Studio), if it said."""
    provider = (response.provider_details or {}).get("downstream_provider")
    return provider if isinstance(provider, str) else None


def providers_of(messages: Iterable[ModelMessage]) -> list[str]:
    """The providers of the responses among `messages`, once each, in order."""
    found = (provider_of(m) for m in messages if isinstance(m, ModelResponse))
    return list(dict.fromkeys(p for p in found if p))


# the smallest reasoning budget Anthropic (and OpenRouter) take
MIN_REASONING_BUDGET = 1024


def _fit_budget(reasoning: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    """
    A reasoning token budget cut to leave room for the reply, which must be under max_tokens.

    Halved to fit, or reasoning switched off if half of max_tokens is under the minimum budget.
    """
    budget = reasoning.get("max_tokens")
    if not isinstance(budget, int) or budget < max_tokens:
        return reasoning
    if max_tokens // 2 < MIN_REASONING_BUDGET:
        return {**_other_reasoning_keys(reasoning), "enabled": False}
    return {**reasoning, "max_tokens": max_tokens // 2}


def _other_reasoning_keys(reasoning: object) -> dict[str, Any]:
    """A model's reasoning setting without its level, which an effort replaces (e.g. exclude)."""
    if not isinstance(reasoning, dict):
        return {}
    return {
        k: v
        for k, v in cast("dict[str, Any]", reasoning).items()
        if k not in ("effort", "enabled", "max_tokens")
    }


def reasoning_label(settings: StepSettings) -> str:
    """The reasoning a step asks for: its effort, else the model's own from config.yaml."""
    if settings.reasoning is not None:
        return settings.reasoning
    reasoning = settings.extras.get("openrouter_reasoning")
    if not isinstance(reasoning, dict):
        return "model default"
    own = cast("dict[str, Any]", reasoning)
    if "effort" in own:
        level = str(own["effort"])
    elif "max_tokens" in own:
        level = f"{own['max_tokens']} tokens"
    elif own.get("enabled") is False:
        level = "none"
    else:
        return "model default"
    return f"{level} (config.yaml)"
