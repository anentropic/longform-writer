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
