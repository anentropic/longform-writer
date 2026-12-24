"""Pydantic AI wiring: the writer agent, OpenRouter models and per-step model settings."""

import asyncio
import logging
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast, override

from pydantic_ai import Agent, ModelRequest, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from longform_writer.telemetry import RequestTelemetry, current_tag

if TYPE_CHECKING:
    from pydantic_ai import ModelMessage
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.settings import ModelSettings

    from longform_writer.domain import StepSettings
    from longform_writer.telemetry import Recorder, RequestStatus

logger = logging.getLogger(__name__)

type ModelFactory = Callable[[str], Model]

# No instructions: the benchmark method uses a bare conversation with no system prompt.
writer_agent = Agent(output_type=str, name="longform-writer")


class OpenRouterModels:
    """Model factory that shares one provider (and HTTP client) across model ids."""

    def __init__(
        self,
        api_key: str,
        *,
        unforced_tool_choice: Collection[str] = (),
        record: Recorder | None = None,
    ) -> None:
        """
        `unforced_tool_choice`: models whose providers refuse a required tool call.

        `record` gets every request's telemetry (`Repository.record_request`).
        """
        self._provider = OpenRouterProvider(api_key=api_key, app_title="longform-writer")
        self._unforced = frozenset(unforced_tool_choice)
        self._record = record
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
            self._models[model_id] = LoggedModel(model, record=self._record)
        return self._models[model_id]


class LoggedModel(WrapperModel):
    """
    A model that logs each request as it's sent, and its reply (or failure) when it's done.

    Every request: an agent's own retries (e.g. an output validator's) included. With a
    `record`er, each request's telemetry (`RequestTelemetry`) goes to it too, tagged with
    what it was for (`telemetry.tagged`).
    """

    def __init__(self, wrapped: Model, *, record: Recorder | None = None) -> None:
        super().__init__(wrapped)
        self._record = record

    @override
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
        started_at = datetime.now(UTC)

        def record(
            status: RequestStatus,
            response: ModelResponse | None = None,
            error: BaseException | None = None,
        ) -> None:
            if self._record is None:
                return
            try:
                self._record(
                    RequestTelemetry(
                        model_id=name,
                        started_at=started_at,
                        finished_at=datetime.now(UTC),
                        status=status,
                        message_count=len(messages),
                        request_chars=_chars(messages),
                        settings=dict(model_settings or {}),
                        tag=current_tag(),
                        response=response,
                        error=error,
                    )
                )
            except Exception:  # telemetry never fails a request
                logger.exception("Couldn't record a request to %s", name)

        try:
            response = await super().request(messages, model_settings, model_request_parameters)
        except BaseException as e:  # cancelled (by Cancel) too: it's re-raised either way
            record("cancelled" if isinstance(e, asyncio.CancelledError) else "error", error=e)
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
        record("ok", response)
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
    holding its prompt cache. Usage accounting is asked for, so replies carry their cost.
    """
    extras = dict(settings.extras)
    extra_body = cast("dict[str, Any]", extras.pop("extra_body", None) or {})
    # the step's min_p, else the model's own (its `models` entry); neither: the provider's
    model_min_p = extras.pop("min_p", None)
    if (min_p := model_min_p if settings.min_p is None else settings.min_p) is not None:
        # min_p isn't a standard OpenAI param; OpenRouter accepts it in the body
        extra_body = {**extra_body, "min_p": min_p}
    merged: dict[str, Any] = {
        # OpenRouter's usage accounting: each reply's cost (kept in `model_requests`)
        "openrouter_usage": {"include": True},
        **extras,  # may give the model's own temperature
        **({} if settings.temperature is None else {"temperature": settings.temperature}),
        "extra_body": {**extra_body, **({"session_id": session_id} if session_id else {})},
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


def reasoning_level(reasoning: object) -> str | None:
    """What an `openrouter_reasoning` setting asks for (effort, token budget, none), if it does."""
    if not isinstance(reasoning, dict):
        return None
    own = cast("dict[str, Any]", reasoning)
    if "effort" in own:
        return str(own["effort"])
    if "max_tokens" in own:
        return f"{own['max_tokens']} tokens"
    return "none" if own.get("enabled") is False else None


def reasoning_label(settings: StepSettings) -> str:
    """The reasoning a step asks for: its effort, else the model's own from config.yaml."""
    if settings.reasoning is not None:
        return settings.reasoning
    level = reasoning_level(settings.extras.get("openrouter_reasoning"))
    return f"{level} (config.yaml)" if level else "model default"
