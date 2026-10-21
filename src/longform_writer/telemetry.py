"""
Telemetry for every model request: what was asked, what came back, and what it cost.

`LoggedModel` (llm.py) builds a `RequestTelemetry` for each request it sends, succeeded or
not, and hands it to its recorder (`Repository.record_request`, a row of `model_requests`).
What the request was for comes from the `RequestTag` its caller set (`tagged`), which a
context variable carries down through pydantic-ai to the model.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic_ai import ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.exceptions import ModelHTTPError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from datetime import datetime

type RequestStatus = Literal["ok", "error", "cancelled"]


@dataclass(frozen=True)
class RequestTag:
    """
    What a model request was for: its run, conversation, and step or round.

    `conversation` is the one of `llm.session_id` (`story`, `editor`, `revise`); `purpose`
    the caller's name for the call (e.g. `attempt`, `editor attempt`), and `attempt` its
    number. An agent's own retries (an output validator's) share their call's tag. `words` is
    the target word count of a chapter the writer was asked for (its own, else the run's).
    """

    run_id: str
    conversation: str
    step_index: int | None = None
    round_number: int | None = None
    purpose: str | None = None
    attempt: int | None = None
    words: int | None = None


_tag: ContextVar[RequestTag | None] = ContextVar("request_tag", default=None)


@contextmanager
def tagged(tag: RequestTag) -> Generator[None]:
    """Tag the model requests made inside the block (in this task and those it starts)."""
    token = _tag.set(tag)
    try:
        yield
    finally:
        _tag.reset(token)


def current_tag() -> RequestTag | None:
    return _tag.get()


@dataclass(frozen=True)
class RequestTelemetry:
    """One model request: what was sent, and the response, or why there was none."""

    model_id: str
    started_at: datetime
    finished_at: datetime
    status: RequestStatus
    message_count: int
    request_chars: int
    settings: Mapping[str, Any] = field(default_factory=dict[str, Any])
    tag: RequestTag | None = None
    response: ModelResponse | None = None
    error: BaseException | None = None

    def row(self) -> dict[str, object]:
        """The request as a `model_requests` row: its columns and their values."""
        tag = self.tag
        response = self.response
        usage = response.usage if response else None
        details: dict[str, Any] = dict(response.provider_details or {}) if response else {}
        extra_body = cast("Mapping[str, Any]", self.settings.get("extra_body") or {})
        error = self.error
        http_status = error.status_code if isinstance(error, ModelHTTPError) else None
        return {
            "run_id": tag.run_id if tag else None,
            "conversation": tag.conversation if tag else None,
            "step_index": tag.step_index if tag else None,
            "round": tag.round_number if tag else None,
            "purpose": tag.purpose if tag else None,
            "attempt": tag.attempt if tag else None,
            "words": tag.words if tag else None,
            "model_id": self.model_id,
            "session_id": extra_body.get("session_id"),
            "settings_json": _json(self.settings),
            "message_count": self.message_count,
            "request_chars": self.request_chars,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
            "duration_ms": round((self.finished_at - self.started_at).total_seconds() * 1000),
            "status": self.status,
            "error_type": type(error).__name__ if error else None,
            "error": str(error) if error else None,
            "http_status": http_status,
            "error_body_json": _json(error.body)
            if isinstance(error, ModelHTTPError) and error.body is not None
            else None,
            "response_model": response.model_name if response else None,
            "provider": details.get("downstream_provider"),
            "generation_id": response.provider_response_id if response else None,
            "finish_reason": response.finish_reason if response else None,
            "native_finish_reason": details.get("finish_reason"),
            "service_tier": details.get("service_tier"),
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "cache_read_tokens": usage.cache_read_tokens if usage else None,
            "cache_write_tokens": usage.cache_write_tokens if usage else None,
            "reasoning_tokens": usage.details.get("reasoning_tokens") if usage else None,
            "cost": details.get("cost"),
            "upstream_cost": details.get("upstream_inference_cost"),
            "is_byok": details.get("is_byok"),
            "usage_json": _json(usage) if usage else None,
            "provider_details_json": _json(details) if details else None,
            # the whole response, its text and any reasoning included
            "response_json": ModelMessagesTypeAdapter.dump_json([response]).decode()
            if response
            else None,
        }


type Recorder = Callable[[RequestTelemetry], None]


def _json(value: object) -> str:
    """JSON of settings, usage or details; whatever JSON can't hold goes in as text."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    return json.dumps(value, default=str, sort_keys=True)
