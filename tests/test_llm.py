"""Tests for the model wiring: settings sent to OpenRouter, request logging, the factory."""

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import ValidationError
from pydantic_ai import Agent, ModelMessage, ModelResponse, ModelRetry, TextPart, ThinkingPart
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from longform_writer.config import GenerationSettings
from longform_writer.domain import StepSettings
from longform_writer.llm import (
    LoggedModel,
    OpenRouterModels,
    make_model_settings,
    provider_of,
    reasoning_label,
    session_id,
)
from longform_writer.telemetry import RequestTag, RequestTelemetry, tagged

if TYPE_CHECKING:
    from collections.abc import Mapping

    from longform_writer.config import ReasoningEffort


def settings(
    extras: Mapping[str, Any] | None = None,
    reasoning: ReasoningEffort | None = None,
    max_tokens: int | None = None,
) -> StepSettings:
    return StepSettings(
        temperature=0.7,
        min_p=0.1,
        max_tokens=max_tokens,
        min_response_chars=0,
        extras=dict(extras or {}),
        reasoning=reasoning,
    )


class TestReasoningEffort:
    def test_without_one_the_models_own_is_sent(self) -> None:
        sent = make_model_settings(settings({"openrouter_reasoning": {"effort": "low"}}))
        assert sent.get("openrouter_reasoning") == {"effort": "low"}

    def test_an_effort_replaces_the_models_level(self) -> None:
        own = {"openrouter_reasoning": {"enabled": False, "exclude": True}}
        sent = make_model_settings(settings(own, reasoning="high"))
        assert sent.get("openrouter_reasoning") == {"exclude": True, "effort": "high"}

    def test_an_effort_turns_reasoning_on_or_off_for_any_model(self) -> None:
        on = make_model_settings(settings(reasoning="medium"))
        assert on.get("openrouter_reasoning") == {"effort": "medium"}
        off = make_model_settings(
            settings({"openrouter_reasoning": {"max_tokens": 2000}}, reasoning="none")
        )
        assert off.get("openrouter_reasoning") == {"effort": "none"}

    @pytest.mark.parametrize(
        ("max_tokens", "sent"),
        [
            (None, {"max_tokens": 2048}),  # no cap: as it is
            (2049, {"max_tokens": 2048}),
            (2048, {"max_tokens": 1024}),  # cut to leave room for the reply
            (2047, {"enabled": False}),  # half of it is under the minimum budget
        ],
    )
    def test_a_budget_leaves_room_for_the_reply(
        self, max_tokens: int | None, sent: dict[str, Any]
    ) -> None:
        own = settings({"openrouter_reasoning": {"max_tokens": 2048}}, max_tokens=max_tokens)
        assert make_model_settings(own).get("openrouter_reasoning") == sent

    def test_max_is_sent_as_is(self) -> None:
        # not one of pydantic-ai's efforts, which sends the setting to OpenRouter unchanged
        sent = make_model_settings(settings(reasoning="max"))
        assert sent.get("openrouter_reasoning") == {"effort": "max"}

    @pytest.mark.parametrize(
        ("extras", "reasoning", "label"),
        [
            ({}, None, "model default"),
            ({"openrouter_reasoning": {"effort": "low"}}, None, "low (config.yaml)"),
            ({"openrouter_reasoning": {"enabled": False}}, None, "none (config.yaml)"),
            ({"openrouter_reasoning": {"max_tokens": 900}}, None, "900 tokens (config.yaml)"),
            ({"openrouter_reasoning": {"effort": "low"}}, "xhigh", "xhigh"),
            ({"openrouter_reasoning": {"enabled": False}}, "max", "max"),
        ],
    )
    def test_label(
        self, extras: Mapping[str, Any], reasoning: ReasoningEffort | None, label: str
    ) -> None:
        assert reasoning_label(settings(extras, reasoning=reasoning)) == label

    def test_run_efforts_are_validated(self) -> None:
        with pytest.raises(ValidationError):
            GenerationSettings.model_validate({"planner_reasoning": "extreme"})


# --- request logging and the model factory ---


def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart("A reply.")],
        usage=RequestUsage(input_tokens=1200, output_tokens=34),
        finish_reason="stop",
    )


def log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "longform_writer.llm"]


@pytest.mark.anyio
async def test_each_request_is_logged_as_sent_and_its_reply_when_done(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = LoggedModel(FunctionModel(reply, model_name="test/model"))
    agent = Agent(output_type=str, instructions="Be brief.")
    with caplog.at_level(logging.INFO, logger="longform_writer.llm"):
        await agent.run("Hello there.", model=model, model_settings={"max_tokens": 900})

    request, done = log_lines(caplog)
    # 9 chars of instructions, 12 of prompt
    assert request == "Request to test/model: 1 messages, ~21 chars, max_tokens 900"
    assert done.startswith("Reply from test/model in ")
    assert done.endswith("s: 1,200 tokens in, 34 out, finish stop")


@pytest.mark.anyio
async def test_a_reply_logs_the_providers_own_finish_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def stopped(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("A reply.")],
            finish_reason="stop",
            provider_details={"finish_reason": "end_turn"},
        )

    model = LoggedModel(FunctionModel(stopped, model_name="test/model"))
    with caplog.at_level(logging.INFO, logger="longform_writer.llm"):
        await Agent(output_type=str).run("Hello.", model=model)

    _request, done = log_lines(caplog)
    assert done.endswith("finish stop (end_turn)")


@pytest.mark.anyio
async def test_an_agents_own_retries_are_logged_too(caplog: pytest.LogCaptureFixture) -> None:
    model = LoggedModel(FunctionModel(reply, model_name="test/model"))
    agent = Agent(output_type=str, retries=1)
    checked: list[str] = []

    @agent.output_validator
    def once_more(output: str) -> str:
        checked.append(output)
        if len(checked) == 1:
            raise ModelRetry("Again.")
        return output

    with caplog.at_level(logging.INFO, logger="longform_writer.llm"):
        await agent.run("Hello.", model=model)

    lines = log_lines(caplog)
    assert [line.split()[0] for line in lines] == ["Request", "Reply", "Request", "Reply"]
    assert "3 messages" in lines[2] and "max_tokens none" in lines[2]


@pytest.mark.anyio
async def test_a_failed_request_is_logged_and_raised(caplog: pytest.LogCaptureFixture) -> None:
    def unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(503, "test/model")

    model = LoggedModel(FunctionModel(unavailable, model_name="test/model"))
    with (
        caplog.at_level(logging.INFO, logger="longform_writer.llm"),
        pytest.raises(ModelHTTPError),
    ):
        await Agent(output_type=str).run("Hello.", model=model)

    _request, failed = log_lines(caplog)
    assert failed.startswith("No reply from test/model after ")
    assert "s: ModelHTTPError: status_code: 503" in failed


@pytest.mark.anyio
async def test_a_cancelled_request_is_logged_and_still_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    started = asyncio.Event()

    async def hang(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    model = LoggedModel(FunctionModel(hang, model_name="test/model"))
    with caplog.at_level(logging.INFO, logger="longform_writer.llm"):
        task = asyncio.create_task(Agent(output_type=str).run("Hello.", model=model))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    _request, cancelled = log_lines(caplog)
    assert cancelled.startswith("No reply from test/model after ")
    assert cancelled.endswith("s: cancelled")


def test_a_session_is_sent_with_min_p_and_any_extra_body() -> None:
    settings = replace(
        StepSettings(temperature=0.7, min_p=0.1, max_tokens=None, min_response_chars=0),
        extras={"extra_body": {"top_k": 40}},
    )
    sent = make_model_settings(settings, session_id=session_id("run1", "story", "m/one"))
    assert sent.get("extra_body") == {"top_k": 40, "min_p": 0.1, "session_id": "run1:story:m/one"}
    assert "session_id" not in cast(
        "dict[str, Any]", make_model_settings(settings).get("extra_body")
    )


class TestSampling:
    def unset(self, extras: Mapping[str, Any] | None = None) -> StepSettings:
        return StepSettings(
            temperature=None,
            min_p=None,
            max_tokens=None,
            min_response_chars=0,
            extras=dict(extras or {}),
        )

    def test_unset_leaves_them_to_the_provider(self) -> None:
        sent = cast("dict[str, Any]", make_model_settings(self.unset()))
        assert "temperature" not in sent
        assert "min_p" not in sent["extra_body"]

    def test_unset_takes_the_models_own(self) -> None:
        own = self.unset({"temperature": 1.0, "min_p": 0.05})
        sent = cast("dict[str, Any]", make_model_settings(own))
        assert (sent["temperature"], sent["extra_body"]["min_p"]) == (1.0, 0.05)
        assert "min_p" not in sent  # only in the body
        assert own.sampling == "temperature 1.0 · min_p 0.05"

    def test_a_steps_own_replace_the_models(self) -> None:
        own = replace(self.unset({"temperature": 1.0, "min_p": 0.05}), temperature=0.6, min_p=0.2)
        sent = cast("dict[str, Any]", make_model_settings(own))
        assert (sent["temperature"], sent["extra_body"]["min_p"]) == (0.6, 0.2)
        assert "min_p" not in sent

    def test_label_says_default_when_unset(self) -> None:
        assert self.unset().sampling == "temperature default · min_p default"


def test_provider_of_a_response() -> None:
    routed = ModelResponse(parts=[], provider_details={"downstream_provider": "Google"})
    assert (provider_of(routed), provider_of(ModelResponse(parts=[]))) == ("Google", None)


def test_the_factory_shares_one_logged_model_per_id() -> None:
    models = OpenRouterModels("not-a-key")
    model = models("x-ai/grok-4.7")
    assert isinstance(model, LoggedModel) and model.model_name == "x-ai/grok-4.7"
    assert models("x-ai/grok-4.7") is model


def test_the_factory_doesnt_force_tool_calls_on_models_that_refuse_it() -> None:
    models = OpenRouterModels("not-a-key", unforced_tool_choice=["meta/muse-spark-1.3"])
    assert models("meta/muse-spark-1.3").profile.get("supports_forced_tool_choice") is False
    assert models("x-ai/grok-4.7").profile.get("supports_forced_tool_choice") is True


# --- telemetry ---


def openrouter_reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """A reply carrying what OpenRouter's do (as pydantic-ai maps them)."""
    return ModelResponse(
        parts=[ThinkingPart("Hmm."), TextPart("A reply.")],
        usage=RequestUsage(
            input_tokens=1200,
            output_tokens=340,
            cache_read_tokens=1000,
            cache_write_tokens=150,
            details={"reasoning_tokens": 300},
        ),
        provider_response_id="gen-123",
        finish_reason="stop",
        provider_details={
            "downstream_provider": "Google",
            "finish_reason": "STOP",
            "service_tier": "flex",
            "cost": 0.0042,
            "upstream_inference_cost": 0.004,
            "is_byok": False,
        },
    )


@pytest.mark.anyio
async def test_a_request_is_recorded_with_its_tag_usage_and_cost() -> None:
    records: list[RequestTelemetry] = []
    model = LoggedModel(
        FunctionModel(openrouter_reply, model_name="test/model"), record=records.append
    )
    tag = RequestTag("run1", "story", 3, purpose="attempt", attempt=2)
    with tagged(tag):
        await Agent(output_type=str).run(
            "Hello.", model=model, model_settings={"extra_body": {"session_id": "s1"}}
        )

    (record,) = records
    assert (record.tag, record.status, record.model_id) == (tag, "ok", "test/model")
    row = record.row()
    assert {k: row[k] for k in ("run_id", "conversation", "step_index", "purpose", "attempt")} == {
        "run_id": "run1",
        "conversation": "story",
        "step_index": 3,
        "purpose": "attempt",
        "attempt": 2,
    }
    assert row["session_id"] == "s1"
    assert (row["response_model"], row["provider"], row["generation_id"]) == (
        "test/model",  # FunctionModel's; OpenRouter's name the model that served it
        "Google",
        "gen-123",
    )
    assert (row["finish_reason"], row["native_finish_reason"], row["service_tier"]) == (
        "stop",
        "STOP",
        "flex",
    )
    assert (
        row["input_tokens"],
        row["output_tokens"],
        row["cache_read_tokens"],
        row["cache_write_tokens"],
        row["reasoning_tokens"],
    ) == (1200, 340, 1000, 150, 300)
    assert (row["cost"], row["upstream_cost"], row["is_byok"]) == (0.0042, 0.004, False)
    response_json = row["response_json"]
    assert isinstance(response_json, str) and "Hmm." in response_json  # reasoning kept


@pytest.mark.anyio
async def test_an_untagged_request_is_recorded_without_one() -> None:
    records: list[RequestTelemetry] = []
    model = LoggedModel(FunctionModel(reply), record=records.append)
    await Agent(output_type=str).run("Hello.", model=model)

    (record,) = records
    assert record.tag is None and record.row()["run_id"] is None


@pytest.mark.anyio
async def test_a_failed_or_cancelled_request_is_recorded_too() -> None:
    records: list[RequestTelemetry] = []

    def busy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(429, "test/model", body={"error": "rate limited"})

    with pytest.raises(ModelHTTPError):
        await Agent(output_type=str).run(
            "Hello.", model=LoggedModel(FunctionModel(busy), record=records.append)
        )

    async def slow(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(10)
        raise AssertionError("not reached")

    task = asyncio.create_task(
        Agent(output_type=str).run(
            "Hello.", model=LoggedModel(FunctionModel(slow), record=records.append)
        )
    )
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    failed, cancelled = (r.row() for r in records)
    assert (failed["status"], failed["http_status"], failed["error_body_json"]) == (
        "error",
        429,
        '{"error": "rate limited"}',
    )
    assert (cancelled["status"], cancelled["response_json"]) == ("cancelled", None)


@pytest.mark.anyio
async def test_a_recorder_that_fails_doesnt_fail_the_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(_: RequestTelemetry) -> None:
        raise RuntimeError("disk full")

    model = LoggedModel(FunctionModel(reply, model_name="test/model"), record=broken)
    result = await Agent(output_type=str).run("Hello.", model=model)

    assert result.output == "A reply."
    assert "Couldn't record a request to test/model" in caplog.text


def test_usage_accounting_is_asked_for() -> None:
    assert make_model_settings(settings()).get("openrouter_usage") == {"include": True}
