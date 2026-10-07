"""Tests for the model wiring: request logging and the model factory."""

import logging

import pytest
from pydantic_ai import Agent, ModelMessage, ModelResponse, ModelRetry, TextPart
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from longform_writer.llm import LoggedModel, OpenRouterModels

pytestmark = pytest.mark.anyio


def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart("A reply.")],
        usage=RequestUsage(input_tokens=1200, output_tokens=34),
        finish_reason="stop",
    )


def log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "longform_writer.llm"]


async def test_each_request_is_logged_as_sent_and_its_reply_when_done(
    caplog: pytest.LogCaptureFixture,
):
    model = LoggedModel(FunctionModel(reply, model_name="test/model"))
    agent = Agent(output_type=str, instructions="Be brief.")
    with caplog.at_level(logging.INFO, logger="longform_writer.llm"):
        await agent.run("Hello there.", model=model, model_settings={"max_tokens": 900})

    request, done = log_lines(caplog)
    # 9 chars of instructions, 12 of prompt
    assert request == "Request to test/model: 1 messages, ~21 chars, max_tokens 900"
    assert done.startswith("Reply from test/model in ")
    assert done.endswith("s: 1,200 tokens in, 34 out, finish stop")


async def test_an_agents_own_retries_are_logged_too(caplog: pytest.LogCaptureFixture):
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


async def test_a_failed_request_is_logged_and_raised(caplog: pytest.LogCaptureFixture):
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


def test_the_factory_shares_one_logged_model_per_id():
    models = OpenRouterModels("not-a-key")
    model = models("x-ai/grok-4.7")
    assert isinstance(model, LoggedModel) and model.model_name == "x-ai/grok-4.7"
    assert models("x-ai/grok-4.7") is model
