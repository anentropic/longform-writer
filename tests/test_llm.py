"""Tests for per-step model settings sent to OpenRouter."""

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from longform_writer.config import GenerationSettings
from longform_writer.domain import StepSettings
from longform_writer.llm import make_model_settings, reasoning_label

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
    def test_without_one_the_models_own_is_sent(self):
        sent = make_model_settings(settings({"openrouter_reasoning": {"effort": "low"}}))
        assert sent.get("openrouter_reasoning") == {"effort": "low"}

    def test_an_effort_replaces_the_models_level(self):
        own = {"openrouter_reasoning": {"enabled": False, "exclude": True}}
        sent = make_model_settings(settings(own, reasoning="high"))
        assert sent.get("openrouter_reasoning") == {"exclude": True, "effort": "high"}

    def test_an_effort_turns_reasoning_on_or_off_for_any_model(self):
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
    def test_a_budget_leaves_room_for_the_reply(self, max_tokens: int | None, sent: dict[str, Any]):
        own = settings({"openrouter_reasoning": {"max_tokens": 2048}}, max_tokens=max_tokens)
        assert make_model_settings(own).get("openrouter_reasoning") == sent

    def test_max_is_sent_as_is(self):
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
    def test_label(self, extras: Mapping[str, Any], reasoning: ReasoningEffort | None, label: str):
        assert reasoning_label(settings(extras, reasoning=reasoning)) == label

    def test_run_efforts_are_validated(self):
        with pytest.raises(ValidationError):
            GenerationSettings.model_validate({"planner_reasoning": "extreme"})
