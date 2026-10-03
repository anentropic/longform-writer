"""Tests for the chapter editor: edit validation, application and its context."""

from typing import TYPE_CHECKING

import pytest
from pydantic_ai import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.domain import StepEdit, StepRecord
from longform_writer.editor import (
    Edit,
    apply_edits,
    check_edits,
    editor_agent,
    editor_message,
)

from .conftest import MINIMAL_CONFIG, make_editor, make_steps, write_workspace

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace

CHAPTER = "Rain fell. She waited. Rain fell again, harder."


def edit(find: str, replace: str = "X") -> Edit:
    return Edit(find=find, replace=replace, reason="Because.")


class TestCheckEdits:
    def test_unique_non_overlapping_edits_are_fine(self):
        assert check_edits(CHAPTER, [edit("She waited."), edit("harder")]) == {}

    def test_missing_and_repeated_finds(self):
        assert check_edits(CHAPTER, [edit("Snow fell."), edit("Rain fell")]) == {
            0: "('Snow fell.'): not found in the chapter",
            1: "('Rain fell'): occurs 2 times",
        }

    def test_overlapping_edits_report_the_later_one(self):
        problems = check_edits(CHAPTER, [edit("She waited. Rain"), edit("waited")])
        assert problems == {1: "('waited'): overlaps edit 1"}

    def test_overlaps_are_checked_against_every_earlier_edit(self):
        # BC and EF don't overlap each other, but EF overlaps the first edit too
        edits = [edit("ABCDEFGH"), edit("BC"), edit("EF")]
        assert check_edits("ABCDEFGHIJ", edits) == {
            1: "('BC'): overlaps edit 1",
            2: "('EF'): overlaps edit 1",
        }
        usable = [StepEdit(e.find, e.replace, e.reason) for e in edits[:1]]
        assert apply_edits("ABCDEFGHIJ", usable) == "XIJ"


def test_apply_edits_keeps_untouched_text():
    edits = [
        StepEdit(find="harder", replace="hard", reason="Simpler."),
        StepEdit(find="She waited. ", replace="", reason="Cut."),
    ]
    assert apply_edits(CHAPTER, edits) == "Rain fell. Rain fell again, hard."


@pytest.mark.anyio
async def test_validator_asks_again_until_every_edit_applies():
    replies = iter(
        [
            [{"find": "Snow fell.", "replace": "X", "reason": "R."}],
            [{"find": "She waited.", "replace": "She left.", "reason": "R."}],
        ]
    )
    retries: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        if isinstance(last, RetryPromptPart):
            retries.append(last.model_response())
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"edits": next(replies)})]
        )

    result = await editor_agent.run("Edit it.", model=FunctionModel(respond), deps=CHAPTER)
    assert [e.find for e in result.output.edits] == ["She waited."]
    assert len(retries) == 1
    assert "- edit 1 ('Snow fell.'): not found in the chapter" in retries[0]


def records(workspace: Workspace) -> list[StepRecord]:
    """Brainstorm, plan and chapters 1-3, done except the last chapter."""
    steps = make_steps(workspace)
    return [
        StepRecord(
            step=step,
            status="done" if step.index < 5 else "pending",
            output=f"{step.label} text." if step.index < 5 else None,
            attempts=1,
            input_tokens=None,
            output_tokens=None,
            started_at=None,
            finished_at=None,
        )
        for step in steps
    ]


def test_editor_message_has_context_steps_and_recent_chapters(tmp_path: Path):
    config = MINIMAL_CONFIG + "editor:\n  context_steps: [plan]\n  recent_chapters: 1\n"
    workspace = load_workspace(write_workspace(tmp_path, config=config))
    steps = records(workspace)
    message = editor_message(steps, steps[-1], "Draft of 3.", make_editor(workspace))
    assert message == (
        "## Plan\n\nPlan text.\n\n"
        "## Chapter 2 (already edited, for context)\n\nChapter 2 text.\n\n"
        "# Chapter 3: edit this chapter\n\nDraft of 3."
    )


def test_editor_message_without_context(workspace: Workspace):
    steps = records(workspace)
    editor = make_editor(workspace)
    assert (editor.context_steps, editor.recent_chapters) == ([], 2)
    message = editor_message(steps, steps[-1], "Draft.", editor)
    assert message.startswith("## Chapter 1 (already edited, for context)")
    assert "Brainstorm" not in message and "Plan" not in message
