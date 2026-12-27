"""Tests for the chapter editor: edit validation, application and its context."""

from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from pydantic_ai import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.domain import StepEdit, StepRecord, StepVersion
from longform_writer.editor import (
    SCAN_HEADING,
    DeslopCheck,
    Edit,
    apply_edits,
    check_edits,
    deslop_editor_agent,
    editor_agent,
    editor_message,
)

from .conftest import MINIMAL_CONFIG, make_editor, make_steps, write_workspace
from .test_deslop import PLAIN

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace

NOW = datetime(2026, 1, 1, tzinfo=UTC)
CHAPTER = "Rain fell. She waited. Rain fell again, harder."


def edit(find: str, replace: str = "X") -> Edit:
    return Edit(find=find, replace=replace, reason="Because.")


class TestCheckEdits:
    def test_unique_non_overlapping_edits_are_fine(self) -> None:
        assert check_edits(CHAPTER, [edit("She waited."), edit("harder")]) == {}

    def test_missing_and_repeated_finds(self) -> None:
        assert check_edits(CHAPTER, [edit("Snow fell."), edit("Rain fell")]) == {
            0: "('Snow fell.'): not found in the chapter",
            1: "('Rain fell'): occurs 2 times",
        }

    def test_overlapping_edits_report_the_later_one(self) -> None:
        problems = check_edits(CHAPTER, [edit("She waited. Rain"), edit("waited")])
        assert problems == {1: "('waited'): overlaps edit 1"}

    def test_overlaps_are_checked_against_every_earlier_edit(self) -> None:
        # BC and EF don't overlap each other, but EF overlaps the first edit too
        edits = [edit("ABCDEFGH"), edit("BC"), edit("EF")]
        assert check_edits("ABCDEFGHIJ", edits) == {
            1: "('BC'): overlaps edit 1",
            2: "('EF'): overlaps edit 1",
        }
        usable = [StepEdit(e.find, e.replace, e.reason) for e in edits[:1]]
        assert apply_edits("ABCDEFGHIJ", usable) == "XIJ"


def test_apply_edits_keeps_untouched_text() -> None:
    edits = [
        StepEdit(find="harder", replace="hard", reason="Simpler."),
        StepEdit(find="She waited. ", replace="", reason="Cut."),
    ]
    assert apply_edits(CHAPTER, edits) == "Rain fell. Rain fell again, hard."


@pytest.mark.anyio
async def test_validator_asks_again_until_every_edit_applies() -> None:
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


def test_editor_message_has_context_steps_and_recent_chapters(tmp_path: Path) -> None:
    config = MINIMAL_CONFIG + "editor:\n  context_steps: [plan]\n  recent_chapters: 1\n"
    workspace = load_workspace(write_workspace(tmp_path, config=config))
    steps = records(workspace)
    message = editor_message(steps, steps[-1], "Draft of 3.", make_editor(workspace))
    assert message == (
        "## Plan\n\nPlan text.\n\n"
        "## Chapter 2 (already edited, for context)\n\nChapter 2 text.\n\n"
        "# Chapter 3: edit this chapter\n\nDraft of 3."
    )


def test_editor_message_without_context(workspace: Workspace) -> None:
    steps = records(workspace)
    editor = make_editor(workspace)
    assert (editor.context_steps, editor.recent_chapters) == ([], 2)
    message = editor_message(steps, steps[-1], "Draft.", editor)
    assert message.startswith("## Chapter 1 (already edited, for context)")
    assert "Brainstorm" not in message and "Plan" not in message


class TestDeslop:
    """The deslop style: the scanner's report with the chapter, its edits scanned again."""

    def test_message_has_the_scanners_report_after_the_chapter(self, workspace: Workspace) -> None:
        steps = records(workspace)
        editor = make_editor(workspace, style="deslop")
        message = editor_message(
            steps, steps[-1], PLAIN, editor, note="Mind the bar.", writer_model="openai/gpt-6"
        )
        chapter, scan = message.split(f"# {SCAN_HEADING}\n\n")
        assert chapter.endswith(f"# Chapter 3: edit this chapter\n\n{PLAIN}\n\n")
        assert scan.startswith("```text\n") and "Sentences are numbered s0.." in scan
        assert scan.endswith("```\n\n# The author's note\n\nMind the bar.")
        assert editor.instructions == "De-slop this Noir chapter."

    def test_a_redo_gets_no_report(self, workspace: Workspace) -> None:
        steps = records(workspace)
        editor = make_editor(workspace, style="deslop")
        message = editor_message(steps, steps[-1], PLAIN, editor, redo="Again, please.")
        assert SCAN_HEADING not in message

    def test_the_standard_style_gets_no_report(self, workspace: Workspace) -> None:
        steps = records(workspace)
        message = editor_message(steps, steps[-1], PLAIN, make_editor(workspace))
        assert SCAN_HEADING not in message

    @pytest.mark.anyio
    async def test_regressions_are_sent_back_once(self) -> None:
        slop = {
            "find": "He didn't stand.",
            "replace": "He didn't stand, leaning back, a testament to the unspoken bond.",
            "reason": "R.",
        }
        replies = iter([[slop], [slop]])
        retries: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            last = messages[-1].parts[-1]
            if isinstance(last, RetryPromptPart):
                retries.append(last.model_response())
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {"edits": next(replies)})]
            )

        check = DeslopCheck(PLAIN, ("gpt", None))
        result = await deslop_editor_agent.run("Edit it.", model=FunctionModel(respond), deps=check)
        # sent the same edits again: kept, as meant
        assert [e.replace for e in result.output.edits] == [slop["replace"]]
        assert len(retries) == 1 and check.rechecked
        assert "new problems" in retries[0]
        assert "gpt tells added: " in retries[0] and "'a testament to'" in retries[0]

    @pytest.mark.anyio
    async def test_edits_that_add_nothing_flagged_go_through(self) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            edit = {"find": "He didn't stand.", "replace": "He stayed sitting.", "reason": "R."}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"edits": [edit]})])

        check = DeslopCheck(PLAIN, ("claude", "claude"))
        result = await deslop_editor_agent.run("Edit it.", model=FunctionModel(respond), deps=check)
        assert len(result.output.edits) == 1 and not check.rechecked


def test_a_chapters_author_is_the_model_that_wrote_its_text(workspace: Workspace) -> None:
    record = records(workspace)[2]
    assert record.text_model == record.step.model_id  # no versions: the step's
    versions = [
        StepVersion(1, "writer", "a/writer", "Draft.", NOW),
        StepVersion(2, "editor", "ed/model", "Edited.", NOW),
    ]
    # Step settings switched the step's model since: the text is still a/writer's
    moved = replace(record, step=replace(record.step, model_id="b/other"), versions=versions)
    assert moved.text_model == "a/writer"


def test_a_cancelled_drafts_model_isnt_the_authors(workspace: Workspace) -> None:
    # Cancel review saves the text from before review again, as a restore with no origin
    versions = [
        StepVersion(1, "writer", "a/writer", "Draft.", NOW),
        StepVersion(2, "feedback", "c/rewriter", "Rewritten.", NOW, feedback="Darker."),
        StepVersion(3, "restore", "a/writer", "Draft.", NOW),
    ]
    record = replace(records(workspace)[2], versions=versions)
    assert record.text_model == "a/writer"


def test_editor_message_names_titled_chapters_by_their_display_labels(
    workspace: Workspace,
) -> None:
    steps = records(workspace)
    chapters = [replace(r, chapter_title=f"Title {r.step.index}") for r in steps[2:]]
    steps = [*steps[:2], *chapters]
    message = editor_message(steps, steps[-1], "Draft.", make_editor(workspace))
    assert "## Chapter Two - Title 4 (already edited, for context)" in message
    assert message.endswith("# Chapter Three - Title 5: edit this chapter\n\nDraft.")
