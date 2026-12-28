"""Tests for revising stories: the Revise chat, editor passes and applying edits."""

import asyncio
import sqlite3
from typing import TYPE_CHECKING, cast

import pytest
from pydantic_ai import ModelMessage, ModelRequest, ModelResponse, TextPart, ThinkingPart
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.domain import RevisionEdit, StepEdit
from longform_writer.editor import REDO_ONLY, SCAN_HEADING
from longform_writer.export import edits_markdown, story_title
from longform_writer.llm import LoggedModel
from longform_writer.pipeline import (
    changed_since_draft,
    generate_run,
    plan_completion,
    promote,
)
from longform_writer.revise import (
    REVISE_MAX_TOKENS,
    PartEdit,
    TitleEdit,
    accept_if_decided,
    apply_decisions,
    apply_to_copy,
    chat_history,
    default_targets,
    edit_fit,
    editor_pass,
    finalise_is_stale,
    parts_label,
    redo_request,
    reopen_round,
    reply_problems,
    resolve_part,
    restore_before_round,
    retry_round,
    revise_story,
    start_redo,
    story_context,
    target_choices,
    text_as_of,
    title_problems,
)

from .conftest import (
    MINIMAL_CONFIG,
    TITLE_REPLY,
    Edits,
    FakeLLM,
    Reply,
    create_run,
    finish_run,
    last_prompt,
    make_steps,
    title_llm,
    user_prompts,
    write_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from longform_writer.config import ReasoningEffort, Workspace
    from longform_writer.db import Repository

pytestmark = pytest.mark.anyio

CHAPTER_1 = "[run/model] Write chapter 1."
CHAPTER_2 = "[run/model] Write chapter 2."


async def finished(repo: Repository, workspace: Workspace, llm: FakeLLM | None = None) -> str:
    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, llm or FakeLLM())
    run = repo.get_run(run_id)
    assert run is not None and run.status == "completed"
    return run_id


def part_edit(part: str, find: str, replace: str = "X") -> PartEdit:
    return PartEdit(part=part, find=find, replace=replace, reason="R.")


def test_reply_problems_are_numbered_by_place_in_the_reply() -> None:
    parts = {"Chapter 1": "Rain fell. She waited.", "Chapter 2": "Rain fell."}
    edits = [
        part_edit("Chapter 3", "Rain"),
        part_edit("Chapter 2", "Rain fell."),
        part_edit("Chapter 1", "Snow"),
    ]
    assert reply_problems(parts, edits) == [
        "edit 1 changes 'Chapter 3', which you may not edit (you may: Chapter 1, Chapter 2)",
        "edit 3 in Chapter 1 ('Snow'): not found in Chapter 1",
    ]


def test_parts_are_named_loosely() -> None:
    parts = ["Final plan", "Chapter 3"]
    assert resolve_part(parts, "**final  Plan**") == "Final plan"
    assert resolve_part(parts, "## Chapter 3") == "Chapter 3"
    assert resolve_part(parts, "3") == "Chapter 3"
    assert resolve_part(parts, "Characters") is None


def instructions_of(messages: list[ModelMessage]) -> str:
    """The instructions sent with the call, which pydantic-ai puts on the newest request."""
    last = messages[-1]
    assert isinstance(last, ModelRequest) and last.instructions is not None
    return last.instructions


def replies(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, TextPart)
    ]


TWO_EDITS: Reply = {
    "message": "Changed the verbs.",
    "edits": [
        {"part": "Chapter 1", "find": "Write", "replace": "Wrote", "reason": "Past tense."},
        {"part": "Chapter 2", "find": "Write", "replace": "Penned", "reason": "Livelier."},
    ],
}


class TestChat:
    async def test_reply_proposes_edits_and_applying_some_changes_the_story(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        llm = FakeLLM(revise=lambda _m: TWO_EDITS)
        number = repo.start_round(run_id, "chat", "rev/model", request="Past tense, please.")
        await revise_story(repo, workspace, run_id, number, llm)

        (current,) = repo.get_rounds(run_id)
        assert (current.status, current.reply, current.model_id) == (
            "ready",
            "Changed the verbs.",
            "rev/model",
        )
        assert [(e.number, e.step_index, e.status) for e in current.edits] == [
            (1, 3, "proposed"),
            (2, 4, "proposed"),
        ]
        # the model saw its instructions, then the whole story, then the request
        model_id, messages = llm.revise_calls[0]
        instructions = instructions_of(messages)
        assert model_id == "rev/model"
        assert instructions.startswith("Revise this Noir story.\n\n# The story\n\n## Chapter 1")
        assert f"## Chapter 2\n\n{CHAPTER_2}" in instructions
        assert user_prompts(messages) == ["Past tense, please."]
        assert [r.output for r in repo.get_steps(run_id)][2:4] == [CHAPTER_1, CHAPTER_2]

        assert apply_decisions(repo, run_id, number, {1}) == {1: "applied", 2: "rejected"}
        steps = repo.get_steps(run_id)
        chapter1, chapter2 = steps[2], steps[3]
        assert chapter1.output == "[run/model] Wrote chapter 1."
        assert [(v.source, v.model_id) for v in chapter1.versions] == [
            ("writer", "run/model"),
            ("revision", "rev/model"),
        ]
        assert chapter1.versions[-1].edits == [StepEdit("Write", "Wrote", "Past tense.")]
        assert (chapter2.output, len(chapter2.versions)) == (CHAPTER_2, 1)
        assert repo.get_rounds(run_id)[0].status == "done"

    async def test_next_reply_sees_the_conversation_and_what_was_applied(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        no_edits: Reply = {"message": "Chapter 3 is fine.", "edits": []}
        answers = iter([TWO_EDITS, no_edits])
        llm = FakeLLM(revise=lambda _m: next(answers))
        first = repo.start_round(run_id, "chat", "rev/model", request="Past tense, please.")
        await revise_story(repo, workspace, run_id, first, llm)
        apply_decisions(repo, run_id, first, {1})
        second = repo.start_round(run_id, "chat", "rev/model", request="And chapter 3?")
        await revise_story(repo, workspace, run_id, second, llm)

        _, messages = llm.revise_calls[-1]
        assert user_prompts(messages) == [
            "Past tense, please.",
            "(Of your last edits: applied 1; rejected 2.)\n\nAnd chapter 3?",
        ]
        assert replies(messages) == [
            "Changed the verbs.\n\nProposed edits:\n1. Chapter 1: Past tense.\n"
            "2. Chapter 2: Livelier."
        ]
        assert "[run/model] Wrote chapter 1." in instructions_of(messages)
        # no edits: nothing to decide
        assert repo.get_rounds(run_id)[-1].status == "done"

    async def test_context_steps_come_before_the_story(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        config = MINIMAL_CONFIG + "editor:\n  context_steps: [plan]\n"
        workspace = load_workspace(write_workspace(tmp_path, config=config))
        run_id = await finished(repo, workspace)
        llm = FakeLLM()
        number = repo.start_round(run_id, "chat", "rev/model", request="Thoughts?")
        await revise_story(repo, workspace, run_id, number, llm)

        _, messages = llm.revise_calls[0]
        assert instructions_of(messages).startswith(
            "Revise this Noir story.\n\n# The plan\n\n## Plan\n\n[test/other] Make the plan."
            "\n\n# The story\n\n## Chapter 1"
        )

    async def test_failed_call_fails_the_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)

        def unauthorised(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            raise ModelHTTPError(401, "rev/model")

        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.")
        await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(unauthorised))
        (current,) = repo.get_rounds(run_id)
        assert current.status == "failed"
        assert current.error is not None and current.error.startswith("ModelHTTPError")
        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"  # the run itself is untouched

    async def test_reply_gets_a_larger_token_budget_and_says_when_reasoning_used_it(
        self, repo: Repository, capped_workspace: Workspace
    ) -> None:
        workspace = capped_workspace
        run_id = await finished(repo, workspace)
        budgets: list[int | None] = []

        def all_reasoning(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            budgets.append((info.model_settings or {}).get("max_tokens"))
            return ModelResponse(parts=[ThinkingPart("Hmm...")], finish_reason="length")

        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.")
        await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(all_reasoning))
        assert budgets == [REVISE_MAX_TOKENS]  # not the run's 8000
        (current,) = repo.get_rounds(run_id)
        assert current.status == "failed"
        assert current.error == (
            f"no text: max_tokens ({REVISE_MAX_TOKENS}) used up before any text was written "
            "(likely all reasoning). Reasoning tokens count towards max_tokens: lower the "
            "reasoning effort for rev/model, or raise max tokens"
        )

    async def test_reply_has_no_token_limit_when_the_run_has_none(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        settings: list[dict[str, object]] = []

        def all_reasoning(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            settings.append(dict(info.model_settings or {}))
            return ModelResponse(parts=[ThinkingPart("Hmm...")], finish_reason="length")

        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.")
        await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(all_reasoning))
        assert ["max_tokens" in s for s in settings] == [False]  # none sent
        (current,) = repo.get_rounds(run_id)
        assert current.error == (
            "no text: the model's output limit used up before any text was written "
            "(likely all reasoning). Reasoning tokens count towards the model's output limit: "
            "lower the reasoning effort for rev/model, or raise max tokens"
        )

    async def test_a_rounds_own_reasoning_and_max_tokens_are_sent(
        self, repo: Repository, capped_workspace: Workspace
    ) -> None:
        workspace = capped_workspace
        run_id = await finished(repo, workspace)
        settings: list[dict[str, object]] = []

        def all_reasoning(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            settings.append(dict(info.model_settings or {}))
            return ModelResponse(parts=[ThinkingPart("Hmm...")], finish_reason="length")

        rounds: list[tuple[ReasoningEffort | None, int]] = [("high", 12_000), (None, 0)]
        for reasoning, max_tokens in rounds:
            number = repo.start_round(
                run_id,
                "chat",
                "rev/model",
                request="Hi.",
                reasoning=reasoning,
                max_tokens=max_tokens,
            )
            await revise_story(
                repo, workspace, run_id, number, lambda _: FunctionModel(all_reasoning)
            )
        high, unlimited = settings
        assert (high["max_tokens"], high["openrouter_reasoning"]) == (12_000, {"effort": "high"})
        # 0: no limit, not the default REVISE_MAX_TOKENS; and the model's own reasoning
        assert "max_tokens" not in unlimited and "openrouter_reasoning" not in unlimited

    async def test_a_round_names_its_session_and_keeps_its_provider(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        sessions: list[object] = []

        def all_reasoning(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            extra_body = cast("dict[str, object]", (info.model_settings or {}).get("extra_body"))
            sessions.append(extra_body["session_id"])
            return ModelResponse(
                parts=[ThinkingPart("Hmm...")],
                finish_reason="length",
                provider_details={"downstream_provider": "Moonshot AI"},
            )

        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.")
        await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(all_reasoning))
        assert sessions == [f"{run_id}:revise:rev/model"]
        (current,) = repo.get_rounds(run_id)
        assert (current.status, current.provider) == ("failed", "Moonshot AI")  # failed too

    async def test_cancelling_fails_the_round(self, repo: Repository, workspace: Workspace) -> None:
        run_id = await finished(repo, workspace)
        started = asyncio.Event()

        async def hang(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.")
        task = asyncio.create_task(
            revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(hang))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        (current,) = repo.get_rounds(run_id)
        assert (current.status, current.error) == ("failed", "cancelled")


REDONE: Reply = {
    "message": "Scrawled it instead.",
    "edits": [{"part": "Chapter 2", "find": "Write", "replace": "Scrawled", "reason": "Rougher."}],
}


class TestRedo:
    async def test_an_edit_sent_back_is_asked_for_again_with_its_comment(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        answers = iter([TWO_EDITS, REDONE])
        llm = FakeLLM(revise=lambda _m: next(answers))
        first = repo.start_round(
            run_id,
            "chat",
            "rev/model",
            request="Past tense, please.",
            reasoning="high",
            max_tokens=0,
        )
        await revise_story(repo, workspace, run_id, first, llm)

        outcome = apply_decisions(repo, run_id, first, {1}, {2: " Rougher. "})
        assert outcome == {1: "applied", 2: "redo"}
        assert [(e.status, e.comment) for e in repo.get_rounds(run_id)[0].edits] == [
            ("applied", None),
            ("redo", "Rougher."),
        ]
        again = start_redo(repo, run_id, first)
        assert again == 2
        await revise_story(repo, workspace, run_id, again, llm)

        redo = repo.get_rounds(run_id)[1]
        assert (redo.kind, redo.model_id, redo.targets, redo.status) == (
            "chat",
            "rev/model",
            [3, 4, 5],  # every chapter, as the round asked with no targets could
            "ready",
        )
        assert (redo.reasoning, redo.max_tokens) == ("high", 0)  # asked as the round was
        assert redo.request == (
            "Please redo these proposed edits. Each quotes the passage it changed and the "
            "replacement proposed, with my comment where I have one; where I don't, try "
            "another way. Propose a new edit in place of each, against the text as it is now."
            "\n\n### 1. Chapter 2: Livelier.\n\nMy comment: Rougher."
            "\n\nPassage:\n> Write\n\nProposed:\n> Penned"
        )
        _, messages = llm.revise_calls[-1]
        assert user_prompts(messages)[-1] == (
            "(Of your last edits: applied 1; sent back to redo 2.)\n\n"
            "(You may edit: Chapters 1–3.)\n\n" + redo.request
        )
        assert [(e.step_index, e.edit.replace) for e in redo.edits] == [(4, "Scrawled")]

    async def test_an_editor_pass_edit_is_redone_by_its_editor(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(
            run_id, "editor", "ed/model", reasoning="low", max_tokens=5000, temperature=0.4
        )
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=shout))

        apply_decisions(repo, run_id, number, {1}, {3: ""})  # no comment
        again = start_redo(repo, run_id, number)
        assert again is not None
        redo = repo.get_rounds(run_id)[-1]
        assert (redo.kind, redo.model_id, redo.targets, redo.redo_of) == (
            "editor",
            "ed/model",
            [5],
            number,
        )
        # asked as the round was
        assert (redo.reasoning, redo.max_tokens, redo.temperature) == ("low", 5000, 0.4)
        # no comment: nothing put in the author's words, the intro covers it
        assert redo.request is not None and "My comment" not in redo.request

        llm = FakeLLM(edits=lambda _m: [{"find": "chapter", "replace": "Chapter", "reason": "R."}])
        await editor_pass(repo, workspace, run_id, again, llm)
        ((model_id, messages),) = llm.editor_calls  # only the chapter with an edit to redo
        assert model_id == "ed/model"
        assert user_prompts(messages)[-1].endswith(
            "### 1. Chapter 3: Emphasis.\n\nPassage:\n> chapter\n\nProposed:\n> CHAPTER"
            f"\n\n{REDO_ONLY}"
        )
        assert [(e.step_index, e.edit.replace) for e in repo.get_rounds(run_id)[-1].edits] == [
            (5, "Chapter")
        ]

    def test_redo_request_quotes_passages_as_blocks_and_marks_cuts(self) -> None:
        edit = RevisionEdit(
            1, 3, StepEdit("One.\n\nTwo.", "", "Cut it."), status="redo", comment="Keep Two."
        )
        assert redo_request([edit], {3: "Chapter 1"}).endswith(
            "### 1. Chapter 1: Cut it.\n\nMy comment: Keep Two.\n\n"
            "Passage:\n> One.\n>\n> Two.\n\nProposed:\n(cut)"
        )

    async def test_nothing_to_redo_starts_no_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=shout))
        with pytest.raises(ValueError, match="both applied and redone: 2"):
            apply_decisions(repo, run_id, number, {1, 2}, {2: ""})

        apply_decisions(repo, run_id, number, {1})
        assert start_redo(repo, run_id, number) is None
        assert len(repo.get_rounds(run_id)) == 1

    async def test_a_reopened_chat_round_redoes_with_its_rounds_steps_editable(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        first = repo.start_round(run_id, "chat", "rev/model", request="Past tense.", targets=[3, 4])
        await revise_story(repo, workspace, run_id, first, FakeLLM(revise=lambda _m: TWO_EDITS))
        apply_decisions(repo, run_id, first, set())
        reopened = reopen_round(repo, run_id, first)  # with the round's targets
        apply_decisions(repo, run_id, reopened, set(), {2: ""})

        start_redo(repo, run_id, reopened)
        assert repo.get_rounds(run_id)[-1].targets == [3, 4]

    async def test_a_copy_isnt_made_when_an_edit_is_both_applied_and_redone(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=shout))
        with pytest.raises(ValueError, match="both applied and redone: 2"):
            apply_to_copy(repo, run_id, number, {2}, "copy", {2: ""})
        assert [r.id for r in repo.list_runs()] == [run_id]

    async def test_a_copy_can_take_only_edits_to_redo(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=shout))

        outcome = apply_to_copy(repo, run_id, number, set(), "copy", {2: "Softer."})
        assert outcome == {1: "rejected", 2: "redo", 3: "rejected"}
        assert repo.get_rounds(run_id)[0].status == "ready"  # the original still waits
        assert start_redo(repo, "copy", number) is not None


def shout(_message: str) -> Edits:
    return [{"find": "chapter", "replace": "CHAPTER", "reason": "Emphasis."}]


class TestEditorPass:
    async def test_uses_its_rounds_reasoning_and_max_tokens(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        settings: list[dict[str, object]] = []

        def no_edits(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            settings.append(dict(info.model_settings or {}))
            return ModelResponse(parts=[ThinkingPart("Hmm...")], finish_reason="length")

        number = repo.start_round(run_id, "editor", "ed/model", reasoning="low", max_tokens=5000)
        await editor_pass(repo, workspace, run_id, number, lambda _: FunctionModel(no_edits))
        assert [(s["max_tokens"], s["openrouter_reasoning"]) for s in settings] == [
            (5000, {"effort": "low"})
        ] * 3  # each chapter

    async def test_a_deslop_pass_on_a_story_with_the_standard_editor(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(run_id, "editor", "ed/model", editor_style="deslop")
        assert repo.get_rounds(run_id)[0].editor_style == "deslop"
        llm = FakeLLM(edits=shout)
        await editor_pass(repo, workspace, run_id, number, llm)

        for _model_id, messages in llm.editor_calls:  # each chapter's
            first = messages[0]
            assert isinstance(first, ModelRequest)
            assert first.instructions == "De-slop this Noir chapter."
            assert f"# {SCAN_HEADING}\n\n```text\n" in user_prompts(messages)[-1]
        # sent back, or offered again, it's asked of the same style
        apply_decisions(repo, run_id, number, {1}, {3: "Again."})
        again = start_redo(repo, run_id, number)
        reopened = reopen_round(repo, run_id, number)
        assert [r.editor_style for r in repo.get_rounds(run_id)[1:]] == ["deslop", "deslop"]
        assert again is not None and reopened is not None
        # the story's own editor is left as it was
        run = repo.get_run(run_id)
        assert run is not None and run.editor is None

    async def test_proposes_per_chapter_and_changes_nothing_until_applied(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        llm = FakeLLM(edits=shout)
        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, llm)

        (current,) = repo.get_rounds(run_id)
        assert current.status == "ready"
        assert [e.step_index for e in current.edits] == [3, 4, 5]
        assert [model for model, _ in llm.editor_calls] == ["ed/model"] * 3
        assert repo.get_steps(run_id)[2].output == CHAPTER_1

        apply_decisions(repo, run_id, number, {1, 2, 3})
        steps = repo.get_steps(run_id)
        assert [r.output for r in steps][2:4] == [
            "[run/model] Write CHAPTER 1.",
            "[run/model] Write CHAPTER 2.",
        ]
        assert steps[2].versions[-1].source == "editor"

    async def test_a_failing_chapter_keeps_the_others_edits(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)

        def edits(message: str) -> Edits:
            if "# Chapter 2: edit this" in message:
                return [{"find": "nowhere", "replace": "x", "reason": "r"}]
            return shout(message)

        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=edits))
        (current,) = repo.get_rounds(run_id)
        assert current.status == "ready"
        assert [e.step_index for e in current.edits] == [3, 5]
        assert current.error is not None and current.error.startswith("Chapter 2: ")

    async def test_a_refused_chapter_keeps_the_others_edits(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)

        def edits(message: str) -> Edits:
            if "# Chapter 2: edit this" in message:
                raise ModelHTTPError(400, "ed/model", body="Request flagged by moderation")
            return shout(message)

        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=edits))
        (current,) = repo.get_rounds(run_id)
        assert current.status == "ready"
        assert [e.step_index for e in current.edits] == [3, 5]
        assert current.error == (
            "Chapter 2: refused by ed/model's safety filter "
            "(finish reason: HTTP 400: Request flagged by moderation)"
        )


async def test_edits_that_no_longer_match_are_stale(repo: Repository, workspace: Workspace) -> None:
    run_id = await finished(repo, workspace)
    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(
        run_id,
        number,
        [
            (3, StepEdit("Write chapter", "Wrote chapter", "Tense.")),
            (3, StepEdit("chapter 1", "chapter one", "Words.")),  # overlaps the first
            (4, StepEdit("Gone", "Here", "Not there.")),
            (4, StepEdit("Write", "Wrote", "Tense.")),
        ],
    )
    repo.finish_round(run_id, number, status="ready", reply="Done.")

    outcome = apply_decisions(repo, run_id, number, {1, 2, 3, 4})
    assert outcome == {1: "applied", 2: "stale", 3: "stale", 4: "applied"}
    assert [r.output for r in repo.get_steps(run_id)][2:4] == [
        "[run/model] Wrote chapter 1.",
        "[run/model] Wrote chapter 2.",
    ]
    with pytest.raises(ValueError, match="no edits waiting"):
        apply_decisions(repo, run_id, number, set())


async def test_finalise_goes_stale_when_a_chapter_changes(
    repo: Repository, title_workspace: Workspace
) -> None:
    run_id = await finished(repo, title_workspace, title_llm())
    assert not finalise_is_stale(repo.get_steps(run_id))
    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(run_id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run_id, number, status="ready")
    apply_decisions(repo, run_id, number, {1})
    assert finalise_is_stale(repo.get_steps(run_id))


async def test_a_copy_is_titled_as_one(repo: Repository, title_workspace: Workspace) -> None:
    run_id = await finished(repo, title_workspace, title_llm())
    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(run_id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run_id, number, status="ready")
    apply_to_copy(repo, run_id, number, {1}, "copy1")

    copy, original = repo.get_run("copy1"), repo.get_run(run_id)
    assert copy is not None and original is not None
    # as the user's own title, so renaming it drops the mark; Finalise's is left as it was
    assert (copy.custom_title, original.custom_title) == ("The Last Witness (copy)", None)
    assert story_title(copy) == "The Last Witness (copy)"
    assert (copy.title, copy.teaser) == (original.title, original.teaser)
    assert repo.get_steps("copy1")[-1].output == TITLE_REPLY
    assert finalise_is_stale(repo.get_steps("copy1"))  # its chapters changed since

    # a copy of the copy goes by the copy's own title
    number = repo.start_round("copy1", "chat", "rev/model", request="Fix it.")
    repo.add_round_edits("copy1", number, [(3, StepEdit("Wrote", "Penned", "Style."))])
    repo.finish_round("copy1", number, status="ready")
    apply_to_copy(repo, "copy1", number, {1}, "copy2")
    copy2 = repo.get_run("copy2")
    assert copy2 is not None and copy2.custom_title == "The Last Witness (copy) (copy)"


async def test_a_copy_of_an_old_format_finalise_is_titled_as_one(
    repo: Repository, title_workspace: Workspace
) -> None:
    create_run(repo, title_workspace)
    finish_run(repo)  # its Finalise as "Title: Old\nTeaser: Old."
    with sqlite3.connect(repo.path) as conn:  # stored on the run as it was then
        conn.execute("UPDATE runs SET title = 'Old', teaser = 'Old.' WHERE id = 'run1'")
    number = repo.start_round("run1", "chat", "rev/model", request="Fix it.")
    repo.add_round_edits("run1", number, [(3, StepEdit("Done", "Finished", "Tone."))])
    repo.finish_round("run1", number, status="ready")
    apply_to_copy(repo, "run1", number, {1}, "copy1")

    copy = repo.get_run("copy1")
    assert copy is not None
    assert (copy.custom_title, copy.title, copy.teaser) == ("Old (copy)", "Old", "Old.")
    assert repo.get_steps("copy1")[-1].output == "Title: Old\nTeaser: Old."
    # still an old-format Finalise, for Continue to redo
    _start, added = plan_completion(title_workspace, copy, repo.get_steps("copy1"))
    assert [s.kind for s in added] == ["title"]


async def test_a_copy_without_finalise_keeps_no_title(
    repo: Repository, workspace: Workspace
) -> None:
    run_id = await finished(repo, workspace)
    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(run_id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run_id, number, status="ready")
    apply_to_copy(repo, run_id, number, {1}, "copy1")
    copy = repo.get_run("copy1")
    assert copy is not None and copy.title is None


def proposals(repo: Repository, run_id: str, kind: str, edits: list[tuple[int, StepEdit]]) -> int:
    """A ready round with these edits, as if a model had proposed them."""
    number = repo.start_round(run_id, "chat" if kind == "chat" else "editor", f"{kind}/model")
    repo.add_round_edits(run_id, number, edits)
    repo.finish_round(run_id, number, status="ready", reply="Done." if kind == "chat" else None)
    return number


def chapter_texts(repo: Repository, run_id: str) -> list[str | None]:
    return [r.output for r in repo.get_steps(run_id) if r.step.kind == "chapter"][:2]


class TestComparingAndRestoring:
    async def test_reject_two_passes_then_reopen_the_better_one(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        model_a = proposals(repo, run_id, "a", [(3, StepEdit("Write", "Wrote", "Tense."))])
        apply_decisions(repo, run_id, model_a, set())
        model_b = proposals(repo, run_id, "b", [(3, StepEdit("chapter", "part", "Word."))])
        apply_decisions(repo, run_id, model_b, set())
        assert chapter_texts(repo, run_id) == [CHAPTER_1, CHAPTER_2]

        again = reopen_round(repo, run_id, model_a)
        current = repo.get_rounds(run_id)[-1]
        assert (current.round, current.status, current.reopened_from) == (again, "ready", 1)
        assert (current.kind, current.model_id) == ("editor", "a/model")
        assert [e.edit for e in current.edits] == [StepEdit("Write", "Wrote", "Tense.")]
        apply_decisions(repo, run_id, again, {1})
        assert chapter_texts(repo, run_id) == ["[run/model] Wrote chapter 1.", CHAPTER_2]
        assert repo.get_steps(run_id)[2].versions[-1].source == "editor"

        with pytest.raises(ValueError, match="no unapplied edits"):
            reopen_round(repo, run_id, again)

    async def test_reopened_edits_that_no_longer_fit_are_flagged(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        first = proposals(
            repo,
            run_id,
            "a",
            [(3, StepEdit("Write", "Wrote", "Tense.")), (3, StepEdit("chapter", "part", "Word."))],
        )
        apply_decisions(repo, run_id, first, {1})
        changed = proposals(repo, run_id, "b", [(3, StepEdit("chapter 1", "the opening", "R."))])
        apply_decisions(repo, run_id, changed, {1})

        again = reopen_round(repo, run_id, first)
        current = repo.get_rounds(run_id)[-1]
        assert [e.edit.find for e in current.edits] == ["chapter"]  # the unapplied one
        assert edit_fit(current, repo.get_steps(run_id)) == {
            1: "('chapter'): not found in the chapter"
        }
        assert apply_decisions(repo, run_id, again, {1}) == {1: "stale"}

    async def test_restore_puts_the_story_back_as_it_was_before_a_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        first = proposals(repo, run_id, "chat", [(3, StepEdit("Write", "Wrote", "Tense."))])
        apply_decisions(repo, run_id, first, {1})
        second = proposals(
            repo,
            run_id,
            "editor",
            [(3, StepEdit("chapter", "part", "Word.")), (4, StepEdit("Write", "Penned", "V."))],
        )
        apply_decisions(repo, run_id, second, {1, 2})
        assert chapter_texts(repo, run_id) == [
            "[run/model] Wrote part 1.",
            "[run/model] Penned chapter 2.",
        ]

        assert restore_before_round(repo, run_id, second) == 2
        assert chapter_texts(repo, run_id) == ["[run/model] Wrote chapter 1.", CHAPTER_2]
        chapter1 = repo.get_steps(run_id)[2]
        assert [(v.source, v.model_id) for v in chapter1.versions][-1] == (
            "restore",
            "before round 2",
        )
        # restoring further back undoes the later rounds too; nothing is lost
        assert restore_before_round(repo, run_id, first) == 1
        assert chapter_texts(repo, run_id) == [CHAPTER_1, CHAPTER_2]
        assert restore_before_round(repo, run_id, first) == 0
        assert len(repo.get_steps(run_id)[2].versions) == 5
        assert finalise_is_stale(repo.get_steps(run_id)) is False  # no title step here

        with pytest.raises(ValueError, match="wasn't applied"):
            restore_before_round(repo, run_id, 99)

    async def test_text_from_before_versions_is_kept(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        # a story written before versions were recorded: outputs only
        run_id = create_run(repo, workspace)
        for record in repo.get_steps(run_id):
            repo.promote_step(run_id, record.step.index, output=f"Old {record.step.label}.")
        repo.set_status(run_id, "completed")
        number = proposals(repo, run_id, "chat", [(3, StepEdit("Old", "New", "Fresher."))])
        apply_decisions(repo, run_id, number, {1})

        chapter1 = repo.get_steps(run_id)[2]
        assert [(v.source, v.output) for v in chapter1.versions] == [
            ("writer", "Old Chapter 1."),
            ("revision", "New Chapter 1."),
        ]
        assert text_as_of(chapter1, chapter1.versions[-1].created_at, before=True) == (
            "Old Chapter 1."
        )
        restore_before_round(repo, run_id, number)
        assert chapter_texts(repo, run_id)[0] == "Old Chapter 1."

    async def test_rejecting_every_edit_leaves_nothing_to_restore(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = proposals(repo, run_id, "chat", [(3, StepEdit("Write", "Wrote", "Tense."))])
        apply_decisions(repo, run_id, number, set())
        assert repo.get_rounds(run_id)[0].applied_at is None
        with pytest.raises(ValueError, match="wasn't applied"):
            restore_before_round(repo, run_id, number)

    async def test_restore_brings_back_a_chapter_cut_to_nothing(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = proposals(repo, run_id, "editor", [(3, StepEdit(CHAPTER_1, "", "Cut it."))])
        apply_decisions(repo, run_id, number, {1})
        assert chapter_texts(repo, run_id) == ["", CHAPTER_2]

        assert restore_before_round(repo, run_id, number) == 1
        assert chapter_texts(repo, run_id) == [CHAPTER_1, CHAPTER_2]

    async def test_restore_refuses_when_earlier_text_was_not_kept(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        # a story written before versions were recorded
        run_id = create_run(repo, workspace)
        for record in repo.get_steps(run_id):
            repo.promote_step(run_id, record.step.index, output=f"Old {record.step.label}.")
        repo.set_status(run_id, "completed")
        number = proposals(repo, run_id, "chat", [(4, StepEdit("Old", "New", "Fresher."))])
        apply_decisions(repo, run_id, number, {1})
        # then chapter 1 was revised under schema 6, which didn't keep the text it replaced
        repo.add_version(run_id, 3, source="editor", model_id="ed/model", output="Edited.")
        with sqlite3.connect(repo.path) as conn:  # as applying a round does: still finished then
            conn.execute(
                "UPDATE steps SET output = ? WHERE run_id = ? AND step_index = 3",
                ("Edited.", run_id),
            )

        chapter1 = repo.get_steps(run_id)[2]
        assert text_as_of(chapter1, repo.get_rounds(run_id)[0].created_at) is None
        with pytest.raises(ValueError, match="text of Chapter 1 from before round 1 wasn't kept"):
            restore_before_round(repo, run_id, number)
        assert chapter_texts(repo, run_id) == ["Edited.", "New Chapter 2."]  # nothing changed


class TestChatHistoryAfterReopening:
    async def test_reopened_edits_update_the_last_reply_note(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        first = proposals(
            repo,
            run_id,
            "chat",
            [(3, StepEdit("Write", "Wrote", "Tense.")), (4, StepEdit("Write", "Penned", "V."))],
        )
        apply_decisions(repo, run_id, first, {1})
        again = reopen_round(repo, run_id, first)
        apply_decisions(repo, run_id, again, {1})

        history, note = chat_history(repo.get_rounds(run_id), repo.get_steps(run_id))
        assert len(history) == 2  # the reopened round isn't a turn of its own
        assert note == "(Of your last edits: applied 1, 2.)\n\n"

    async def test_reopened_edits_from_an_earlier_reply_are_named(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        first = proposals(repo, run_id, "chat", [(3, StepEdit("Write", "Wrote", "Tense."))])
        apply_decisions(repo, run_id, first, set())
        second = repo.start_round(run_id, "chat", "chat/model", request="Anything else?")
        repo.finish_round(run_id, second, status="done", reply="No.")
        again = reopen_round(repo, run_id, first)
        apply_decisions(repo, run_id, again, {1})

        _, note = chat_history(repo.get_rounds(run_id), repo.get_steps(run_id))
        assert note == "(Earlier edits, reconsidered: Chapter 1: Tense. (applied).)\n\n"


PLAN = "[test/other] Make the plan."
PLAN_EDIT: Reply = {
    "message": "Changed course.",
    "edits": [{"part": "Plan", "find": "Make the plan.", "replace": "New plan.", "reason": "R."}],
}


async def paused_at_chapter_2(repo: Repository, workspace: Workspace, llm: FakeLLM) -> str:
    """An interactive run with its plan and chapter 1 accepted, chapter 2 in review."""
    run_id = create_run(repo, workspace, mode="interactive")
    while True:
        await generate_run(run_id, repo, llm)
        review = next(r for r in repo.get_steps(run_id) if r.status == "review")
        if review.step.index == 4:
            return run_id
        promote(repo, run_id, review)


class TestRevisingAStoryPausedForReview:
    async def test_revising_the_plan_shapes_the_chapters_to_come(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        llm = FakeLLM(revise=lambda _m: PLAN_EDIT)
        run_id = await paused_at_chapter_2(repo, workspace, llm)
        number = repo.start_round(
            run_id, "chat", "rev/model", request="Change course.", targets=[2]
        )
        await revise_story(repo, workspace, run_id, number, llm)

        # it sees the plan it may edit, the chapters written, and not the draft in review
        _, messages = llm.revise_calls[0]
        assert instructions_of(messages) == (
            f"Revise this Noir story.\n\n# The plan\n\n## Plan\n\n{PLAN}\n\n# The story\n\n"
            "(Not written yet: Chapters 2–3. They'll be written from the plan.)\n\n"
            f"## Chapter 1\n\n{CHAPTER_1}"
        )
        assert user_prompts(messages) == ["(You may edit: Plan.)\n\nChange course."]
        (current,) = repo.get_rounds(run_id)
        assert [(e.step_index, e.status) for e in current.edits] == [(2, "proposed")]

        apply_decisions(repo, run_id, number, {1})
        steps = repo.get_steps(run_id)
        assert steps[1].output == "[test/other] New plan."
        assert [v.source for v in steps[1].versions][-1] == "revision"
        run = repo.get_run(run_id)
        assert run is not None and run.status == "awaiting_review"  # still paused
        assert changed_since_draft(steps, steps[3]) == ["Plan"]

        # written again, chapter 2 replays the revised plan
        chapter2 = steps[3].step
        repo.regenerate_step(
            run_id, chapter2.index, model_id=chapter2.model_id, settings=chapter2.settings
        )
        await generate_run(run_id, repo, llm)
        _, history = llm.calls[-1]
        assert last_prompt(history) == "Write chapter 2."
        assert "[test/other] New plan." in replies(history)
        assert PLAN not in replies(history)
        steps = repo.get_steps(run_id)
        assert changed_since_draft(steps, steps[3]) == []

    async def test_edits_to_parts_it_may_not_edit_are_sent_back(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        chapter_edit: Reply = {
            "message": "Fixed chapter 1 too.",
            "edits": [{"part": "Chapter 1", "find": "Write", "replace": "W", "reason": "R."}],
        }
        answers = iter([chapter_edit, PLAN_EDIT])
        llm = FakeLLM(revise=lambda _m: next(answers))
        run_id = await paused_at_chapter_2(repo, workspace, llm)
        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.", targets=[2])
        await revise_story(repo, workspace, run_id, number, llm)

        _, messages = llm.revise_calls[-1]
        assert "edit 1 changes 'Chapter 1', which you may not edit (you may: Plan)" in str(messages)
        (current,) = repo.get_rounds(run_id)
        assert [e.step_index for e in current.edits] == [2]

    async def test_each_replayed_turn_says_what_it_could_edit(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        llm = FakeLLM()  # no edits
        run_id = await paused_at_chapter_2(repo, workspace, llm)
        first = repo.start_round(run_id, "chat", "rev/model", request="Plan?", targets=[2])
        await revise_story(repo, workspace, run_id, first, llm)
        second = repo.start_round(
            run_id, "chat", "rev/model", request="And now?", targets=[1, 2, 3]
        )
        await revise_story(repo, workspace, run_id, second, llm)

        _, messages = llm.revise_calls[-1]
        assert user_prompts(messages) == [
            "(You may edit: Plan.)\n\nPlan?",
            "(You may edit: Brainstorm, Plan, Chapter 1.)\n\nAnd now?",
        ]

    async def test_restoring_puts_the_plan_back_and_keeps_chapters_accepted_since(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        llm = FakeLLM(revise=lambda _m: PLAN_EDIT)
        run_id = await paused_at_chapter_2(repo, workspace, llm)
        number = repo.start_round(run_id, "chat", "rev/model", request="Hi.", targets=[2])
        await revise_story(repo, workspace, run_id, number, llm)
        apply_decisions(repo, run_id, number, {1})
        review = repo.get_steps(run_id)[3]
        repo.regenerate_step(run_id, 4, model_id="new/model", settings=review.step.settings)
        await generate_run(run_id, repo, llm)
        promote(repo, run_id, repo.get_steps(run_id)[3])

        assert restore_before_round(repo, run_id, number) == 1
        steps = repo.get_steps(run_id)
        assert steps[1].output == PLAN
        assert steps[1].versions[-1].source == "restore"
        # accepted after the round, so not put back to its draft from before it
        assert steps[3].output == "[new/model] Write chapter 2."


async def test_default_targets_are_the_step_in_review_the_chapters_or_the_plan(
    repo: Repository, tmp_path: Path
) -> None:
    config = MINIMAL_CONFIG + "editor:\n  context_steps: [plan]\n"
    workspace = load_workspace(write_workspace(tmp_path, config=config))
    run_id = await paused_at_chapter_2(repo, workspace, FakeLLM())
    run = repo.get_run(run_id)
    assert run is not None
    steps = repo.get_steps(run_id)
    # written steps, and chapter 2 in review
    assert target_choices(steps) == [
        ("Brainstorm", 1),
        ("Plan", 2),
        ("Chapter 1", 3),
        ("Chapter 2", 4),
    ]
    assert default_targets(run, steps, ["plan"]) == [4]

    # stopped, with nothing in review: the plan
    repo.cancel_review(run_id, 4)
    run = repo.get_run(run_id)
    assert run is not None
    steps = repo.get_steps(run_id)
    assert target_choices(steps)[-1] == ("Chapter 1", 3)
    assert default_targets(run, steps, ["plan"]) == [2]

    finished_id = create_run(repo, workspace, "run2")
    await generate_run(finished_id, repo, FakeLLM())
    finished_run = repo.get_run(finished_id)
    assert finished_run is not None
    assert default_targets(finished_run, repo.get_steps(finished_id), ["plan"]) == [3, 4, 5]


async def test_finalise_in_review_is_the_default_though_edits_cant_edit_it(
    repo: Repository, title_workspace: Workspace
) -> None:
    run_id = await finished(repo, title_workspace, title_llm())
    repo.review_step(run_id, 6)
    run = repo.get_run(run_id)
    assert run is not None
    steps = repo.get_steps(run_id)
    assert default_targets(run, steps, []) == [6]  # to rewrite or regenerate
    assert 6 not in [index for _, index in target_choices(steps)]


def test_parts_label_lists_chapters_by_runs(workspace: Workspace) -> None:
    steps = make_steps(workspace, n_chapters=3)
    assert parts_label([steps[i] for i in (1, 2, 3, 4)]) == "Plan, Chapters 1–3"
    assert parts_label([steps[i] for i in (2, 4)]) == "Chapters 1, 3"
    assert parts_label([steps[2]]) == "Chapter 1"


class TestRoundsOnTheStepInReview:
    async def test_a_chat_round_edits_its_latest_version_for_accept(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        reply: Reply = {
            "message": "Tightened it.",
            "edits": [{"part": "Chapter 2", "find": "Write", "replace": "Wrote", "reason": "R."}],
        }
        llm = FakeLLM(revise=lambda _m: reply)
        run_id = await paused_at_chapter_2(repo, workspace, llm)
        number = repo.start_round(
            run_id,
            "chat",
            "rev/model",
            request="Past tense.",
            targets=[4],
            temperature=0.2,
            min_p=0.3,
        )
        await revise_story(repo, workspace, run_id, number, llm)

        # it sees the draft, said to be one, as it may edit it
        _, messages = llm.revise_calls[0]
        assert instructions_of(messages).endswith(
            "# The story\n\n(Not written yet: Chapter 3. They'll be written from the plan.)\n\n"
            "(Chapter 2: a draft the author is reviewing, not accepted yet.)\n\n"
            f"## Chapter 1\n\n{CHAPTER_1}\n\n## Chapter 2\n\n{CHAPTER_2}"
        )
        assert apply_decisions(repo, run_id, number, {1}) == {1: "applied"}
        chapter2 = repo.get_steps(run_id)[3]
        assert (chapter2.status, chapter2.output) == ("review", None)  # Accept promotes it
        assert chapter2.versions[-1].source == "revision"
        assert chapter2.latest_text == "[run/model] Wrote chapter 2."
        run = repo.get_run(run_id)
        assert run is not None and run.status == "awaiting_review"

    async def test_its_temperature_and_min_p_are_sent(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        settings: list[dict[str, object]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            settings.append(dict(info.model_settings or {}))
            return ModelResponse(parts=[ThinkingPart("Hmm...")], finish_reason="length")

        number = repo.start_round(
            run_id, "chat", "rev/model", request="Hi.", temperature=0.2, min_p=0.3
        )
        await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(respond))
        assert settings[0]["temperature"] == 0.2
        assert cast("dict[str, object]", settings[0]["extra_body"])["min_p"] == 0.3

    async def test_accepting_waits_for_the_editors_round_to_be_decided(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await paused_at_chapter_2(repo, workspace, FakeLLM())
        repo.set_accepting(run_id, 4, accepting=True)
        number = repo.start_round(run_id, "editor", "ed/model", targets=[4], keep_accepting=True)
        await editor_pass(repo, workspace, run_id, number, FakeLLM(edits=shout))
        assert not accept_if_decided(repo, run_id)  # its edits wait for a decision

        apply_decisions(repo, run_id, number, set(), {1: "Quieter."})
        again = start_redo(repo, run_id, number)
        assert again is not None
        assert not accept_if_decided(repo, run_id)  # nor while it's asked again
        await editor_pass(repo, workspace, run_id, again, FakeLLM())  # proposes nothing

        assert accept_if_decided(repo, run_id)
        chapter2 = repo.get_steps(run_id)[3]
        assert (chapter2.status, chapter2.output, chapter2.accepting) == (
            "done",
            CHAPTER_2,
            False,
        )
        # each pass over it left an editor version, so Accept wouldn't run it again
        assert [v.source for v in chapter2.versions] == ["writer", "editor", "editor"]

    async def test_a_failed_round_isnt_accepted_on(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await paused_at_chapter_2(repo, workspace, FakeLLM())
        repo.set_accepting(run_id, 4, accepting=True)
        number = repo.start_round(run_id, "editor", "ed/model", targets=[4], keep_accepting=True)
        bad = FakeLLM(edits=lambda _m: [{"find": "nowhere", "replace": "x", "reason": "r"}])
        await editor_pass(repo, workspace, run_id, number, bad)

        assert repo.get_rounds(run_id)[0].status == "failed"
        assert not repo.get_steps(run_id)[3].accepting
        assert not accept_if_decided(repo, run_id)

    async def test_an_editor_pass_goes_over_the_chapters_chosen_with_the_note(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        llm = FakeLLM(edits=shout)
        number = repo.start_round(
            run_id, "editor", "ed/model", request="Watch the dialogue.", targets=[3, 5]
        )
        await editor_pass(repo, workspace, run_id, number, llm)

        assert [e.step_index for e in repo.get_rounds(run_id)[0].edits] == [3, 5]
        _, messages = llm.editor_calls[0]
        assert user_prompts(messages)[-1].endswith(
            f"# Chapter 1: edit this chapter\n\n{CHAPTER_1}\n\n"
            "# The author's note\n\nWatch the dialogue."
        )


async def test_a_round_refused_by_an_error_says_so(repo: Repository, workspace: Workspace) -> None:
    run_id = await finished(repo, workspace)

    def refuse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(403, "rev/model", body="Request flagged by moderation")

    number = repo.start_round(run_id, "chat", "rev/model", request="Darker.")
    await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(refuse))
    (current,) = repo.get_rounds(run_id)
    assert current.error == (
        "refused by rev/model's safety filter (finish reason: HTTP 403: Request flagged by "
        "moderation): ask in other words, or on another model"
    )


async def test_a_refused_round_says_so(repo: Repository, workspace: Workspace) -> None:
    run_id = await finished(repo, workspace)

    def refuse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[], finish_reason="content_filter", provider_details={"finish_reason": "refusal"}
        )

    number = repo.start_round(run_id, "chat", "rev/model", request="Darker.")
    await revise_story(repo, workspace, run_id, number, lambda _: FunctionModel(refuse))
    (current,) = repo.get_rounds(run_id)
    assert (current.status, current.error) == (
        "failed",
        "refused by rev/model's safety filter (finish reason: refusal): ask in other words, "
        "or on another model",
    )


class TestTelemetry:
    """A round's requests are saved in `model_requests`, tagged with the round."""

    async def test_a_chat_rounds_request_is_tagged_with_the_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        llm = FakeLLM(revise=lambda _m: TWO_EDITS)
        number = repo.start_round(run_id, "chat", "rev/model", request="Past tense, please.")
        await revise_story(repo, workspace, run_id, number, logged(llm, repo))

        (row,) = repo.get_requests(run_id)
        assert (row["conversation"], row["round"], row["purpose"], row["step_index"]) == (
            "revise",
            number,
            "revise chat",
            None,
        )
        assert row["model_id"] == "rev/model" and row["status"] == "ok"

    async def test_an_editor_pass_tags_each_chapters_request(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace)
        number = repo.start_round(run_id, "editor", "ed/model")
        await editor_pass(repo, workspace, run_id, number, logged(FakeLLM(edits=shout), repo))

        rows = repo.get_requests(run_id)
        assert sorted((r["step_index"], r["round"], r["conversation"]) for r in rows) == [
            (index, number, "editor") for index in (3, 4, 5)
        ]


def logged(llm: FakeLLM, repo: Repository) -> Callable[[str], LoggedModel]:
    return lambda model_id: LoggedModel(llm(model_id), record=repo.record_request)


def test_titled_chapter_labels_resolve_by_number_and_words() -> None:
    parts = ["Final plan", "Chapter Three - The Rain"]
    assert resolve_part(parts, "Chapter Three - The Rain") == "Chapter Three - The Rain"
    assert resolve_part(parts, "Chapter 3") == "Chapter Three - The Rain"
    assert resolve_part(parts, "3") == "Chapter Three - The Rain"
    assert resolve_part(parts, "Chapter Three") == "Chapter Three - The Rain"


async def test_round_edits_keep_the_chapters_title(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    repo.add_version(
        "run1", 3, source="writer", model_id="run/model", output="One two.", chapter_title="Rain"
    )
    repo.promote_step("run1", 3, output="One two.")
    number = repo.start_round("run1", "chat", "rev/model", request="Fix.", targets=[3])
    repo.add_round_edits("run1", number, [(3, StepEdit("One", "Uno", "Spanish."))])
    repo.finish_round("run1", number, status="ready")
    assert apply_decisions(repo, "run1", number, {1}) == {1: "applied"}
    chapter = repo.get_steps("run1")[2]
    assert (chapter.chapter_title, chapter.output) == ("Rain", "Uno two.")
    assert chapter.versions[-1].source == "revision"
    assert chapter.versions[-1].chapter_title == "Rain"
    # the chat sees the titled heading in the story context it is given
    assert "## Chapter One - Rain" in story_context(repo.get_steps("run1"), [])


def test_retry_round_copies_a_failed_rounds_request_and_settings(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    number = repo.start_round(
        "run1",
        "editor",
        "ed/model",
        request="Tighter.",
        targets=[3],
        reasoning="high",
        max_tokens=1200,
        temperature=0.3,
        min_p=0.2,
        redo_of=4,
        editor_style="deslop",
    )
    repo.finish_round("run1", number, status="failed", error="ModelHTTPError: status_code: 402")
    retried = retry_round(repo, "run1", number)
    original, again = repo.get_rounds("run1")
    assert again.round == retried and again.status == "working"
    assert (
        again.kind,
        again.model_id,
        again.request,
        again.targets,
        again.reasoning,
        again.max_tokens,
        again.temperature,
        again.min_p,
        again.redo_of,
        again.editor_style,
    ) == (
        original.kind,
        original.model_id,
        original.request,
        original.targets,
        original.reasoning,
        original.max_tokens,
        original.temperature,
        original.min_p,
        original.redo_of,
        original.editor_style,
    )
    repo.finish_round("run1", retried, status="done")
    with pytest.raises(ValueError, match="hasn't failed"):
        retry_round(repo, "run1", retried)


class TestChapterTitleEdits:
    @staticmethod
    def titled(repo: Repository, workspace: Workspace, title: str | None = "Rain") -> None:
        """Run1 with chapter 1 (step 3) written as 'One two.', titled `title`."""
        create_run(repo, workspace)
        repo.add_version(
            "run1", 3, source="writer", model_id="run/model", output="One two.", chapter_title=title
        )
        repo.promote_step("run1", 3, output="One two.")

    async def test_the_chat_proposes_a_title_that_applying_sets(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        reply: Reply = {
            "message": "A sharper title.",
            "edits": [
                {"part": "Chapter One - Rain", "find": "One", "replace": "Uno", "reason": "R."}
            ],
            "titles": [{"part": "Chapter 1", "title": "**Storm**", "reason": "Truer."}],
        }
        llm = FakeLLM(revise=lambda _m: reply)
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        await revise_story(repo, workspace, "run1", number, llm)

        current = repo.get_rounds("run1")[-1]
        assert current.status == "ready"
        assert [(e.number, e.step_index, e.edit) for e in current.edits] == [
            (1, 3, StepEdit("One", "Uno", "R.")),
            (2, 3, StepEdit("Rain", "Storm", "Truer.", title=True)),
        ]
        assert edit_fit(current, repo.get_steps("run1")) == {1: None, 2: None}
        assert apply_decisions(repo, "run1", number, {1, 2}) == {1: "applied", 2: "applied"}
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Storm", "Uno two.")
        assert chapter.versions[-1].chapter_title == "Storm"
        assert [e.title for e in chapter.versions[-1].edits] == [False, True]

        # the next turn's history names the title it proposed, under the heading it had then
        history, _note = chat_history(repo.get_rounds("run1"), repo.get_steps("run1"))
        assert "2. Chapter One - Rain: new title “Storm”: Truer." in str(history[-1])
        assert "(You may edit: Chapter One - Rain.)" in str(history[-2])

        # and restoring to before the round puts the old title back
        assert restore_before_round(repo, "run1", number) == 1
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    def test_restoring_a_prose_round_keeps_a_title_set_since(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace, title=None)
        number = repo.start_round("run1", "chat", "rev/model", request="Fix.", targets=[3])
        repo.add_round_edits("run1", number, [(3, StepEdit("One", "Uno", "Spanish."))])
        repo.finish_round("run1", number, status="ready")
        apply_decisions(repo, "run1", number, {1})
        repo.set_chapter_title("run1", 3, "Rain")  # backfilled since, with no version

        assert restore_before_round(repo, "run1", number) == 1
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    def test_restoring_past_a_later_retitle_keeps_a_backfilled_title(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace, title=None)
        first = repo.start_round("run1", "chat", "rev/model", request="Fix.", targets=[3])
        repo.add_round_edits("run1", first, [(3, StepEdit("One", "Uno", "Spanish."))])
        repo.finish_round("run1", first, status="ready")
        apply_decisions(repo, "run1", first, {1})
        repo.set_chapter_title("run1", 3, "Rain")  # backfilled, with no version
        later = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits("run1", later, [(3, StepEdit("Rain", "Storm", "R.", title=True))])
        repo.finish_round("run1", later, status="ready")
        apply_decisions(repo, "run1", later, {1})

        assert restore_before_round(repo, "run1", first) == 1
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    def test_restoring_past_a_later_retitle_brings_back_the_title_from_then(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        first = repo.start_round("run1", "chat", "rev/model", request="Fix.", targets=[3])
        repo.add_round_edits("run1", first, [(3, StepEdit("One", "Uno", "Spanish."))])
        repo.finish_round("run1", first, status="ready")
        apply_decisions(repo, "run1", first, {1})
        repo.edit_step("run1", 3, output="Uno two.", chapter_title="Drizzle")  # the Edit tab
        later = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits("run1", later, [(3, StepEdit("Drizzle", "Storm", "R.", title=True))])
        repo.finish_round("run1", later, status="ready")
        apply_decisions(repo, "run1", later, {1})

        assert restore_before_round(repo, "run1", first) == 1
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    def test_restoring_a_title_only_round_puts_the_title_back(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits("run1", number, [(3, StepEdit("Rain", "Storm", "R.", title=True))])
        repo.finish_round("run1", number, status="ready")
        apply_decisions(repo, "run1", number, {1})
        assert repo.get_steps("run1")[2].chapter_title == "Storm"

        assert restore_before_round(repo, "run1", number) == 1
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    async def test_a_title_alone_changes_only_the_title(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace, title=None)
        reply: Reply = {
            "message": "Titled.",
            "edits": [],
            "titles": [{"part": "Chapter 1", "title": "Rain", "reason": "It rains."}],
        }
        number = repo.start_round("run1", "chat", "rev/model", request="Title it.", targets=[3])
        await revise_story(repo, workspace, "run1", number, FakeLLM(revise=lambda _m: reply))
        (edit,) = repo.get_rounds("run1")[-1].edits
        assert edit.edit == StepEdit("", "Rain", "It rains.", title=True)  # it was untitled

        # a copy keeps it a title edit
        apply_to_copy(repo, "run1", number, {1}, "copy1")
        assert repo.get_steps("copy1")[2].chapter_title == "Rain"
        assert repo.get_rounds("copy1")[-1].edits[0].edit.title

        assert apply_decisions(repo, "run1", number, {1}) == {1: "applied"}
        chapter = repo.get_steps("run1")[2]
        assert (chapter.chapter_title, chapter.output) == ("Rain", "One two.")

    async def test_a_bad_title_is_sent_back_to_the_model(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        replies: list[Reply] = [
            {
                "message": "Retitled.",
                "edits": [],
                "titles": [{"part": "Final plan", "title": "Storm", "reason": "R."}],
            },
            {
                "message": "Retitled.",
                "edits": [],
                "titles": [{"part": "Chapter 1", "title": "Storm", "reason": "R."}],
            },
        ]
        llm = FakeLLM(revise=lambda _m: replies.pop(0))
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        await revise_story(repo, workspace, "run1", number, llm)
        assert [e.edit.replace for e in repo.get_rounds("run1")[-1].edits] == ["Storm"]
        assert not replies

    def test_title_problems_name_each_bad_title(self) -> None:
        chapters = {"Chapter One - Rain": "Rain", "Chapter 2": None}

        def title(part: str, text: str) -> TitleEdit:
            return TitleEdit(part=part, title=text, reason="R.")

        assert title_problems(
            chapters,
            [
                title("Chapter 1", "Storm"),
                title("Final plan", "Plan"),
                title("Chapter 2", " ** "),
                title("Chapter One", "Rain"),
                title("1", "Gale"),
                title("Chapter Two", "Chapter Two - Sun"),
                title("2", "2: Sun"),
                title("Chapter One", "Chapter One"),
            ],
        ) == [
            "title 2 retitles 'Final plan', not a chapter you may edit "
            "(you may: Chapter One - Rain, Chapter 2)",
            "title 3 is empty",
            "title 4 is already the title of Chapter One - Rain",
            "title 5 retitles Chapter One - Rain again: propose one title per chapter",
            "title 6 starts with its chapter number ('Chapter Two - Sun'): give the title alone",
            "title 7 starts with its chapter number ('2: Sun'): give the title alone",
            "title 8 retitles Chapter One - Rain again: propose one title per chapter",
        ]
        # a title that starts with another number is a title
        for text in (
            "9:15 to Yuma",
            "1984: Again",
            "3.14 Ways to Fall",
            "1: The Start",
        ):
            assert title_problems({"Chapter 2": None}, [title("Chapter 2", text)]) == []

    async def test_a_retitle_alone_doesnt_make_later_steps_stale(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = await finished(repo, workspace, title_llm())
        steps = repo.get_steps(run_id)
        assert not finalise_is_stale(steps)
        assert not changed_since_draft(steps, steps[4])
        number = repo.start_round(run_id, "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits(run_id, number, [(3, StepEdit("", "Rain", "R.", title=True))])
        repo.finish_round(run_id, number, status="ready")
        assert apply_decisions(repo, run_id, number, {1}) == {1: "applied"}

        steps = repo.get_steps(run_id)
        assert steps[2].chapter_title == "Rain"
        assert not finalise_is_stale(steps)
        assert not changed_since_draft(steps, steps[4])

    def test_a_title_edit_is_stale_once_the_title_changes(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits("run1", number, [(3, StepEdit("Rain", "Storm", "R.", title=True))])
        repo.finish_round("run1", number, status="ready")
        repo.set_chapter_title("run1", 3, "Drizzle")  # retitled by hand meanwhile

        fit = edit_fit(repo.get_rounds("run1")[-1], repo.get_steps("run1"))
        assert fit == {1: "(title 'Rain'): the title has changed since"}
        assert apply_decisions(repo, "run1", number, {1}) == {1: "stale"}
        assert repo.get_steps("run1")[2].chapter_title == "Drizzle"

    def test_only_one_title_edit_per_chapter_applies(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        self.titled(repo, workspace)
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits(
            "run1",
            number,
            [
                (3, StepEdit("Rain", "Storm", "R.", title=True)),
                (3, StepEdit("Rain", "Gale", "R.", title=True)),
            ],
        )
        repo.finish_round("run1", number, status="ready")
        assert apply_decisions(repo, "run1", number, {1, 2}) == {1: "applied", 2: "stale"}
        assert repo.get_steps("run1")[2].chapter_title == "Storm"

    def test_a_title_edit_on_the_step_in_review_is_promoted_by_accept(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.add_version(
            "run1", 3, source="writer", model_id="run/model", output="One.", chapter_title="Rain"
        )
        repo.set_step_status("run1", 3, "review")
        record = repo.get_steps("run1")[2]
        assert record.status == "review" and record.display_title == "Rain"
        number = repo.start_round("run1", "chat", "rev/model", request="Retitle.", targets=[3])
        repo.add_round_edits("run1", number, [(3, StepEdit("Rain", "Storm", "R.", title=True))])
        repo.finish_round("run1", number, status="ready")
        assert apply_decisions(repo, "run1", number, {1}) == {1: "applied"}
        record = repo.get_steps("run1")[2]
        assert (record.status, record.chapter_title, record.display_title) == (
            "review",
            None,
            "Storm",
        )
        promote(repo, "run1", record)
        assert repo.get_steps("run1")[2].chapter_title == "Storm"

    def test_a_redone_title_quotes_both_titles(self) -> None:
        edits = [
            RevisionEdit(1, 3, StepEdit("Rain", "Storm", "Truer.", title=True), "redo", "Shorter"),
            RevisionEdit(2, 4, StepEdit("", "Sun", "Untitled.", title=True), "redo"),
        ]
        request = redo_request(edits, {3: "Chapter One - Rain", 4: "Chapter 2"})
        assert "### 1. Chapter One - Rain: new title: Truer.\n\nMy comment: Shorter" in request
        assert "Title:\n> Rain\n\nProposed title:\n> Storm" in request
        assert "Title:\n(untitled)\n\nProposed title:\n> Sun" in request

    def test_title_edits_read_as_titles_in_exports(self) -> None:
        assert edits_markdown(
            [StepEdit("Rain", "Storm", "Truer.", title=True), StepEdit("", "Sun", "R.", title=True)]
        ) == (
            "1. New title: Truer.\n   - ~~Rain~~\n   - Storm\n"
            "2. New title: R.\n   - *(untitled)*\n   - Sun"
        )
