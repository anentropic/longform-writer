"""Tests for step planning, history replay and the generation loop."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

import pytest
from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.domain import (
    Finalise,
    NewRun,
    PlannedStep,
    PreviousStory,
    RequestSettings,
    StepEdit,
    StepRecord,
    StepSettings,
    StepVersion,
    version_lineage,
)
from longform_writer.editor import SCAN_HEADING
from longform_writer.llm import LoggedModel
from longform_writer.pipeline import (
    FEEDBACK_ACK,
    FEEDBACK_NOTE,
    StepFailedError,
    backfill_titles,
    build_history,
    changed_since_draft,
    clean_output,
    generate_run,
    is_http_failure,
    parse_finalise,
    plan_completion,
    plan_editor,
    plan_steps,
    promote,
    requested_settings,
    revise_prompt,
    revision_history,
)
from longform_writer.prompts import previous_story_block, previous_story_note

from .conftest import (
    MINIMAL_CONFIG,
    MINIMAL_PROMPTS,
    TITLE_CONFIG,
    TITLE_PROMPTS,
    TITLE_REPLY,
    Edits,
    FakeLLM,
    create_run,
    finish_run,
    last_prompt,
    make_editor,
    make_steps,
    title_llm,
    user_prompts,
    write_workspace,
)

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import VersionSource
    from longform_writer.llm import ModelFactory


class TestPlanSteps:
    def test_expands_chapters_with_first_middle_last_prompts(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, n_chapters=4)
        assert [(s.index, s.name, s.kind, s.label, s.prompt_name) for s in steps] == [
            (1, "brainstorm", "prompt", "Brainstorm", "brainstorm"),
            (2, "plan", "prompt", "Plan", "plan"),
            (3, "chapters", "chapter", "Chapter 1", "chapter_first"),
            (4, "chapters", "chapter", "Chapter 2", "chapter"),
            (5, "chapters", "chapter", "Chapter 3", "chapter"),
            (6, "chapters", "chapter", "Chapter 4", "chapter_last"),
        ]
        assert [s.chapter_number for s in steps[2:]] == [1, 2, 3, 4]
        assert steps[4].prompt == "Write chapter 3."

    def test_long_chapters_get_max_tokens_for_their_length(self, workspace: Workspace) -> None:
        def max_tokens(words: int, limit: int | None = 8000) -> list[int | None]:
            settings = workspace.config.run_defaults.model_copy(
                update={"words_per_chapter": words, "max_tokens": limit}
            )
            steps = plan_steps(
                workspace,
                genre_name="Noir",
                story_prompt="A detective.",
                planner_model="run/model",
                writer_model="run/model",
                settings=settings,
            )
            return [s.settings.max_tokens for s in steps]

        # the configured max_tokens is the least; the planning steps keep it
        assert max_tokens(1000) == [8000] * 5
        assert max_tokens(4000) == [8000, 8000, 20000, 20000, 20000]
        # no limit stays no limit
        assert max_tokens(4000, None) == [None] * 5

    def test_two_chapters_use_first_and_last(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, n_chapters=2)
        assert [s.prompt_name for s in steps if s.kind == "chapter"] == [
            "chapter_first",
            "chapter_last",
        ]

    def test_substitutes_genre_story_and_settings(self, workspace: Workspace) -> None:
        brainstorm = make_steps(workspace)[0].prompt
        assert brainstorm.startswith("Genre: Noir\n\nGenre guidance (Noir):\nRain and regret.")
        assert "Prompt: A detective who is also the victim.\n" in brainstorm
        assert "Plan 3 chapters of 1000 words." in brainstorm

    def test_empty_guidance_slot_leaves_no_trace(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, genre="Plain")
        assert steps[0].prompt.startswith("Genre: Plain\n\nPrompt:")
        assert steps[1].prompt == "Make the plan."
        assert all("Genre guidance" not in s.prompt for s in steps)

    def test_background_comes_before_the_story_prompt(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, genre="Plain", background="  Part one ended in fire.\n")
        assert steps[0].prompt.startswith(
            "Genre: Plain\n\nBackground context:\n\nPart one ended in fire.\n\nPrompt:"
        )
        assert all("Background context" not in s.prompt for s in steps[1:])

    def test_empty_background_leaves_no_trace(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, background="  ")
        assert all("Background context" not in s.prompt for s in steps)

    def test_guidance_targets_individual_chapter_prompts(self, workspace: Workspace) -> None:
        steps = make_steps(workspace)
        assert steps[-1].prompt == "Finish with chapter 3.\n\nGenre guidance (Noir):\nEnd badly."
        assert "Genre guidance" not in steps[-2].prompt

    def test_model_priority_override_then_config_then_default(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, overrides={"brainstorm": "ui/override"})
        models = {s.name: s.model_id for s in steps}
        assert models == {
            "brainstorm": "ui/override",
            "plan": "test/other",  # from step config
            "chapters": "run/model",
        }

    def test_planner_model_for_every_step_but_the_chapters_and_finalise(
        self, title_workspace: Workspace
    ) -> None:
        steps = plan_steps(
            title_workspace,
            genre_name="Noir",
            story_prompt="A prompt.",
            planner_model="planner/model",
            writer_model="writer/model",
            settings=title_workspace.config.run_defaults,
        )
        assert [(s.label, s.model_id) for s in steps] == [
            ("Brainstorm", "planner/model"),
            ("Plan", "test/other"),  # its own model, from step config
            ("Chapter 1", "writer/model"),
            ("Chapter 2", "writer/model"),
            ("Chapter 3", "writer/model"),
            ("Title", "writer/model"),  # Finalise uses the writer
        ]

    def test_a_steps_own_reasoning_replaces_its_roles(self, tmp_path: Path) -> None:
        config = MINIMAL_CONFIG.replace(
            "    temperature: 0.3\n", "    temperature: 0.3\n    reasoning: high\n"
        )
        workspace = load_workspace(write_workspace(tmp_path, config=config))
        settings = workspace.config.run_defaults.model_copy(
            update={"planner_reasoning": "low", "writer_reasoning": "none"}
        )
        steps = plan_steps(
            workspace,
            genre_name="Noir",
            story_prompt="A prompt.",
            planner_model="planner/model",
            writer_model="writer/model",
            settings=settings,
        )
        # the plan's own, from step config; the rest, their role's (the run's)
        assert [s.settings.reasoning for s in steps] == ["low", "high", "none", "none", "none"]

    def test_override_applies_to_all_chapters(self, workspace: Workspace) -> None:
        steps = make_steps(workspace, overrides={"plan": "ui/plan", "chapters": "ui/chapters"})
        assert steps[1].model_id == "ui/plan"
        assert {s.model_id for s in steps if s.kind == "chapter"} == {"ui/chapters"}

    def test_step_settings_override_run_settings(self, workspace: Workspace) -> None:
        brainstorm, plan, *_ = make_steps(workspace)
        assert brainstorm.settings.temperature == 0.7
        assert plan.settings.temperature == 0.3
        assert plan.settings.max_tokens is None  # unset: no limit
        assert plan.settings.extras == {"openrouter_reasoning": {"effort": "low"}}
        assert brainstorm.settings.extras == {}

    def test_run_reasoning_efforts_by_role(self, workspace: Workspace) -> None:
        settings = workspace.config.run_defaults.model_copy(
            update={"planner_reasoning": "high", "writer_reasoning": "none"}
        )
        steps = plan_steps(
            workspace,
            genre_name="Noir",
            story_prompt="A prompt.",
            planner_model="run/model",
            writer_model="run/model",
            settings=settings,
        )
        assert {(s.kind, s.settings.reasoning) for s in steps} == {
            ("prompt", "high"),
            ("chapter", "none"),
        }
        plan = steps[1]  # its own model's setting is kept, for steps without an effort
        assert plan.settings.extras == {"openrouter_reasoning": {"effort": "low"}}

    def test_custom_step_after_chapters(self, tmp_path: Path) -> None:
        config = MINIMAL_CONFIG + "  titles:\n    min_response_chars: 1\n"
        prompts = {**MINIMAL_PROMPTS, "titles": "Title the {n_chapters} chapters."}
        workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
        last = make_steps(workspace)[-1]
        assert (last.index, last.name, last.kind, last.prompt) == (
            6,
            "titles",
            "prompt",
            "Title the 3 chapters.",
        )
        assert last.settings.min_response_chars == 1


def record(step: PlannedStep, output: str | None) -> StepRecord:
    return StepRecord(
        step=step,
        status="pending" if output is None else "done",
        output=output,
        attempts=1,
        input_tokens=None,
        output_tokens=None,
        started_at=None,
        finished_at=None,
    )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("ModelHTTPError: status_code: 402, model_name: m, message: Out of quota", True),
        ("Chapter 1: ModelHTTPError: status_code: 503, model_name: m", True),
        ("Chapter Four - Safety Net: ModelHTTPError: status_code: 402, model_name: m", True),
        ("Chapter One - Refuse Heap: ModelHTTPError: status_code: 402, model_name: refused", True),
        ("RefusedError: Step 3 refused by m's safety filter", False),
        ("ModelHTTPError: status_code: 403, message: flagged by moderation", False),
        ("ModelHTTPError: status_code: 403, message: content_filter", False),
        ("ModelHTTPError: status_code: 403, message: restricted content", False),
        ("StepFailedError: Step 3 failed after 2 attempts", False),
        (None, False),
    ],
)
def test_is_http_failure(error: str | None, expected: bool) -> None:
    assert is_http_failure(error) is expected


class TestBuildHistory:
    def test_alternates_prompts_and_outputs_before_step(self, workspace: Workspace) -> None:
        steps = make_steps(workspace)
        records = [record(s, f"out {s.index}") for s in steps[:2]] + [record(steps[2], None)]
        history = build_history(records, upto=3)
        assert len(history) == 4
        assert [type(m) for m in history] == [ModelRequest, ModelResponse] * 2
        response = history[3]
        assert isinstance(response, ModelResponse)
        assert response.parts == [TextPart("out 2")]

    def test_missing_earlier_output_is_an_error(self, workspace: Workspace) -> None:
        steps = make_steps(workspace)
        records = [record(steps[0], None), record(steps[1], None)]
        with pytest.raises(StepFailedError, match="earlier step 1 has no output"):
            build_history(records, upto=2)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>hmm</think>\nStory.", "Story."),
        ("<THINKING>a\nb</THINKING>Story.", "Story."),
        ("<reasoning>x</reasoning> Story. <reasoning>y</reasoning>", "Story."),
        ("[thinking]x[/thinking]Story.", "Story."),
        ("{thinking}x{/thinking}Story.", "Story."),
        ("leaked reasoning</think>\n\nStory.", "Story."),
        ("  Story with <b>tags</b>.  ", "Story with <b>tags</b>."),
    ],
)
def test_clean_output(raw: str, expected: str) -> None:
    assert clean_output(raw) == expected


async def no_sleep(_: float) -> None:
    return None


@pytest.mark.anyio
class TestGenerateRun:
    async def test_completes_all_steps_with_full_history(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, fake_llm)

        run = repo.get_run(run_id)
        assert run is not None
        assert (run.status, run.steps_done, run.steps_total) == ("completed", 5, 5)
        steps = repo.get_steps(run_id)
        assert steps[1].output == "[test/other] Make the plan."
        assert all(s.attempts == 1 and s.input_tokens for s in steps)
        assert [model for model, _ in fake_llm.calls] == ["run/model", "test/other"] + [
            "run/model"
        ] * 3
        # last call replays 4 completed turns (8 messages) plus the new prompt
        _, final_messages = fake_llm.calls[-1]
        assert len(final_messages) == 9
        assert last_prompt(final_messages).startswith("Finish with chapter 3.")

    async def test_response_of_exactly_min_length_is_accepted(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        # the fixture's min_response_chars is 5
        llm = FakeLLM(reply=lambda _m, p: "12345" if p.startswith("Genre") else p)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, llm)

        brainstorm = repo.get_steps(run_id)[0]
        assert (brainstorm.output, brainstorm.attempts) == ("12345", 1)

    async def test_short_responses_are_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        replies = iter(["no", "nope", "A proper response."])
        llm = FakeLLM(reply=lambda _m, p: next(replies) if p.startswith("Genre") else p)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, llm)

        brainstorm = repo.get_steps(run_id)[0]
        assert (brainstorm.output, brainstorm.attempts) == ("A proper response.", 3)
        # quoting each, so a refusal shows as one
        assert brainstorm.notes == [
            "attempt 1: response too short (2 chars, need at least 5): “no”",
            "attempt 2: response too short (4 chars, need at least 5): “nope”",
        ]

    async def test_a_short_reply_is_quoted_on_one_line_and_cut_short(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        config = MINIMAL_CONFIG.replace("min_response_chars: 5", "min_response_chars: 1000")
        workspace = load_workspace(write_workspace(tmp_path, config=config))
        refusal = "I can't help\n\nwith that. " + "Sorry. " * 40
        replies = iter([refusal, "A proper response. " * 60])
        llm = FakeLLM(reply=lambda _m, p: next(replies) if p.startswith("Genre") else p * 200)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, llm)

        (note,) = repo.get_steps(run_id)[0].notes
        quote = note.partition(": “")[2]
        assert quote.startswith("I can't help with that. Sorry. Sorry.")
        assert quote.endswith("Sorry.…”") and len(quote) <= 160 + 2

    async def test_each_request_names_its_session_and_versions_keep_their_provider(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        sessions: list[object] = []
        cut_off = [True]

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            extra_body = cast("dict[str, object]", (info.model_settings or {}).get("extra_body"))
            sessions.append(extra_body["session_id"])
            if cut_off:  # the first attempt, rerouted after
                cut_off.pop()
                return ModelResponse(
                    parts=[TextPart("A long brainstorm that stops mid")],
                    finish_reason="length",
                    provider_details={"downstream_provider": "Google"},
                )
            return ModelResponse(
                parts=[TextPart(last_prompt(messages))],
                provider_details={"downstream_provider": "Google AI Studio"},
            )

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(respond))

        # one session per model the story's conversation is on: the plan is test/other's
        assert set(sessions) == {f"{run_id}:story:run/model", f"{run_id}:story:test/other"}
        brainstorm, plan = repo.get_steps(run_id)[:2]
        # every attempt's provider: the failed one's in its note too
        assert brainstorm.versions[-1].provider == "Google, Google AI Studio"
        assert brainstorm.notes[0].endswith("(via Google)")
        assert plan.versions[-1].provider == "Google AI Studio"

    @pytest.mark.parametrize(
        ("workspace_name", "limit"),
        [("capped_workspace", "max_tokens (8000)"), ("workspace", "the model's output limit")],
    )
    async def test_truncated_responses_are_retried(
        self, repo: Repository, request: pytest.FixtureRequest, workspace_name: str, limit: str
    ) -> None:
        workspace: Workspace = request.getfixturevalue(workspace_name)
        truncate = [True]

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompt = last_prompt(messages)
            if prompt.startswith("Genre") and truncate:
                truncate.pop()
                return ModelResponse(
                    parts=[TextPart("A long plan that stops mid")],
                    finish_reason="length",
                    usage=RequestUsage(input_tokens=100, output_tokens=4000),
                )
            return ModelResponse(
                parts=[TextPart(prompt)], usage=RequestUsage(input_tokens=100, output_tokens=50)
            )

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(respond))

        brainstorm = repo.get_steps(run_id)[0]
        assert brainstorm.output is not None and brainstorm.output.startswith("Genre")
        assert brainstorm.attempts == 2
        assert brainstorm.notes == [f"attempt 1: cut off at {limit} after 26 chars of text"]
        # the failed attempt's tokens are counted, not just the successful one's
        assert (brainstorm.input_tokens, brainstorm.output_tokens) == (200, 4050)

    @pytest.mark.parametrize(
        ("workspace_name", "limit", "hint"),
        [
            (
                "capped_workspace",
                "max_tokens (8000)",
                "Reasoning tokens count towards max_tokens: raise max_tokens, or lower",
            ),
            (
                "workspace",
                "the model's output limit",
                "Reasoning tokens count towards the model's output limit: lower",
            ),
        ],
    )
    async def test_reasoning_only_responses_fail_with_hint(
        self,
        repo: Repository,
        request: pytest.FixtureRequest,
        workspace_name: str,
        limit: str,
        hint: str,
    ) -> None:
        workspace: Workspace = request.getfixturevalue(workspace_name)

        def all_reasoning(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ThinkingPart("Let me think about this at great length...")],
                finish_reason="length",
                usage=RequestUsage(input_tokens=100, output_tokens=4000),
            )

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(all_reasoning))

        run = repo.get_run(run_id)
        assert run is not None and run.status == "failed"
        assert run.error is not None
        assert f"no text: {limit} used up before any text" in run.error
        assert hint in run.error
        assert "lower the reasoning effort for run/model in config.yaml" in run.error
        brainstorm = repo.get_steps(run_id)[0]
        assert (brainstorm.attempts, brainstorm.output_tokens) == (3, 12000)
        assert len(brainstorm.notes) == 3

    async def test_attempt_numbers_continue_across_resumes(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        tiny = FakeLLM(reply=lambda _m, p: "x" if p.startswith("Genre") else p)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, tiny)
        await generate_run(run_id, repo, fake_llm)

        brainstorm = repo.get_steps(run_id)[0]
        assert brainstorm.attempts == 4
        assert brainstorm.notes[-1].startswith("attempt 3: ")

    async def test_fails_when_retries_exhausted(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        llm = FakeLLM(reply=lambda _m, p: "tiny" if p.startswith("Make") else p)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, llm)

        run = repo.get_run(run_id)
        assert run is not None
        assert run.status == "failed"
        assert run.error is not None and "response too short" in run.error
        assert run.steps_done == 1

    async def test_resume_skips_completed_steps(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        failing = FakeLLM(reply=lambda _m, p: "x" if p.startswith("Write chapter 1") else p)
        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, failing)
        run = repo.get_run(run_id)
        assert run is not None and run.status == "failed" and run.steps_done == 2

        await generate_run(run_id, repo, fake_llm)
        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        assert len(fake_llm.calls) == 3  # only the three chapters
        _, first_resumed = fake_llm.calls[0]
        assert len(first_resumed) == 5  # brainstorm + plan replayed from the DB

    async def test_transient_http_errors_are_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        errors = [503, 429]
        delays: list[float] = []

        def flaky(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if errors:
                raise ModelHTTPError(errors.pop(0), "test/model")
            return ModelResponse(parts=[TextPart(last_prompt(messages))])

        async def record_sleep(delay: float) -> None:
            delays.append(delay)

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(flaky), sleep=record_sleep)

        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        assert delays == [1, 4]  # backoff 1 * 2**0, then 1 * 2**1 doubled for 429

    async def test_auth_errors_are_not_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        calls = 0

        def unauthorised(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            raise ModelHTTPError(401, "test/model")

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(unauthorised), sleep=no_sleep)

        run = repo.get_run(run_id)
        assert run is not None and run.status == "failed"
        assert run.error is not None and "401" in run.error
        assert calls == 1

    async def test_cancellation_marks_run_cancelled(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        started = asyncio.Event()

        async def hang(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if last_prompt(messages).startswith("Make"):
                started.set()
                await asyncio.Event().wait()
            return ModelResponse(parts=[TextPart(last_prompt(messages))])

        run_id = create_run(repo, workspace)
        task = asyncio.create_task(generate_run(run_id, repo, lambda _: FunctionModel(hang)))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        run = repo.get_run(run_id)
        assert run is not None
        assert (run.status, run.steps_done) == ("cancelled", 1)


SYNOPSIS = "A detective investigates her own murder.\n\nShe names the killer in the last chapter."
NOTES = "Noir, rain and regret. The city is a character."
EXPECTED_FINALISE = Finalise(
    title="The Last Witness",
    teaser="She solved every case but her own.",
    synopsis=SYNOPSIS,
    author_notes=NOTES,
)


class TestTitleStep:
    def test_planned_as_title_kind(self, title_workspace: Workspace) -> None:
        last = make_steps(title_workspace)[-1]
        assert (last.name, last.kind, last.prompt) == ("title", "title", "Title it.")

    def test_parses_reply(self) -> None:
        assert parse_finalise(TITLE_REPLY) == EXPECTED_FINALISE

    @pytest.mark.parametrize(
        "reply",
        [
            # markdown decoration, wrapped teaser, sections on the label's line
            '**Title:** "The Last Witness"\n\n**Teaser:** She solved every case\nbut her own.\n\n'
            "**Synopsis:**\n" + SYNOPSIS + "\n\n**Author’s Notes:** " + NOTES,
            # headings, any order
            f"## Author's notes:\n{NOTES}\n## Synopsis:\n{SYNOPSIS}\n"
            "## Teaser: She solved every case but her own.\n## Title: The Last Witness",
        ],
    )
    def test_parses_reply_variants(self, reply: str) -> None:
        assert parse_finalise(reply) == EXPECTED_FINALISE

    def test_repeated_label_stays_in_its_section(self) -> None:
        reply = TITLE_REPLY + "\nTitle: a working title we dropped."
        result = parse_finalise(reply)
        assert isinstance(result, Finalise)
        assert result.title == "The Last Witness"
        assert result.author_notes.endswith("Title: a working title we dropped.")

    @pytest.mark.parametrize(
        ("reply", "problem"),
        [
            ("The Last Witness", "missing `Title:`, `Teaser:`, `Synopsis:`, `Author's notes:`"),
            (
                "Title: The Last Witness\nTeaser: She solved every case but her own.",
                "missing `Synopsis:`, `Author's notes:`",
            ),
            (
                "Title: X\nTeaser:  \nSynopsis:\nS.\nAuthor's notes:\n",
                "nothing after `Teaser:`, `Author's notes:`",
            ),
            (
                "Title: X\nTeaser: " + "y" * 281 + "\nSynopsis: S.\nAuthor's notes: N.",
                "teaser too long (281 chars, max 280)",
            ),
        ],
    )
    def test_reports_why_parsing_failed(self, reply: str, problem: str) -> None:
        result = parse_finalise(reply)
        assert isinstance(result, str) and problem in result

    @pytest.mark.anyio
    async def test_sets_run_finalise_fields(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        run_id = create_run(repo, title_workspace)
        await generate_run(run_id, repo, title_llm())

        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        assert (run.title, run.teaser, run.synopsis, run.author_notes) == (
            EXPECTED_FINALISE.title,
            EXPECTED_FINALISE.teaser,
            EXPECTED_FINALISE.synopsis,
            EXPECTED_FINALISE.author_notes,
        )
        # judged on format, so the short reply isn't rejected by min_response_chars
        title_step = repo.get_steps(run_id)[-1]
        assert (title_step.output, title_step.attempts) == (TITLE_REPLY, 1)

    @pytest.mark.anyio
    async def test_malformed_reply_is_retried(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        replies = iter(["Title: The Last Witness\nTeaser: She solved it.", TITLE_REPLY])
        llm = FakeLLM(reply=lambda _m, p: next(replies) if p.startswith("Title it") else p)
        run_id = create_run(repo, title_workspace)
        await generate_run(run_id, repo, llm)

        title_step = repo.get_steps(run_id)[-1]
        assert title_step.attempts == 2
        assert title_step.notes == ["attempt 1: reply is missing `Synopsis:`, `Author's notes:`"]
        run = repo.get_run(run_id)
        assert run is not None and run.title == "The Last Witness"


class TestPlanCompletion:
    def completion(
        self, repo: Repository, workspace: Workspace, run_id: str = "run1"
    ) -> tuple[int, list[PlannedStep]]:
        run = repo.get_run(run_id)
        assert run is not None
        return plan_completion(workspace, run, repo.get_steps(run_id))

    def test_adds_trailing_steps_with_the_runs_own_values(
        self, repo: Repository, workspace: Workspace, title_workspace: Workspace
    ) -> None:
        # created before the pipeline had a title step, with its own edited guidance
        repo.create_run(
            NewRun(
                id="run1",
                planner_model="planner/model",
                writer_model="run/model",
                genre_name="Gone",  # no longer a genre
                genre_context_name="gone noir",  # what its prompts were given
                genre_guidance={"title": "Make it punchy."},
                story_prompt="A prompt.",
                settings=workspace.config.run_defaults,
            ),
            make_steps(workspace),
        )
        finish_run(repo)

        start, added = self.completion(repo, title_workspace)
        assert start == 6
        assert [(s.index, s.name, s.kind, s.model_id) for s in added] == [
            (6, "title", "title", "run/model")  # the run's writer, not its planner
        ]
        assert added[0].prompt == "Title it.\n\nGenre guidance (gone noir):\nMake it punchy."

    def test_redoes_a_title_step_without_synopsis_or_notes(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        create_run(repo, title_workspace)
        finish_run(repo)
        start, added = self.completion(repo, title_workspace)
        assert (start, [(s.index, s.name) for s in added]) == (6, [(6, "title")])

    def test_nothing_to_add_to_a_finalised_run(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        create_run(repo, title_workspace)
        repo.promote_step("run1", 6, output=TITLE_REPLY, finalise=EXPECTED_FINALISE)
        finish_run(repo)
        assert self.completion(repo, title_workspace) == (7, [])

    def test_unfinished_run_with_nothing_missing(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        assert self.completion(repo, workspace) == (6, [])

    def test_ignores_steps_added_before_the_runs_last_one(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        create_run(repo, workspace)
        finish_run(repo)
        config = TITLE_CONFIG.replace("  chapters:\n", "  outline:\n  chapters:\n")
        prompts = {**TITLE_PROMPTS, "outline": "Outline it."}
        later = load_workspace(write_workspace(tmp_path / "later", config=config, prompts=prompts))
        _start, added = self.completion(repo, later)
        assert [s.name for s in added] == ["title"]

    def test_keeps_a_title_step_the_pipeline_no_longer_has(
        self, repo: Repository, title_workspace: Workspace, workspace: Workspace
    ) -> None:
        create_run(repo, title_workspace)
        finish_run(repo)
        assert self.completion(repo, workspace) == (7, [])


def replies(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, TextPart)
    ]


@pytest.mark.anyio
async def test_cached_tokens_are_counted(repo: Repository, workspace: Workspace) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=100, cache_read_tokens=60, output_tokens=10)
        return ModelResponse(parts=[TextPart(last_prompt(messages))], usage=usage)

    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, lambda _: FunctionModel(respond))

    brainstorm = repo.get_steps(run_id)[0]
    assert (brainstorm.input_tokens, brainstorm.cache_read_tokens) == (100, 60)
    assert brainstorm.versions[0].cache_read_tokens == 60


EDITOR_CONFIG = MINIMAL_CONFIG + "editor:\n  context_steps: [plan]\n  recent_chapters: 1\n"


@pytest.fixture
def editor_workspace(tmp_path: Path) -> Workspace:
    return load_workspace(write_workspace(tmp_path, config=EDITOR_CONFIG))


def shout(_message: str) -> Edits:
    return [{"find": "chapter", "replace": "CHAPTER", "reason": "Emphasis."}]


async def accept_current(repo: Repository, run_id: str, llm: FakeLLM) -> None:
    """Accept the step in review and run on to the next one."""
    record = next(r for r in repo.get_steps(run_id) if r.status == "review")
    promote(repo, run_id, record)
    await generate_run(run_id, repo, llm)


def feedback(repo: Repository, workspace: Workspace, run_id: str, index: int, text: str) -> None:
    prompt = revise_prompt(workspace, text)
    repo.add_feedback(run_id, index, model_id="run/model", feedback=text, prompt=prompt)


LAST_CHAPTER_PROMPT = "Finish with chapter 3.\n\nGenre guidance (Noir):\nEnd badly."


@pytest.mark.anyio
class TestEditor:
    async def test_edits_each_chapter_and_promotes_the_edit(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        llm = FakeLLM(edits=shout)
        run_id = create_run(repo, editor_workspace, editor=make_editor(editor_workspace))
        await generate_run(run_id, repo, llm)

        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        steps = repo.get_steps(run_id)
        assert [len(r.versions) for r in steps] == [1, 1, 2, 2, 2]
        chapter1 = steps[2]
        assert chapter1.output == "[run/model] Write CHAPTER 1."
        writer, editor = chapter1.versions
        assert writer.output == "[run/model] Write chapter 1."
        assert (editor.source, editor.model_id) == ("editor", "ed/model")
        assert editor.edits == [StepEdit(find="chapter", replace="CHAPTER", reason="Emphasis.")]
        assert chapter1.attempts == 1  # the editor's call isn't a writer attempt

        # once per chapter, on the editor's model, with its instructions and context
        assert [model for model, _ in llm.editor_calls] == ["ed/model"] * 3
        _, messages = llm.editor_calls[1]
        first = messages[0]
        assert isinstance(first, ModelRequest)
        assert first.instructions == "Edit this Noir chapter."
        assert user_prompts(messages)[-1] == (
            "## Plan\n\n[test/other] Make the plan.\n\n"
            "## Chapter 1 (already edited, for context)\n\n[run/model] Write CHAPTER 1.\n\n"
            "# Chapter 2: edit this chapter\n\n[run/model] Write chapter 2."
        )
        # later steps replay the edited chapters
        _, last = llm.calls[-1]
        assert replies(last)[2:] == ["[run/model] Write CHAPTER 1.", "[run/model] Write CHAPTER 2."]

    async def test_a_chapters_own_editor_edits_it(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        llm = FakeLLM(edits=shout)
        editor = make_editor(editor_workspace)
        run_id = create_run(repo, editor_workspace, editor=editor)
        repo.set_step_settings(run_id, [], editors={4: replace(editor, model_id="own/ed")})
        await generate_run(run_id, repo, llm)
        assert [model for model, _ in llm.editor_calls] == ["ed/model", "own/ed", "ed/model"]

    async def test_a_deslop_editor_gets_the_scan_of_each_chapter(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        llm = FakeLLM(edits=shout)
        run_id = create_run(
            repo, editor_workspace, editor=make_editor(editor_workspace, style="deslop")
        )
        await generate_run(run_id, repo, llm)
        assert [model for model, _ in llm.editor_calls] == ["ed/model"] * 3
        _, messages = llm.editor_calls[1]
        first = messages[0]
        assert isinstance(first, ModelRequest)
        assert first.instructions == "De-slop this Noir chapter."
        assert (
            "# Chapter 2: edit this chapter\n\n[run/model] Write chapter 2.\n\n"
            + (f"# {SCAN_HEADING}\n\n```text\n")
            in user_prompts(messages)[-1]
        )
        steps = repo.get_steps(run_id)
        assert steps[2].output == "[run/model] Write CHAPTER 1."

    async def test_a_chapters_own_editor_doesnt_edit_a_story_without_one(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        # the story's editor switches editing on; a chapter's (for Run editor) only picks it
        llm = FakeLLM(edits=shout)
        run_id = create_run(repo, editor_workspace)
        repo.set_step_settings(run_id, [], editors={4: make_editor(editor_workspace)})
        await generate_run(run_id, repo, llm)
        assert not llm.editor_calls

    async def test_failing_editor_fails_the_run_and_resuming_only_edits(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        bad = FakeLLM(edits=lambda _m: [{"find": "nowhere", "replace": "x", "reason": "r"}])
        run_id = create_run(repo, editor_workspace, editor=make_editor(editor_workspace))
        await generate_run(run_id, repo, bad)

        run = repo.get_run(run_id)
        assert run is not None and run.status == "failed"
        assert run.error is not None and "failed after 3 editor attempts" in run.error
        chapter1 = repo.get_steps(run_id)[2]
        assert (chapter1.status, len(chapter1.versions), chapter1.attempts) == ("pending", 1, 1)
        assert chapter1.notes[0].startswith("editor attempt 1: unexpected model behaviour")

        good = FakeLLM(edits=shout)
        await generate_run(run_id, repo, good)
        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        # chapter 1's draft was kept: only chapters 2 and 3 were written
        assert [last_prompt(m) for _, m in good.calls] == ["Write chapter 2.", LAST_CHAPTER_PROMPT]
        assert repo.get_steps(run_id)[2].output == "[run/model] Write CHAPTER 1."

    async def test_resuming_writes_a_saved_draft_again_once_the_plan_changed(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        bad = FakeLLM(edits=lambda _m: [{"find": "nowhere", "replace": "x", "reason": "r"}])
        run_id = create_run(repo, editor_workspace, editor=make_editor(editor_workspace))
        await generate_run(run_id, repo, bad)
        repo.edit_step(run_id, 2, output="The new plan.")  # e.g. a Revise edit to the plan

        good = FakeLLM(edits=shout)
        await generate_run(run_id, repo, good)
        run = repo.get_run(run_id)
        assert run is not None and run.status == "completed"
        # chapter 1 was written again from the new plan, its old draft kept as a version
        _, first = good.calls[0]
        assert last_prompt(first) == "Write chapter 1."
        assert "The new plan." in str(first)
        chapter1 = repo.get_steps(run_id)[2]
        assert [v.source for v in chapter1.versions] == ["writer", "writer", "editor"]


PREVIOUS = PreviousStory(
    title="The Last Witness", chapters=("She found the body.", "She named the killer.")
)


def sequel_run(repo: Repository, workspace: Workspace, previous: PreviousStory) -> str:
    """A run of `workspace`'s pipeline that's a sequel to `previous`."""
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="What came next.",
        planner_model="planner/model",
        writer_model="writer/model",
        settings=workspace.config.run_defaults,
        background="Notes and synopsis.",
        previous_story=previous,
    )
    repo.create_run(
        NewRun(
            id="run1",
            planner_model="planner/model",
            writer_model="writer/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="What came next.",
            settings=workspace.config.run_defaults,
            background="Notes and synopsis.",
            previous_story=previous,
        ),
        steps,
    )
    return "run1"


def first_prompt(messages: list[ModelMessage]) -> str:
    """The brainstorm turn as a call saw it: its first user prompt."""
    return user_prompts(messages)[0]


@pytest.mark.anyio
class TestSequel:
    async def test_full_text_for_planning_last_chapter_for_the_rest(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        llm = title_llm()
        run_id = sequel_run(repo, title_workspace, PREVIOUS)
        await generate_run(run_id, repo, llm)

        full, note = previous_story_block(PREVIOUS), previous_story_note(PREVIOUS)
        brainstorm = repo.get_steps(run_id)[0].step.prompt
        assert "Background context:\n\nNotes and synopsis.\n\n" + full in brainstorm
        seen = {last_prompt(m).splitlines()[0]: first_prompt(m) for _, m in llm.calls}
        assert full in seen["Make the plan."]
        for prompt in ("Write chapter 1.", "Finish with chapter 3.", "Title it."):
            assert note in seen[prompt]
            assert "She found the body." not in seen[prompt]  # only the last chapter
            assert "Notes and synopsis." in seen[prompt]  # the background, as ever
        assert note.endswith("She named the killer.")

    async def test_its_planning_goes_to_the_planning_steps_before_its_chapters(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        llm = title_llm()
        previous = replace(PREVIOUS, planning=(("Characters", "# Vera\n\nA tired detective."),))
        run_id = sequel_run(repo, title_workspace, previous)
        await generate_run(run_id, repo, llm)

        full = previous_story_block(previous)
        assert full.startswith(
            'From the planning of the previous story, "The Last Witness":\n\n'
            "## Characters (from its planning, before the chapters were written)\n\n"
            "# Vera\n\nA tired detective.\n\n"
            'The full text of the previous story, "The Last Witness":\n\n## Chapter 1'
        )
        seen = {last_prompt(m).splitlines()[0]: first_prompt(m) for _, m in llm.calls}
        assert full in seen["Make the plan."]
        assert "A tired detective." not in seen["Write chapter 1."]
        assert previous_story_note(previous) in seen["Write chapter 1."]

    def test_without_planning_the_block_is_as_before(self) -> None:
        # older sequel runs' snapshotted prompts must still contain it, for the swap
        assert previous_story_block(PREVIOUS) == (
            'The full text of the previous story, "The Last Witness":\n\n'
            "## Chapter 1\n\nShe found the body.\n\n## Chapter 2\n\nShe named the killer."
        )

    async def test_writer_can_see_it_all(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        llm = title_llm()
        run_id = sequel_run(repo, title_workspace, replace(PREVIOUS, writer_sees_all=True))
        await generate_run(run_id, repo, llm)

        seen = {last_prompt(m).splitlines()[0]: first_prompt(m) for _, m in llm.calls}
        full = previous_story_block(PREVIOUS)
        assert full in seen["Write chapter 2."]
        assert full not in seen["Title it."]  # Finalise still gets the note

    async def test_revising_keeps_each_steps_view(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        run_id = sequel_run(repo, title_workspace, PREVIOUS)
        await generate_run(run_id, repo, title_llm())
        steps = repo.get_steps(run_id)
        full = previous_story_block(PREVIOUS)
        assert full in user_prompts(revision_history(steps, steps[1], PREVIOUS))[0]  # the plan
        assert full not in user_prompts(revision_history(steps, steps[2], PREVIOUS))[0]

    async def test_a_later_step_using_the_background_gets_the_note(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        # a custom step after the chapters whose own prompt has {background_context}
        config = MINIMAL_CONFIG + "  wrapup:\n    min_response_chars: 1\n"
        prompts = {**MINIMAL_PROMPTS, "wrapup": "Wrap up.\n\n{background_context}"}
        workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
        llm = FakeLLM()
        run_id = sequel_run(repo, workspace, PREVIOUS)
        await generate_run(run_id, repo, llm)

        sent = last_prompt(llm.calls[-1][1])
        assert sent.startswith("Wrap up.")
        assert previous_story_note(PREVIOUS) in sent
        assert "She found the body." not in sent
        # and so does revising it on feedback
        steps = repo.get_steps(run_id)
        history = revision_history(steps, steps[-1], PREVIOUS)
        assert "She found the body." not in user_prompts(history)[-1]

    async def test_completion_keeps_the_previous_story(
        self, repo: Repository, workspace: Workspace, title_workspace: Workspace
    ) -> None:
        run_id = sequel_run(repo, workspace, PREVIOUS)  # before the pipeline had a title
        finish_run(repo)
        run = repo.get_run(run_id)
        assert run is not None and run.previous_story == PREVIOUS
        _start, added = plan_completion(title_workspace, run, repo.get_steps(run_id))
        assert [s.name for s in added] == ["title"]


@pytest.mark.anyio
class TestInteractive:
    async def test_pauses_after_each_step(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace, mode="interactive")
        await generate_run(run_id, repo, fake_llm)

        run = repo.get_run(run_id)
        assert run is not None and (run.status, run.steps_done) == ("awaiting_review", 0)
        assert [r.status for r in repo.get_steps(run_id)][:2] == ["review", "pending"]
        # resuming with no feedback and nothing accepted changes nothing
        await generate_run(run_id, repo, fake_llm)
        run = repo.get_run(run_id)
        assert run is not None and run.status == "awaiting_review"
        assert len(fake_llm.calls) == 1

        await accept_current(repo, run_id, fake_llm)
        steps = repo.get_steps(run_id)
        assert [r.status for r in steps][:3] == ["done", "review", "pending"]
        assert len(fake_llm.calls) == 2

    async def test_feedback_revises_and_later_steps_recall_it(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace, mode="interactive")
        await generate_run(run_id, repo, fake_llm)
        for text in ("Darker.", "Shorter."):
            feedback(repo, workspace, run_id, 1, text)
            await generate_run(run_id, repo, fake_llm)

        brainstorm = repo.get_steps(run_id)[0]
        prompt = brainstorm.step.prompt
        assert [v.output for v in brainstorm.versions] == [
            f"[run/model] {prompt}",
            "[run/model] Revise it: Darker.",
            "[run/model] Revise it: Shorter.",
        ]
        # the second revision saw the first draft and the first round
        _, messages = fake_llm.calls[-1]
        assert user_prompts(messages) == [prompt, "Revise it: Darker.", "Revise it: Shorter."]
        run = repo.get_run(run_id)
        assert run is not None and (run.status, brainstorm.status) == ("awaiting_review", "review")

        await accept_current(repo, run_id, fake_llm)
        brainstorm, plan, *_ = repo.get_steps(run_id)
        assert (brainstorm.output, plan.status) == ("[run/model] Revise it: Shorter.", "review")
        # the plan saw the accepted revision and a note of the feedback, not the drafts
        _, messages = fake_llm.calls[-1]
        assert user_prompts(messages) == [
            prompt,
            f"{FEEDBACK_NOTE}\n\n- Darker.\n- Shorter.",
            "Make the plan.",
        ]
        assert replies(messages) == ["[run/model] Revise it: Shorter.", FEEDBACK_ACK]

    async def test_a_revision_not_yet_written_follows_a_new_model_for_its_step(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace, mode="interactive")
        await generate_run(run_id, repo, fake_llm)
        feedback(repo, workspace, run_id, 1, "Darker.")  # e.g. its revision failed
        brainstorm = repo.get_steps(run_id)[0]
        settings = replace(brainstorm.step.settings, temperature=0.2)
        repo.set_step_settings(run_id, [(1, "test/other", settings)])
        await generate_run(run_id, repo, fake_llm)

        brainstorm = repo.get_steps(run_id)[0]
        assert [v.model_id for v in brainstorm.versions] == ["run/model", "test/other"]
        assert brainstorm.versions[-1].output == "[test/other] Revise it: Darker."
        assert fake_llm.calls[-1][0] == "test/other"

    async def test_feedback_after_your_own_edit_revises_your_text(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace, mode="interactive")
        await generate_run(run_id, repo, fake_llm)
        feedback(repo, workspace, run_id, 1, "Darker.")
        await generate_run(run_id, repo, fake_llm)
        repo.edit_step(run_id, 1, output="My ideas.")
        feedback(repo, workspace, run_id, 1, "Shorter.")
        await generate_run(run_id, repo, fake_llm)

        # the revision started from the user's text, not the earlier feedback round
        _, messages = fake_llm.calls[-1]
        assert user_prompts(messages)[-2:] == [
            repo.get_steps(run_id)[0].step.prompt,
            "Revise it: Shorter.",
        ]
        assert replies(messages) == ["My ideas."]

        # later steps recall only the feedback since the edit
        await accept_current(repo, run_id, fake_llm)
        _, messages = fake_llm.calls[-1]
        assert f"{FEEDBACK_NOTE}\n\n- Shorter." in user_prompts(messages)

    async def test_switching_to_one_shot_finishes_the_run(
        self, repo: Repository, workspace: Workspace, fake_llm: FakeLLM
    ) -> None:
        run_id = create_run(repo, workspace, mode="interactive")
        await generate_run(run_id, repo, fake_llm)
        repo.set_mode(run_id, "one-shot")
        await accept_current(repo, run_id, fake_llm)

        run = repo.get_run(run_id)
        assert run is not None and (run.status, run.steps_done) == ("completed", 5)

    async def test_the_editor_leaves_drafts_in_review_alone(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        # in review, it proposes edits in a round instead (see test_revise.py)
        llm = FakeLLM(edits=shout)
        editor = make_editor(editor_workspace)
        run_id = create_run(repo, editor_workspace, mode="interactive", editor=editor)
        await generate_run(run_id, repo, llm)
        for _ in range(2):  # brainstorm and plan
            await accept_current(repo, run_id, llm)

        # not on the first draft, nor on a revision
        chapter1 = repo.get_steps(run_id)[2]
        assert [v.source for v in chapter1.versions] == ["writer"]
        feedback(repo, editor_workspace, run_id, 3, "Longer.")
        await generate_run(run_id, repo, llm)
        assert repo.get_steps(run_id)[2].status == "review"
        assert not llm.editor_calls

    async def test_regenerated_step_is_written_again_on_its_new_model(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        llm = FakeLLM(edits=shout)
        editor = make_editor(editor_workspace)
        run_id = create_run(repo, editor_workspace, mode="interactive", editor=editor)
        await generate_run(run_id, repo, llm)
        for _ in range(2):  # brainstorm and plan
            await accept_current(repo, run_id, llm)
        feedback(repo, editor_workspace, run_id, 3, "Longer.")
        await generate_run(run_id, repo, llm)

        chapter1 = repo.get_steps(run_id)[2]
        settings = replace(chapter1.step.settings, extras={"x": 1})
        repo.regenerate_step(run_id, 3, model_id="other/model", settings=settings)
        await generate_run(run_id, repo, llm)

        chapter1 = repo.get_steps(run_id)[2]
        assert (chapter1.status, chapter1.rewrite) == ("review", False)
        assert (chapter1.step.model_id, chapter1.step.settings) == ("other/model", settings)
        sources = [(v.source, v.model_id) for v in chapter1.versions]
        assert sources[2:] == [("writer", "other/model")]
        assert chapter1.versions[-1].output == "[other/model] Write chapter 1."
        assert not llm.editor_calls  # the editor waits for Accept
        # written from scratch: the earlier drafts and feedback aren't replayed to it
        model, messages = llm.calls[-1]
        assert model == "other/model"
        assert last_prompt(messages) == chapter1.step.prompt
        assert "Longer." not in "".join(user_prompts(messages))

        # nor recalled to the steps after it
        await accept_current(repo, run_id, llm)
        _, messages = llm.calls[-1]
        assert not any(p.startswith(FEEDBACK_NOTE) for p in user_prompts(messages))

    async def test_title_revision_must_keep_the_format(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        revisions = iter(["Title: Only a title", TITLE_REPLY])

        def reply(_model: str, prompt: str) -> str:
            if prompt.startswith("Title it"):
                return TITLE_REPLY
            return next(revisions) if prompt.startswith("Revise it") else prompt

        llm = FakeLLM(reply=reply)
        run_id = create_run(repo, title_workspace, mode="interactive")
        await generate_run(run_id, repo, llm)
        while repo.get_steps(run_id)[-1].status != "review":
            await accept_current(repo, run_id, llm)

        feedback(repo, title_workspace, run_id, 6, "Snappier title.")
        await generate_run(run_id, repo, llm)
        title = repo.get_steps(run_id)[-1]
        assert title.notes == [
            "revision attempt 1: reply is missing `Teaser:`, `Synopsis:`, `Author's notes:`"
        ]
        assert title.versions[-1].output == TITLE_REPLY

        await accept_current(repo, run_id, llm)
        run = repo.get_run(run_id)
        assert run is not None and (run.status, run.title) == ("completed", "The Last Witness")


def test_changed_since_draft_counts_accepted_text(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    finish_run(repo)  # done with no versions, as before versions were kept
    repo.edit_step("run1", 3, output="Chapter ONE.")
    steps = repo.get_steps("run1")
    assert changed_since_draft(steps, steps[4]) == ["Chapter 1"]

    # a step in review's new versions count once it's accepted
    repo.review_step("run1", 2)
    repo.add_feedback("run1", 2, model_id="run/model", feedback="Darker.", prompt="Darker.")
    steps = repo.get_steps("run1")
    assert changed_since_draft(steps, steps[4]) == ["Chapter 1"]
    repo.fill_version("run1", 2, 2, output="A darker plan.")
    steps = repo.get_steps("run1")
    assert changed_since_draft(steps, steps[4]) == ["Chapter 1"]
    promote(repo, "run1", steps[1])
    steps = repo.get_steps("run1")
    assert changed_since_draft(steps, steps[4]) == ["Plan", "Chapter 1"]


@pytest.mark.anyio
async def test_step_put_back_in_review_is_rewritten_in_place(
    repo: Repository, tmp_path: Path
) -> None:
    config = TITLE_CONFIG + "  epilogue:\n"
    prompts = {**TITLE_PROMPTS, "epilogue": "Write an epilogue."}
    workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
    llm = title_llm()
    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, llm)
    epilogue = repo.get_steps(run_id)[-1]

    repo.review_step(run_id, 6, rewrite=True)  # the title step
    title = repo.get_steps(run_id)[5]
    assert (title.status, title.rewrite, title.output) == ("review", True, TITLE_REPLY)
    await generate_run(run_id, repo, llm)

    # a one-shot run pauses for it, its output kept until it's accepted
    run = repo.get_run(run_id)
    assert run is not None and (run.status, run.mode) == ("awaiting_review", "one-shot")
    title = repo.get_steps(run_id)[5]
    assert (title.status, title.rewrite, title.output) == ("review", False, TITLE_REPLY)
    promote(repo, run_id, title)
    await generate_run(run_id, repo, llm)

    run = repo.get_run(run_id)
    assert run is not None and (run.status, run.steps_done) == ("completed", 7)
    title, after = repo.get_steps(run_id)[5:]
    assert (len(title.versions), title.attempts, title.rewrite) == (2, 2, False)
    assert after == epilogue  # untouched, not rerun
    assert sum(last_prompt(m).startswith("Title it") for _, m in llm.calls) == 2


def test_the_editors_max_tokens_is_its_own(workspace: Workspace) -> None:
    settings = workspace.config.run_defaults.model_copy(update={"max_tokens": 5000})

    def editor_max_tokens(max_tokens: int | None) -> int | None:
        editor = plan_editor(
            workspace,
            model_id="ed/model",
            genre_name="Noir",
            story_prompt="A detective who is also the victim.",
            settings=settings,
            max_tokens=max_tokens,
        )
        return editor.settings.max_tokens

    assert editor_max_tokens(None) is None  # not the story's 5000
    assert editor_max_tokens(3000) == 3000


class TestLineage:
    @staticmethod
    def versions(*specs: tuple[str, int | None]) -> list[StepVersion]:
        """Versions numbered from 1, a day apart: (source, restored_from)."""
        return [
            StepVersion(
                version=n,
                source=cast("VersionSource", source),
                model_id="m",
                output=f"Text {n}.",
                created_at=datetime(2026, 1, n, tzinfo=UTC),
                restored_from=origin,
            )
            for n, (source, origin) in enumerate(specs, 1)
        ]

    def test_a_restore_stands_for_the_lineage_it_brings_back(self) -> None:
        versions = self.versions(
            ("writer", None),
            ("feedback", None),
            ("writer", None),  # Regenerate
            ("restore", 2),  # back to the revision, after its draft
            ("feedback", None),
        )
        assert [v.version for v in version_lineage(versions)] == [1, 2, 5]

    def test_a_restore_of_a_restore_follows_it_back(self) -> None:
        versions = self.versions(
            ("writer", None), ("feedback", None), ("restore", 1), ("restore", 2)
        )
        assert [v.version for v in version_lineage(versions)] == [1, 2]

    def test_a_long_chain_of_restores_is_followed_back_at_once(self) -> None:
        # each restore of the one before: retracing every one from scratch would take ~2^27
        restores = [("restore", n - 1) for n in range(3, 30)]
        versions = self.versions(
            ("writer", None), ("feedback", None), *restores, ("feedback", None)
        )
        assert [v.version for v in version_lineage(versions)] == [1, 2, 30]

    def test_other_restores_are_versions_of_their_own(self) -> None:
        versions = self.versions(("writer", None), ("feedback", None), ("restore", None))
        assert [v.version for v in version_lineage(versions)] == [1, 2, 3]

    def test_a_restored_draft_was_drafted_when_it_was_written(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        create_run(repo, workspace)
        repo.promote_step("run1", 1, output="Brainstorm.")
        repo.add_version("run1", 2, source="writer", model_id="m", output="Plan v1.")
        repo.add_version("run1", 3, source="writer", model_id="m", output="Draft v1.")
        repo.edit_step("run1", 1, output="Brainstorm, changed.")  # after the first draft
        repo.add_version("run1", 3, source="writer", model_id="m", output="Draft v2.")
        steps = repo.get_steps("run1")
        assert changed_since_draft(steps, steps[2]) == []
        repo.restore_version("run1", 3, 1, model_id="m", settings=steps[2].step.settings)
        steps = repo.get_steps("run1")
        assert changed_since_draft(steps, steps[2]) == ["Brainstorm"]


def test_requested_settings_take_the_requests_and_a_new_models_own() -> None:
    settings = StepSettings(
        temperature=0.7,
        min_p=0.05,
        max_tokens=4000,
        min_response_chars=5,
        extras={"a": 1},
        reasoning="high",
    )
    models = {"other/model": {"b": 2}}
    same = requested_settings("m", settings, RequestSettings("m", "high"), models)
    assert same == settings  # nothing new asked for
    moved = requested_settings(
        "m",
        settings,
        RequestSettings("other/model", None, 0, temperature=0.2, min_p=0.1),
        models,
    )
    assert moved == replace(
        settings,
        extras={"b": 2},
        reasoning=None,  # the model's own
        max_tokens=None,  # 0: no limit
        temperature=0.2,
        min_p=0.1,
    )


@pytest.mark.anyio
class TestRefusals:
    """A provider's safety filter declining a step: recorded as such, and not asked again."""

    @staticmethod
    def refusing(text: str = "") -> tuple[ModelFactory, list[str]]:
        """Models that write `text` and are then refused, and the prompts they were sent."""
        calls: list[str] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(last_prompt(messages))
            return ModelResponse(
                parts=[TextPart(text)] if text else [],
                finish_reason="content_filter",
                provider_details={"finish_reason": "refusal"},
            )

        return (lambda model_id: FunctionModel(respond, model_name=model_id)), calls

    async def test_a_refusal_before_any_text_isnt_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = create_run(repo, workspace)
        factory, calls = self.refusing()
        await generate_run(run_id, repo, factory)

        assert len(calls) == 1  # not the three content retries
        brainstorm = repo.get_steps(run_id)[0]
        assert brainstorm.notes == [
            "attempt 1: refused by run/model's safety filter (finish reason: refusal)"
        ]
        run = repo.get_run(run_id)
        assert run is not None and run.status == "failed"
        assert run.error is not None and run.error.startswith(
            "RefusedError: Step 1 (Brainstorm) refused by run/model's safety filter "
            "(finish reason: refusal). Not retried"
        )

    async def test_text_cut_off_by_a_refusal_isnt_taken_for_the_step(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        # long enough to pass min_response_chars: it would otherwise pass as the whole step
        run_id = create_run(repo, workspace)
        factory, calls = self.refusing("The rain fell on the city as")
        await generate_run(run_id, repo, factory)

        assert len(calls) == 1
        brainstorm = repo.get_steps(run_id)[0]
        assert (brainstorm.status, brainstorm.output, brainstorm.versions) == ("pending", None, [])
        assert brainstorm.notes == [
            "attempt 1: refused by run/model's safety filter (finish reason: refusal): "
            "“The rain fell on the city as”"
        ]

    async def test_an_error_saying_its_refused_isnt_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        calls: list[int] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            calls.append(1)
            # a status that's otherwise retried
            raise ModelHTTPError(502, "test/model", body="Request flagged by moderation")

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(respond))

        assert len(calls) == 1
        (note,) = repo.get_steps(run_id)[0].notes
        assert note == (
            "attempt 1: refused by run/model's safety filter "
            "(finish reason: HTTP 502: Request flagged by moderation)"
        )

    async def test_a_failed_attempt_names_the_providers_own_finish_reason(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        replies = iter(["Hm.", "A long enough brainstorm."])

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart(next(replies, last_prompt(messages)))],
                provider_details={"finish_reason": "end_turn"},
            )

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(respond))

        brainstorm = repo.get_steps(run_id)[0]
        assert brainstorm.notes == [
            "attempt 1: response too short (3 chars, need at least 5): “Hm.” "
            "(finish reason: end_turn)"
        ]
        assert brainstorm.output == "A long enough brainstorm."

    async def test_a_reply_with_no_text_names_the_providers_own_finish_reason(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[ThinkingPart("Hmm...")],
                finish_reason="length",
                provider_details={"finish_reason": "max_tokens"},
            )

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, lambda _: FunctionModel(respond))

        note = repo.get_steps(run_id)[0].notes[0]
        assert note.startswith("attempt 1: no text: ")
        assert note.endswith("(finish reason: max_tokens)")


@pytest.mark.anyio
class TestTelemetry:
    """Every request is saved in `model_requests`, tagged with what it was for."""

    async def test_each_request_is_saved_with_its_step_and_attempt(
        self, repo: Repository, editor_workspace: Workspace
    ) -> None:
        replies = iter(["no", "A proper response."])
        llm = FakeLLM(reply=lambda _m, p: next(replies) if p.startswith("Genre") else p)

        def factory(model_id: str) -> LoggedModel:
            return LoggedModel(llm(model_id), record=repo.record_request)

        run_id = create_run(repo, editor_workspace, editor=make_editor(editor_workspace))
        await generate_run(run_id, repo, factory)

        rows = repo.get_requests(run_id)
        tags = [
            (r["conversation"], r["step_index"], r["purpose"], r["attempt"], r["model_id"])
            for r in rows
        ]
        assert tags[:3] == [
            ("story", 1, "attempt", 1, "run/model"),  # too short, retried
            ("story", 1, "attempt", 2, "run/model"),
            ("story", 2, "attempt", 1, "test/other"),
        ]
        # each chapter, then its editor
        assert tags[3:5] == [
            ("story", 3, "attempt", 1, "run/model"),
            ("editor", 3, "editor attempt", 1, "ed/model"),
        ]
        assert len(rows) == 2 + 1 + 3 * 2
        assert all(r["words"] is None for r in rows if r["conversation"] == "editor")
        first = rows[0]
        assert first["status"] == "ok"
        assert first["session_id"] == f"{run_id}:story:run/model"
        assert first["message_count"] == 1 and first["request_chars"] > 0
        assert json.loads(first["settings_json"])["openrouter_usage"] == {"include": True}
        assert first["input_tokens"] is not None and first["duration_ms"] >= 0
        assert "no" in first["response_json"]  # the rejected reply is kept too

    async def test_a_chapter_request_records_its_target_word_count(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = create_run(repo, workspace)

        await generate_run(
            run_id,
            repo,
            lambda model_id: LoggedModel(FakeLLM()(model_id), record=repo.record_request),
        )

        kinds = {r.step.index: r.step.kind for r in repo.get_steps(run_id)}
        words = {kinds[r["step_index"]]: r["words"] for r in repo.get_requests(run_id)}
        assert words == {"prompt": None, "chapter": workspace.config.run_defaults.words_per_chapter}

    async def test_a_chapter_with_its_own_word_count_records_that_one(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        run_id = create_run(repo, workspace)
        chapter = next(r.step for r in repo.get_steps(run_id) if r.step.kind == "chapter")
        own = replace(chapter.settings, words_per_chapter=2500)
        repo.set_step_settings(run_id, [(chapter.index, chapter.model_id, own)])

        await generate_run(
            run_id,
            repo,
            lambda model_id: LoggedModel(FakeLLM()(model_id), record=repo.record_request),
        )

        words = {r["step_index"]: r["words"] for r in repo.get_requests(run_id)}
        default = workspace.config.run_defaults.words_per_chapter
        assert words[chapter.index] == 2500
        assert {w for i, w in words.items() if i != chapter.index and w} <= {default}

    async def test_a_failed_request_is_saved_with_its_error(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        errors = [503]

        def flaky(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if errors:
                raise ModelHTTPError(errors.pop(0), "test/model", body={"error": "busy"})
            return ModelResponse(parts=[TextPart(last_prompt(messages))])

        def factory(model_id: str) -> LoggedModel:
            return LoggedModel(FunctionModel(flaky), record=repo.record_request)

        run_id = create_run(repo, workspace)
        await generate_run(run_id, repo, factory, sleep=no_sleep)

        failed, retried = repo.get_requests(run_id)[:2]
        assert (failed["status"], failed["http_status"], failed["error_type"]) == (
            "error",
            503,
            "ModelHTTPError",
        )
        assert json.loads(failed["error_body_json"]) == {"error": "busy"}
        assert failed["response_json"] is None
        # an HTTP retry is the same attempt
        assert (retried["status"], retried["attempt"]) == ("ok", failed["attempt"])


@pytest.mark.anyio
async def test_a_chapters_title_is_metadata_and_replays_on_the_first_line(
    repo: Repository, workspace: Workspace
) -> None:
    def reply(model: str, prompt: str) -> str:
        if prompt.startswith("Write chapter 1"):
            return "Title: The Rain\n\nRain fell on the empty street."
        if prompt.startswith("Write chapter 2") or prompt.startswith("Finish"):
            return f"Prose of {prompt.splitlines()[0]}."
        return f"[{model}] {prompt}"

    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, FakeLLM(reply=reply))
    steps = repo.get_steps(run_id)
    chapter1, chapter2 = steps[2], steps[3]
    assert (chapter1.chapter_title, chapter1.output) == (
        "The Rain",
        "Rain fell on the empty street.",
    )
    assert (chapter2.chapter_title, chapter2.output) == (
        None,
        "Prose of Write chapter 2..",
    )
    history = build_history(steps, 5)
    responses = []
    for message in history:
        if isinstance(message, ModelResponse):
            part = message.parts[0]
            assert isinstance(part, TextPart)
            responses.append(part.content)
    assert responses[2] == "Title: The Rain\n\nRain fell on the empty street."
    assert responses[3] == "Prose of Write chapter 2.."
    assert "Title: " not in (chapter2.output or "")


@pytest.mark.anyio
async def test_a_feedback_revision_keeps_its_old_title_or_takes_a_new_one(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    repo.add_version(
        "run1",
        3,
        source="writer",
        model_id="run/model",
        output="Original prose.",
        chapter_title="First",
    )
    repo.promote_step("run1", 3, output="Original prose.")
    repo.add_feedback(
        "run1", 3, model_id="run/model", feedback="Darker.", prompt="Revise it: Darker."
    )
    pending = repo.get_steps("run1")[2].pending_feedback
    assert pending is not None and pending.chapter_title == "First"
    repo.fill_version(
        "run1", 3, pending.version, output="Revised prose with no title.", chapter_title="First"
    )
    chapter = repo.get_steps("run1")[2]
    history = revision_history([chapter], chapter)
    responses = []
    for message in history:
        if isinstance(message, ModelResponse):
            part = message.parts[0]
            assert isinstance(part, TextPart)
            responses.append(part.content)
    assert responses == [
        "Title: First\n\nOriginal prose.",
        "Title: First\n\nRevised prose with no title.",
    ]


@pytest.mark.anyio
async def test_backfill_titles_skips_titled_chapters_uses_the_texts_model_and_continues(
    repo: Repository, workspace: Workspace
) -> None:
    from longform_writer.llm import LoggedModel

    create_run(repo, workspace)
    await generate_run("run1", repo, FakeLLM())
    steps = repo.get_steps("run1")
    assert [r.chapter_title for r in steps[2:]] == [None, None, None]
    # chapter 2's text was written by another model, and chapter 1's step now points at a
    # third model for its next write: backfill asks each chapter's own writer's model
    repo.add_version("run1", 4, source="writer", model_id="test/other", output="Other prose.")
    repo.promote_step("run1", 4, output="Other prose.")
    repo.set_step_settings("run1", [(3, "next/model", steps[2].step.settings)])
    # chapter 3's actual writer fails, and backfill carries on with the others
    repo.add_version("run1", 5, source="writer", model_id="broken/model", output="Broken prose.")
    repo.promote_step("run1", 5, output="Broken prose.")
    before = {r.step.index: (r.attempts, len(r.versions), r.output) for r in repo.get_steps("run1")}
    calls: list[str] = []

    def factory(model_id: str) -> LoggedModel:
        calls.append(model_id)
        if model_id == "broken/model":
            raise RuntimeError("down")

        def reply(_model: str, prompt: str) -> str:
            return "Title: Backfilled"

        return LoggedModel(FakeLLM(reply=reply)(model_id), record=repo.record_request)

    failures = await backfill_titles(repo, workspace, "run1", factory)
    assert list(failures) == [5] and "RuntimeError" in failures[5]
    assert calls == ["run/model", "test/other", "broken/model"]
    after = repo.get_steps("run1")
    assert [r.chapter_title for r in after[2:]] == ["Backfilled", "Backfilled", None]
    assert {r.step.index: (r.attempts, len(r.versions), r.output) for r in after} == before
    rows = repo.get_requests("run1")
    assert [(r["model_id"], r["conversation"], r["purpose"], r["step_index"]) for r in rows] == [
        ("run/model", "title", "title attempt", 3),
        ("test/other", "title", "title attempt", 4),
    ]
    # a second run skips the two now-titled chapters and asks only for chapter 3
    calls.clear()
    failures = await backfill_titles(repo, workspace, "run1", factory)
    assert list(failures) == [5] and calls == ["broken/model"]


def test_a_sequels_previous_story_titles_display_and_replay() -> None:
    previous = PreviousStory(
        "The Last Witness",
        ("One.", "Two.", "Three."),
        chapter_titles=("The Rain", None, "The End"),
    )
    assert previous.title_of(0) == "The Rain" and previous.title_of(1) is None
    assert previous.title_of(9) is None
    full = previous_story_block(previous)
    assert "## Chapter One - The Rain\n\nOne." in full
    assert "## Chapter 2\n\nTwo." in full
    assert "## Chapter Three - The End\n\nThree." in full
    assert previous_story_note(previous).endswith(
        "It ended with this chapter, for continuity:\n\nTitle: The End\n\nThree."
    )
    old = PreviousStory("No Titles", ("One.",))
    assert previous_story_block(old) == (
        'The full text of the previous story, "No Titles":\n\n## Chapter 1\n\nOne.'
    )


@pytest.mark.anyio
async def test_regenerating_without_a_title_line_keeps_the_chapters_title(
    repo: Repository, workspace: Workspace
) -> None:
    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, FakeLLM())
    repo.set_chapter_title(run_id, 3, "The Rain")
    repo.review_step(run_id, 3)
    repo.regenerate_step(
        run_id, 3, model_id="run/model", settings=repo.get_steps(run_id)[2].step.settings
    )
    await generate_run(run_id, repo, FakeLLM())
    chapter = repo.get_steps(run_id)[2]
    assert (chapter.status, chapter.versions[-1].chapter_title) == ("review", "The Rain")
