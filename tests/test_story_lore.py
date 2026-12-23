"""The story lore step: what the chapters established about the world, carried to sequels."""

from typing import TYPE_CHECKING

import pytest

from longform_writer.config import ConfigError, load_workspace
from longform_writer.domain import NewRun, StepEdit
from longform_writer.jobs import JobManager
from longform_writer.pipeline import generate_run, plan_completion, plan_steps, story_lore
from longform_writer.revise import apply_decisions, finalise_is_stale, stale_after_chapters
from longform_writer.ui import build_app

from .conftest import (
    MINIMAL_CONFIG,
    MINIMAL_PROMPTS,
    NOIR,
    TITLE_CONFIG,
    TITLE_PROMPTS,
    TITLE_REPLY,
    FakeLLM,
    user_prompts,
    write_workspace,
)
from .test_ui import handler, select, unpack_form

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from longform_writer.config import Workspace
    from longform_writer.db import Repository

STORY_LORE_CONFIG = TITLE_CONFIG + "  story_lore:\n    type: story_lore\n    label: Story lore\n"
STORY_LORE_PROMPTS = {**TITLE_PROMPTS, "story_lore": "Gather the lore.\n\n{genre_guidance}"}


@pytest.fixture
def jobs(repo: Repository) -> Generator[JobManager]:
    manager = JobManager(repo, FakeLLM(), max_concurrent=1)
    yield manager
    manager.shutdown()


@pytest.fixture
def lore_workspace(tmp_path: Path) -> Workspace:
    return load_workspace(
        write_workspace(tmp_path, config=STORY_LORE_CONFIG, prompts=STORY_LORE_PROMPTS)
    )


def lore_llm(lore: str = "The harbour bell rings for the drowned.") -> FakeLLM:
    """Echoes prompts, but answers Finalise in its format and the story lore with `lore`."""

    def reply(_model: str, prompt: str) -> str:
        if prompt.startswith("Title it"):
            return TITLE_REPLY
        return lore if prompt.startswith("Gather") else prompt

    return FakeLLM(reply=reply)


def new_run(
    repo: Repository, workspace: Workspace, run_id: str = "run1", background: str = ""
) -> str:
    settings = workspace.config.run_defaults
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="A detective who is also the victim.",
        planner_model="planner/model",
        writer_model="writer/model",
        settings=settings,
        background=background,
    )
    repo.create_run(
        NewRun(
            id=run_id,
            planner_model="planner/model",
            writer_model="writer/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=NOIR.guidance,
            story_prompt="A detective who is also the victim.",
            settings=settings,
            background=background,
            genre_id=NOIR.id,
        ),
        steps,
    )
    return run_id


class TestConfig:
    PROMPTS = {**MINIMAL_PROMPTS, "lore": "Lore.", "more": "More."}  # noqa: RUF012

    def test_it_must_come_after_the_chapters(self, tmp_path: Path) -> None:
        config = MINIMAL_CONFIG.replace("pipeline:\n", "pipeline:\n  lore:\n    type: story_lore\n")
        with pytest.raises(ConfigError, match="`type: story_lore` step must come after"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=self.PROMPTS))

    def test_at_most_one(self, tmp_path: Path) -> None:
        config = MINIMAL_CONFIG + "  lore:\n    type: story_lore\n  more:\n    type: story_lore\n"
        with pytest.raises(ConfigError, match="at most one `type: story_lore` step"):
            load_workspace(write_workspace(tmp_path, config=config, prompts=self.PROMPTS))


@pytest.mark.anyio
async def test_it_is_written_by_the_writer_from_the_whole_story(
    repo: Repository, lore_workspace: Workspace
) -> None:
    run_id = new_run(repo, lore_workspace)
    llm = lore_llm()
    await generate_run(run_id, repo, llm)

    steps = repo.get_steps(run_id)
    record = steps[-1]
    assert (record.step.kind, record.step.label) == ("story_lore", "Story lore")
    assert record.step.model_id == "writer/model"
    assert story_lore(steps) == "The harbour bell rings for the drowned."
    # it replays every chapter, and Finalise
    model_id, messages = llm.calls[-1]
    assert model_id == "writer/model"
    prompts = user_prompts(messages)
    assert [p for p in prompts if p.startswith(("Write", "Finish"))] == [
        "Write chapter 1.",
        "Write chapter 2.",
        "Finish with chapter 3.",
    ]
    assert prompts[-2:] == ["Title it.", "Gather the lore."]


def test_none_until_it_is_written(repo: Repository, lore_workspace: Workspace) -> None:
    assert story_lore(repo.get_steps(new_run(repo, lore_workspace))) is None


@pytest.mark.anyio
async def test_a_sequel_carries_it_forward(
    repo: Repository, lore_workspace: Workspace, jobs: JobManager
) -> None:
    await generate_run(new_run(repo, lore_workspace), repo, lore_llm())
    app = build_app(lore_workspace, repo, jobs)

    form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 1)))
    background = form["background"]
    assert background.startswith(
        'This story is a sequel to "The Last Witness". '
        "The previous story's author's notes, synopsis and story lore follow."
    )
    assert background.endswith("## Story lore\n\nThe harbour bell rings for the drowned.")

    # the sequel's own story lore step sees it, to carry it forward
    llm = lore_llm("Both stories' lore.")
    await generate_run(new_run(repo, lore_workspace, "sequel", background), repo, llm)
    _model, messages = llm.calls[-1]
    assert "The harbour bell rings for the drowned." in user_prompts(messages)[0]
    sequel = unpack_form(handler(app, "select_in_table")(["sequel", "run1"], select(0, 1)))
    assert sequel["background"].endswith("## Story lore\n\nBoth stories' lore.")


@pytest.mark.anyio
async def test_it_goes_stale_when_a_chapter_changes(
    repo: Repository, lore_workspace: Workspace
) -> None:
    run_id = new_run(repo, lore_workspace)
    await generate_run(run_id, repo, lore_llm())
    assert stale_after_chapters(repo.get_steps(run_id)) == []

    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(run_id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run_id, number, status="ready")
    apply_decisions(repo, run_id, number, {1})

    steps = repo.get_steps(run_id)
    assert [r.step.label for r in stale_after_chapters(steps)] == ["Title", "Story lore"]
    assert finalise_is_stale(steps)


@pytest.mark.anyio
async def test_a_sequel_warns_of_a_stale_one(
    repo: Repository, lore_workspace: Workspace, jobs: JobManager
) -> None:
    run_id = new_run(repo, lore_workspace)
    await generate_run(run_id, repo, lore_llm())
    number = repo.start_round(run_id, "chat", "rev/model", request="Fix it.")
    repo.add_round_edits(run_id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run_id, number, status="ready")
    apply_decisions(repo, run_id, number, {1})
    app = build_app(lore_workspace, repo, jobs)
    with pytest.warns(UserWarning, match="Chapters have changed since this story's Story lore"):
        form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 1)))
    assert form["background"].endswith("The harbour bell rings for the drowned.")


@pytest.mark.anyio
async def test_continue_adds_it_to_an_older_story(
    repo: Repository, lore_workspace: Workspace, title_workspace: Workspace
) -> None:
    run_id = new_run(repo, title_workspace)
    await generate_run(run_id, repo, lore_llm())
    run, steps = repo.get_run(run_id), repo.get_steps(run_id)
    assert run is not None

    start, added = plan_completion(lore_workspace, run, steps)
    assert start == len(steps) + 1
    assert [(s.kind, s.label) for s in added] == [("story_lore", "Story lore")]


def test_its_own_min_response_chars(tmp_path: Path) -> None:
    config = STORY_LORE_CONFIG.replace(
        "    type: story_lore\n", "    type: story_lore\n    min_response_chars: 200\n"
    )
    workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=STORY_LORE_PROMPTS))
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="P.",
        planner_model="m",
        writer_model="m",
        settings=workspace.config.run_defaults,
    )
    assert steps[-1].settings.min_response_chars == 200


@pytest.mark.anyio
async def test_a_short_one_is_fine(repo: Repository, lore_workspace: Workspace) -> None:
    run_id = new_run(repo, lore_workspace)
    await generate_run(run_id, repo, lore_llm("- A tower (ch. 2)."))
    run = repo.get_run(run_id)
    assert run is not None and run.status == "completed"
    steps = repo.get_steps(run_id)
    assert story_lore(steps) == "- A tower (ch. 2)."
    assert steps[-1].step.settings.min_response_chars == 1  # not the story's 500
