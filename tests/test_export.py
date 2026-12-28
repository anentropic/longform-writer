"""Tests for markdown and ZIP exports."""

import dataclasses
import json
import zipfile
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from longform_writer.config import load_workspace
from longform_writer.domain import NewRun, PreviousStory, StepEdit, StepRecord, StepVersion
from longform_writer.export import (
    chapter_saw_all,
    file_stem,
    metadata,
    models_used,
    planning_markdown,
    planning_overview_markdown,
    planning_step_markdown,
    previous_story_line,
    revisions_markdown,
    story_markdown,
    story_title,
    summary_markdown,
    write_exports,
)
from longform_writer.pipeline import generate_run, plan_steps
from longform_writer.revise import apply_decisions

from .conftest import (
    MINIMAL_CONFIG,
    MINIMAL_PROMPTS,
    NOIR,
    Edits,
    FakeLLM,
    create_run,
    make_editor,
    make_steps,
    title_llm,
    write_workspace,
)

if TYPE_CHECKING:
    from pathlib import Path

    from longform_writer.config import Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import RunRecord

pytestmark = pytest.mark.anyio


async def generated(repo: Repository, workspace: Workspace) -> tuple[RunRecord, list[StepRecord]]:
    run_id = create_run(repo, workspace)
    await generate_run(run_id, repo, FakeLLM())
    run = repo.get_run(run_id)
    assert run is not None
    return run, repo.get_steps(run_id)


async def test_story_markdown_contains_chapters_in_order(
    repo: Repository, workspace: Workspace
) -> None:
    run, steps = await generated(repo, workspace)
    story = story_markdown(run, steps)

    assert story.startswith("# A detective who is also the victim.\n")
    assert "> A detective who is also the victim." in story
    assert story.count("## Chapter") == 3
    assert story.index("## Chapter 1") < story.index("## Chapter 2") < story.index("## Chapter 3")
    assert story.count("\n---\n") == 2
    assert "Make the plan." not in story


async def test_story_markdown_omits_unwritten_chapters(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    assert "## Chapter" not in story_markdown(run, repo.get_steps("run1"))


async def test_planning_markdown_has_non_chapter_steps(
    repo: Repository, workspace: Workspace
) -> None:
    run, steps = await generated(repo, workspace)
    planning = planning_markdown(run, steps)

    assert "## Brainstorm\n\n*Model: run/model*" in planning
    assert "## Plan\n\n*Model: test/other*\n\n[test/other] Make the plan." in planning
    assert "## Genre guidance" in planning and "> Rain and regret." in planning
    assert "Chapter 1" not in planning


async def test_planning_includes_custom_step_after_chapters(
    repo: Repository, tmp_path: Path
) -> None:
    config = MINIMAL_CONFIG + "  titles:\n    label: Chapter titles\n"
    prompts = {**MINIMAL_PROMPTS, "titles": "Title them."}
    workspace = load_workspace(write_workspace(tmp_path, config=config, prompts=prompts))
    run, steps = await generated(repo, workspace)
    assert "## Chapter titles\n\n*Model: run/model*\n\n[run/model] Title them." in (
        planning_markdown(run, steps)
    )


async def test_write_exports_bundle(repo: Repository, workspace: Workspace, tmp_path: Path) -> None:
    run, steps = await generated(repo, workspace)
    paths = write_exports(run, steps, tmp_path / "exports")

    stem = file_stem(run)
    assert stem == "a-detective-who-is-also-the-victim-run1"
    assert paths.story.read_text() == story_markdown(run, steps)
    with zipfile.ZipFile(paths.bundle) as bundle:
        assert sorted(bundle.namelist()) == [
            f"{stem}/metadata.json",
            f"{stem}/planning.md",
            f"{stem}/story.md",
        ]
        meta = json.loads(bundle.read(f"{stem}/metadata.json"))
    assert meta["status"] == "completed"
    assert meta["genre"] == "Noir"
    assert meta["genre_id"] == NOIR.id
    assert meta["genre_context_name"] == "Noir"
    assert [s["model"] for s in meta["steps"]][:2] == ["run/model", "test/other"]
    assert meta["steps"][0]["input_tokens"] > 0
    assert meta["previous_story"] is None


def test_planning_names_the_genre_the_model_was_given(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    assert "**Genre:** Noir\n" in planning_overview_markdown(run)
    other = dataclasses.replace(run, genre_context_name="hardboiled noir")
    assert "**Genre:** Noir (to the model: hardboiled noir)" in planning_overview_markdown(other)


def test_metadata_names_a_sequels_previous_story(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    sequel = dataclasses.replace(
        run,
        previous_story=PreviousStory(
            "The Last Witness", ("One.", "Two."), run_id="run0", planning=(("Characters", "C."),)
        ),
    )
    assert metadata(sequel, repo.get_steps("run1"))["previous_story"] == {
        "title": "The Last Witness",
        "run_id": "run0",
        "chapters": 2,
        "planning": ["Characters"],
        "writer_sees_all": False,
        "changes": [],
        "chapters_saw_all": [],  # none written yet
    }


def test_a_sequels_summary_says_which_chapters_saw_the_previous_story(
    repo: Repository, workspace: Workspace
) -> None:
    previous = PreviousStory("The Last Witness", ("One.", "Two."), run_id="run0")
    settings = workspace.config.run_defaults.model_copy(update={"n_chapters": 3})
    repo.create_run(
        NewRun(
            id="sequel",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=dict(NOIR.guidance),
            story_prompt="What came next.",
            settings=settings,
            previous_story=previous,
        ),
        plan_steps(
            workspace,
            genre_name="Noir",
            story_prompt="What came next.",
            planner_model="run/model",
            writer_model="run/model",
            settings=settings,
            previous_story=previous,
        ),
    )
    chapters = [r.step.index for r in repo.get_steps("sequel") if r.step.kind == "chapter"]
    repo.add_version("sequel", chapters[0], source="writer", model_id="m", output="C1.")
    repo.set_writer_sees_all("sequel", sees_all=True)
    repo.set_writer_sees_all("sequel", sees_all=True)  # unchanged: not recorded again
    repo.add_version("sequel", chapters[1], source="writer", model_id="m", output="C2.")
    run = repo.get_run("sequel")
    assert run is not None and run.previous_story is not None
    assert [sees_all for _, sees_all in run.previous_story.changes] == [True]
    steps = repo.get_steps("sequel")

    # chapter 1 was written before the change; chapter 3, still to come, will see it in full
    assert previous_story_line(run.previous_story, steps) == (
        '*Sequel to "The Last Witness": its full text (2 chapters) went to the planning steps '
        "and Chapters 2–3; the other chapters and Finalise saw only its last chapter.*"
    )
    meta = metadata(run, steps)["previous_story"]
    assert (meta["writer_sees_all"], meta["chapters_saw_all"]) == (True, [2])
    assert [change["writer_sees_all"] for change in meta["changes"]] == [True]


def test_a_chapter_saw_what_its_texts_writer_saw_not_a_cancelled_drafts(
    workspace: Workspace,
) -> None:
    def at(hour: int) -> datetime:
        return datetime(2026, 1, 1, hour, tzinfo=UTC)

    # set to see the previous story in full after the chapter was first written
    previous = PreviousStory("The Last Witness", ("One.",), True, changes=((at(2), True),))
    chapter = next(s for s in make_steps(workspace) if s.kind == "chapter")
    record = StepRecord(
        step=chapter,
        status="done",
        output="Draft.",
        attempts=1,
        input_tokens=None,
        output_tokens=None,
        started_at=None,
        finished_at=None,
        versions=[
            StepVersion(1, "writer", "a/writer", "Draft.", at(1)),
            StepVersion(2, "feedback", "a/writer", "Rewritten.", at(3), feedback="Darker."),
            # Cancel review saves the text from before review again, as a restore with no origin
            StepVersion(3, "restore", "a/writer", "Draft.", at(4)),
        ],
    )
    assert not chapter_saw_all(previous, record)


async def test_a_steps_model_is_the_one_that_wrote_its_text(
    repo: Repository, workspace: Workspace
) -> None:
    run, steps = await generated(repo, workspace)
    brainstorm = steps[0]
    at = datetime(2026, 1, 1, tzinfo=UTC)
    # Regenerate on c/draft, then Cancel review: the text is run/model's again
    cancelled = dataclasses.replace(
        brainstorm,
        step=dataclasses.replace(brainstorm.step, model_id="c/draft"),
        versions=[
            StepVersion(1, "writer", "run/model", brainstorm.output, at),
            StepVersion(2, "writer", "c/draft", "Cancelled.", at),
            StepVersion(3, "restore", "before review", brainstorm.output, at),
        ],
    )
    steps = [cancelled, *steps[1:]]
    assert planning_step_markdown(cancelled).startswith("*Model: run/model*")
    assert "c/draft" not in models_used(steps)
    meta = metadata(run, steps)
    # its text's model, and the one it's written with next (as its settings)
    assert (meta["steps"][0]["model"], meta["steps"][0]["next_model"]) == ("run/model", "c/draft")

    # cancelled before it was ever accepted: its drafts are to be written again, on c/draft
    unwritten = dataclasses.replace(cancelled, status="pending", output=None)
    assert models_used([unwritten]) == ["c/draft"]
    assert planning_step_markdown(unwritten).startswith("*Model: c/draft*")


def test_story_title_truncates_long_prompts(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    long_run = dataclasses.replace(run, story_prompt="word " * 40)
    title = story_title(long_run)
    assert len(title) <= 80 and title.endswith("…")


async def test_exports_use_generated_title_and_teaser(
    repo: Repository, title_workspace: Workspace, tmp_path: Path
) -> None:
    run_id = create_run(repo, title_workspace)
    await generate_run(run_id, repo, title_llm())
    run = repo.get_run(run_id)
    assert run is not None
    steps = repo.get_steps(run_id)

    story = story_markdown(run, steps)
    assert story.startswith("# The Last Witness\n\n**She solved every case but her own.**\n")
    assert file_stem(run) == "the-last-witness-run1"
    paths = write_exports(run, steps, tmp_path / "exports")
    with zipfile.ZipFile(paths.bundle) as bundle:
        meta = json.loads(bundle.read("the-last-witness-run1/metadata.json"))
    assert (meta["title"], meta["teaser"]) == (
        "The Last Witness",
        "She solved every case but her own.",
    )
    assert meta["synopsis"].startswith("A detective investigates her own murder.\n\n")
    assert meta["author_notes"] == "Noir, rain and regret. The city is a character."
    assert meta["background"] == ""


def test_summary_shows_inputs_and_finalise_fields(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    summary = summary_markdown(run)
    assert summary.startswith(
        "## Background context\n\n*None*\n\n"
        "## Story prompt\n\n> A detective who is also the victim.\n\n## Author's notes\n\n*Not"
    )

    finalised = dataclasses.replace(
        run, background="Part one.", author_notes="Rain.", synopsis="She names him."
    )
    assert summary_markdown(finalised) == (
        "## Background context\n\n> Part one.\n\n"
        "## Story prompt\n\n> A detective who is also the victim.\n\n"
        "## Author's notes\n\nRain.\n\n"
        "## Synopsis\n\nShe names him.\n"
    )


def test_planning_shows_background_context(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    assert "Background context" not in planning_markdown(run, repo.get_steps("run1"))

    with_background = dataclasses.replace(run, background="Part one ended in fire.")
    planning = planning_markdown(with_background, repo.get_steps("run1"))
    assert "**Background context:**\n\n> Part one ended in fire.\n\n**Story prompt:**" in planning


def test_write_exports_replaces_files_from_an_earlier_title(
    repo: Repository, workspace: Workspace, tmp_path: Path
) -> None:
    create_run(repo, workspace)
    run = repo.get_run("run1")
    assert run is not None
    exports = tmp_path / "exports"
    old = write_exports(run, repo.get_steps("run1"), exports)
    titled = dataclasses.replace(run, title="The Last Witness")
    new = write_exports(titled, repo.get_steps("run1"), exports)

    assert not old.story.exists()
    assert sorted(p.name for p in (exports / "run1").iterdir()) == sorted(
        p.name for p in (new.story, new.planning, new.bundle)
    )


async def test_versions_in_metadata_and_revisions(repo: Repository, workspace: Workspace) -> None:
    def shout(_message: str) -> Edits:
        return [{"find": "chapter", "replace": "CHAPTER", "reason": "Shout."}]

    run_id = create_run(repo, workspace, editor=make_editor(workspace))
    await generate_run(run_id, repo, FakeLLM(edits=shout))
    run = repo.get_run(run_id)
    assert run is not None
    steps = repo.get_steps(run_id)

    meta = metadata(run, steps)
    assert (meta["mode"], meta["editor"]["model"]) == ("one-shot", "ed/model")
    chapter1 = meta["steps"][2]
    assert [(v["version"], v["source"], v["model"]) for v in chapter1["versions"]] == [
        (1, "writer", "run/model"),
        (2, "editor", "ed/model"),
    ]
    assert chapter1["versions"][1]["edits"] == [
        {"find": "chapter", "replace": "CHAPTER", "reason": "Shout.", "title": False}
    ]
    assert chapter1["versions"][1]["output"] == "[run/model] Write CHAPTER 1."
    json.dumps(meta)  # serialisable

    revisions = revisions_markdown(steps)
    assert revisions.count("## Chapter") == 3
    assert "## Brainstorm" not in revisions  # one version: nothing to show
    assert "### 2. Editor\n\n*ed/model" in revisions
    assert "1. Shout.\n   - ~~chapter~~\n   - CHAPTER" in revisions


def test_an_edit_asked_for_again_in_review_keeps_its_comment_in_metadata(
    repo: Repository, workspace: Workspace
) -> None:
    run_id = create_run(repo, workspace, editor=make_editor(workspace))
    repo.add_version(run_id, 3, source="writer", model_id="run/model", output="One two.")
    repo.set_step_status(run_id, 3, "review")
    number = repo.start_round(run_id, "editor", "ed/model", targets=[3])
    edits = [StepEdit("One", "Uno", "Spanish."), StepEdit("two", "dos", "Spanish.")]
    repo.add_round_edits(run_id, number, [(3, e) for e in edits])
    repo.finish_round(run_id, number, status="ready")
    apply_decisions(repo, run_id, number, {1}, {2: "Keep it English."})
    run = repo.get_run(run_id)
    assert run is not None

    (decided,) = metadata(run, repo.get_steps(run_id), repo.get_rounds(run_id))["revision_rounds"]
    assert [(e["status"], e["comment"]) for e in decided["edits"]] == [
        ("applied", None),
        ("redo", "Keep it English."),
    ]


def test_revisions_placeholder_without_any(repo: Repository, workspace: Workspace) -> None:
    create_run(repo, workspace)
    assert revisions_markdown(repo.get_steps("run1")).startswith("*No revisions")


async def test_revision_rounds_in_metadata(repo: Repository, workspace: Workspace) -> None:
    run, steps = await generated(repo, workspace)
    number = repo.start_round(
        run.id,
        "chat",
        "rev/model",
        request="Fix.",
        targets=[3],
        temperature=0.4,
        min_p=0.2,
        redo_of=7,
    )
    repo.add_round_edits(run.id, number, [(3, StepEdit("Write", "Wrote", "Tense."))])
    repo.finish_round(run.id, number, status="ready", reply="Done.")

    (current,) = metadata(run, steps, repo.get_rounds(run.id))["revision_rounds"]
    assert (current["kind"], current["request"], current["reply"]) == ("chat", "Fix.", "Done.")
    # the request's own settings, and what it may edit and asks again for
    assert (current["temperature"], current["min_p"]) == (0.4, 0.2)
    assert (current["targets"], current["redo_of"]) == ([3], 7)
    assert current["edits"] == [
        {
            "number": 1,
            "step_index": 3,
            "status": "proposed",
            "comment": None,
            "find": "Write",
            "replace": "Wrote",
            "reason": "Tense.",
            "title": False,
        }
    ]


async def test_titled_chapters_display_with_word_numbers_and_metadata(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    for index, title in ((3, "The Rain"), (4, None), (5, "The End")):
        repo.add_version(
            "run1",
            index,
            source="writer",
            model_id="run/model",
            output=f"Prose {index}.",
            chapter_title=title,
        )
        repo.promote_step("run1", index, output=f"Prose {index}.")
        if title is not None:
            repo.edit_step("run1", index, output=f"Edited {index}.")
    run = repo.get_run("run1")
    assert run is not None
    steps = repo.get_steps("run1")
    story = story_markdown(run, steps)
    assert "## Chapter One - The Rain\n\nEdited 3." in story
    assert "## Chapter 2\n\nProse 4." in story
    assert "## Chapter Three - The End\n\nEdited 5." in story

    meta = metadata(run, steps)["steps"]
    assert (meta[2]["label"], meta[2]["chapter_title"]) == ("Chapter One - The Rain", "The Rain")
    assert meta[2]["versions"][0]["chapter_title"] == "The Rain"
    revisions = revisions_markdown(steps)
    assert "## Chapter One - The Rain" in revisions
    assert "## Chapter Three - The End" in revisions
    assert "## Chapter 4" not in revisions
