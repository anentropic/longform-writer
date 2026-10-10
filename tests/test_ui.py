"""Smoke tests for the Gradio UI."""

import asyncio
import dataclasses
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
import gradio.themes as gr_themes
import pytest
from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.db import Repository
from longform_writer.domain import Finalise, Genre, NewRun, PreviousStory, StepEdit
from longform_writer.editor import REDO_ONLY
from longform_writer.jobs import JobManager
from longform_writer.pipeline import build_history, plan_steps
from longform_writer.reader import page_html
from longform_writer.ui import (
    ALL_AHEAD,
    REVIEWING,
    STORY_GENRE,
    StoryGenre,
    _apply_box,
    _comment_box,
    _fingerprint,
    _guidance_slots,
    _redo_box,
    _settings_label,
    build_app,
    edit_diff_html,
    resolve_theme,
)

from .conftest import (
    CAPPED_CONFIG,
    MINIMAL_CONFIG,
    MINIMAL_PROMPTS,
    NOIR,
    PLAIN,
    TITLE_REPLY,
    Edits,
    FakeLLM,
    Reply,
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
    from collections.abc import Callable, Generator

    from longform_writer.config import Workspace


@pytest.fixture
def jobs(repo: Repository) -> Generator[JobManager]:
    manager = JobManager(repo, FakeLLM(), max_concurrent=1)
    yield manager
    manager.shutdown()


def handler(app: gr.Blocks, name: str) -> Callable[..., Any]:
    block_fn = next(f for f in app.fns.values() if f.name == name)
    fn = cast("Callable[..., Any] | None", block_fn.fn)
    assert fn is not None
    return fn


def settings_note(app: gr.Blocks) -> Callable[[str, str | None], str]:
    """Step settings' note on the steps chosen."""
    choose = handler(app, "choose_settings_steps")
    return lambda run_id, target: choose(run_id, target)[0]


def test_build_app_has_a_model_row_per_pipeline_step(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    labels = {getattr(block, "label", None) for block in app.blocks.values()}
    assert {"Brainstorm", "Plan", "Chapters (all chapters)"} <= labels


def test_render_completed_run_shows_story_and_downloads(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    render = handler(build_app(workspace, repo, jobs), "force_render")

    (fingerprint, table, ids, _detail, header, *_buttons, story_dl, planning_dl, bundle_dl,
     story, planning, summary, steps) = render("run1")  # fmt: skip

    assert fingerprint and ids == ["run1"]
    # no title step, so no synopsis or author's notes to write a sequel from
    assert table["data"][0][:4] == ["↩ Reuse", "", table["data"][0][2], "✅ completed"]
    assert "**completed** · 5/5 steps" in header
    assert story.count("## Chapter") == 3
    assert "> A detective who is also the victim." not in story  # it's on the Summary tab
    assert "## Story prompt\n\n> A detective who is also the victim." in summary
    assert planning.startswith("run1:")  # the Planning tab's key: its tabs are built from it
    assert len(steps["data"]) == 5
    for button in (story_dl, planning_dl, bundle_dl):
        assert button.visible
        assert Path(button.value["path"]).exists()  # gradio stores it as FileData


def test_render_skips_when_nothing_changed(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    first = handler(app, "force_render")("run1")
    second = handler(app, "render")("run1", first[0])
    assert all(update == gr.update() for update in second)


def test_delete_removes_exports_and_forced_render_clears_workspace(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    handler(app, "force_render")("run1")
    exports_dir = workspace.config.exports_dir / "run1"
    assert exports_dir.is_dir()

    handler(app, "delete")("run1")
    assert repo.get_run("run1") is None
    assert not exports_dir.exists()

    # the empty workspace's fingerprint is "", which must not suppress a forced render
    fingerprint, table, ids, detail, *_ = handler(app, "force_render")(None)
    assert (fingerprint, table["data"], ids, detail.visible) == ("", [], [], False)


def test_an_untitled_story_is_listed_by_its_id(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    create_run(repo, workspace)

    def listed_title() -> str:
        _fingerprint, table, *_ = handler(app, "force_render")("run1")
        return table["data"][0][5]

    assert listed_title() == "run1"
    finish_run(repo)  # finished with no Finalise to title it
    assert listed_title() == "run1"
    repo.set_finalise("run1", Finalise("Title", "Teaser.", "Synopsis.", "Notes."))
    assert listed_title() == "Title"


def test_a_story_takes_its_own_title_over_finalises(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    create_run(repo, workspace)
    load, save = handler(app, "load_title"), handler(app, "save_title")

    def shown() -> tuple[str, str]:
        _fingerprint, table, _ids, _detail, header, *_ = handler(app, "force_render")("run1")
        return table["data"][0][5], header

    assert load("run1") == ""
    repo.set_status("run1", "running")  # at any time, even while it's being written
    assert save("run1", "  The   Long  Night ") == "The Long Night"
    assert load("run1") == "The Long Night"
    listed, header = shown()
    assert listed == "The Long Night" and header.startswith("## The Long Night")

    # Finalise's title is kept apart, and doesn't replace the story's own
    repo.set_finalise("run1", Finalise("Title", "Teaser.", "Synopsis.", "Notes."))
    run = repo.get_run("run1")
    assert run is not None and (run.custom_title, run.title) == ("The Long Night", "Title")
    assert shown()[0] == "The Long Night"
    # until it has none
    assert save("run1", "  ") == ""
    assert shown()[0] == "Title"
    run = repo.get_run("run1")
    assert run is not None and run.custom_title is None


def test_render_shows_retry_reasons(repo: Repository, workspace: Workspace, jobs: JobManager):
    create_run(repo, workspace)
    repo.set_status("run1", "running")
    repo.start_step("run1", 1)
    repo.record_failed_attempt("run1", 1, note="attempt 1: no text: max_tokens used up")
    render = handler(build_app(workspace, repo, jobs), "force_render")

    header, steps = render("run1")[4], render("run1")[-1]
    assert "Working on: *Brainstorm* (run/model) · attempt 2 · started" in header
    assert "⚠️ Last retry: attempt 1: no text: max_tokens used up" in header
    assert steps["data"][0][-1] == "attempt 1: no text: max_tokens used up"


def textbox(app: gr.Blocks, label: str) -> gr.Textbox:
    return next(b for b in app.blocks.values() if isinstance(b, gr.Textbox) and b.label == label)


NOIR_PROMPT = "A detective who is also the victim."
NOIR_BACKGROUND = "The city never forgets."
# guidance boxes in pipeline order: brainstorm, plan, chapter_first, chapter, chapter_last
NOIR_GUIDANCE = ["Rain and regret.", "", "", "", "End badly."]
NO_GUIDANCE = [""] * 5
# what the New story form filled in from Noir: its background, then its guidance
NOIR_FILLED = (NOIR_BACKGROUND, *NOIR_GUIDANCE)


def test_new_story_form_prefilled_from_first_genre(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    assert not textbox(app, "Story prompt").value
    assert textbox(app, "Background context").value == NOIR_BACKGROUND
    assert textbox(app, "Brainstorm").value == "Rain and regret."
    assert textbox(app, "Plan").value == ""
    assert textbox(app, "Chapters: last chapter (chapter_last)").value == "End badly."


def test_new_story_form_refreshes_genres_on_load(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    gothic = Genre(
        "Gothic",
        context_name="Gothic",
        background="A crumbling abbey.",
        guidance={"plan": "Dread."},
    )
    repo.save_genre(gothic)
    choices, story_genre, background, *guidance_and_genres_tab = handler(app, "load_genres")()
    assert story_genre is None
    guidance, (filled, pick, *_genres_form) = (
        guidance_and_genres_tab[:5],
        guidance_and_genres_tab[5:],
    )
    assert filled == (background, *guidance)
    # by name: Gothic comes first now
    assert [name for name, _ in choices.choices] == ["Gothic", "Noir", "Plain"]
    assert choices.value == gothic.id
    assert (background, guidance) == ("A crumbling abbey.", ["", "Dread.", "", "", ""])
    assert [name for name, _ in pick.choices] == ["Gothic", "Noir", "Plain"]


def test_new_story_form_without_genres(workspace: Workspace, tmp_path: Path):
    empty = Repository(tmp_path / "empty.db")
    jobs = JobManager(empty, FakeLLM(), max_concurrent=1)
    try:
        app = build_app(workspace, empty, jobs)
        assert textbox(app, "Background context").value == ""
        gen = workspace.config.run_defaults
        with pytest.raises(gr.Error, match="Choose a genre"):
            handler(app, "start_run")(
                "run/model", "run/model", None, None, "", "A prompt.", 3, gen.words_per_chapter,
                gen.temperature, gen.min_p, 0, "one-shot", False, "(default)", None, False,
                *["(default)"] * 3, None, *["(default)"] * 3, *NO_GUIDANCE,
            )  # fmt: skip
    finally:
        jobs.shutdown()


def test_changing_genre_swaps_untouched_values_only(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    change_genre = handler(build_app(workspace, repo, jobs), "change_genre")

    # untouched background and guidance: swapped for the new genre's (all empty for Plain),
    # which the form then remembers it filled in
    *shown, filled = change_genre(PLAIN.id, None, NOIR_FILLED, NOIR_BACKGROUND, *NOIR_GUIDANCE)
    assert shown == ["", *NO_GUIDANCE]
    assert filled == ("", *NO_GUIDANCE)
    # empty fields are filled
    *shown, filled = change_genre(NOIR.id, None, filled, "", *NO_GUIDANCE)
    assert shown == [NOIR_BACKGROUND, *NOIR_GUIDANCE]
    assert filled == NOIR_FILLED
    # anything the user wrote is left alone
    edited = ["My brainstorm notes.", "", "", "", "End badly."]
    background, brainstorm, *_rest, last, _filled = change_genre(
        PLAIN.id, None, NOIR_FILLED, "My own world.", *edited
    )
    assert (background, brainstorm) == (gr.update(), gr.update())
    assert last == ""  # untouched genre guidance still swaps


def test_changing_genre_swaps_what_a_since_deleted_genre_filled_in(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    # the form filled in Noir's, then Noir was deleted (or edited) in the Genres tab
    app = build_app(workspace, repo, jobs)
    handler(app, "delete_genre")(NOIR.id, NOIR.id, None)
    *shown, _filled = handler(app, "change_genre")(
        PLAIN.id, None, NOIR_FILLED, NOIR_BACKGROUND, *NOIR_GUIDANCE
    )
    assert shown == ["", *NO_GUIDANCE]


class TestGenresTab:
    """The Genres tab's form: Edit genre, Name, Background context, the guidance boxes."""

    @staticmethod
    def form(values: list[Any]) -> dict[str, Any]:
        """genre_form's values, by name."""
        editing, name, context_name, background, *rest = values
        guidance, (note, delete, confirm) = rest[:5], rest[5:]
        return {
            "editing": editing,
            "name": name,
            "context_name": context_name,
            "background": background,
            "guidance": guidance,
            "note": note,
            "delete": delete.visible,
            "confirm": confirm.visible,
        }

    def test_picking_a_genre_shows_it(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        form = self.form(handler(build_app(workspace, repo, jobs), "pick_genre")(NOIR.id))
        assert form == {
            "editing": NOIR.id,
            "name": "Noir",
            "context_name": "Noir",
            "background": NOIR_BACKGROUND,
            "guidance": NOIR_GUIDANCE,
            "note": "",
            "delete": True,
            "confirm": False,
        }

    def test_new_genre_clears_the_form(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        pick, *values = handler(build_app(workspace, repo, jobs), "new_genre")()
        form = self.form(values)
        assert pick is None
        assert (form["editing"], form["name"], form["background"]) == (None, "", "")
        assert form["guidance"] == NO_GUIDANCE
        assert not form["delete"]

    def test_saving_a_new_genre(self, repo: Repository, workspace: Workspace, jobs: JobManager):
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        pick, new_story, *values = save_genre(
            None, NOIR.id, None, "  Gothic ", "", " A crumbling abbey.\n", "Dread.", " ", "", "", ""
        )
        assert repo.get_genre(pick.value) == Genre(
            "Gothic",
            context_name="Gothic",  # left empty: the name
            background="A crumbling abbey.",
            guidance={"brainstorm": "Dread."},
            id=pick.value,
        )
        assert [name for name, _ in pick.choices] == ["Gothic", "Noir", "Plain"]
        assert new_story.value == NOIR.id  # the New story form keeps its choice
        assert self.form(values)["editing"] == pick.value  # saving again saves over it

    def test_saving_over_a_genre_can_rename_it(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        # the form still has its context name
        pick, new_story, *_ = save_genre(
            NOIR.id, NOIR.id, None, "Neo-noir", "Noir", "", *NOIR_GUIDANCE
        )
        assert repo.get_genre(NOIR.id) == Genre(
            "Neo-noir", context_name="Noir", guidance=NOIR.guidance, id=NOIR.id
        )
        assert [g.name for g in repo.list_genres()] == ["Neo-noir", "Plain"]
        # the New story form's choice is the same genre, by id, now with its new name
        assert (pick.value, new_story.value) == (NOIR.id, NOIR.id)
        assert ("Neo-noir", NOIR.id) in new_story.choices

    def test_saving_needs_a_new_name(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        with pytest.raises(gr.Error, match="Give the genre a name"):
            save_genre(None, NOIR.id, None, "  ", "", "", *NO_GUIDANCE)
        with pytest.raises(gr.Error, match="already a genre called 'Noir'"):
            save_genre(None, NOIR.id, None, "noir", "", "", *NO_GUIDANCE)
        with pytest.raises(gr.Error, match="already a genre called 'Plain'"):
            save_genre(NOIR.id, NOIR.id, None, "Plain", "", "", *NO_GUIDANCE)
        save_genre(
            NOIR.id, NOIR.id, None, "NOIR", "", "", *NO_GUIDANCE
        )  # its own name, in another case
        assert [g.name for g in repo.list_genres()] == ["NOIR", "Plain"]

    def test_guidance_for_prompts_without_a_box_is_kept(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        old = Genre(
            "Old", context_name="Old", guidance={"epilogue": "Tie it up.", "plan": "Be bleak."}
        )
        repo.save_genre(old)
        app = build_app(workspace, repo, jobs)
        form = self.form(handler(app, "pick_genre")(old.id))
        assert form["guidance"] == ["", "Be bleak.", "", "", ""]
        assert "guidance for `epilogue`, which no prompt in the pipeline takes now" in form["note"]

        handler(app, "save_genre")(old.id, None, None, "Old", "", "", *NO_GUIDANCE)
        assert repo.get_genre(old.id) == Genre(
            "Old", context_name="Old", guidance={"epilogue": "Tie it up."}, id=old.id
        )

    def test_deleting_a_genre(self, repo: Repository, workspace: Workspace, jobs: JobManager):
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        delete, confirm = handler(app, "confirm_delete_genre")()
        assert (delete.visible, confirm.visible) == (False, True)

        pick, new_story, *values = handler(app, "delete_genre")(NOIR.id, NOIR.id, None)
        assert [g.name for g in repo.list_genres()] == ["Plain"]
        assert ([name for name, _ in pick.choices], pick.value) == (["Plain"], None)
        assert new_story.value is None
        assert self.form(values)["editing"] is None
        # its runs keep what they were written with
        run = repo.get_run("run1")
        assert run is not None
        assert (run.genre_name, run.genre_guidance) == ("Noir", NOIR.guidance)

        # reusing one of them carries its genre over all the same
        form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 0)))
        assert form["story_genre"] == StoryGenre(
            NOIR.id, "Noir", "Noir", tuple(NOIR.guidance.items())
        )
        assert form["genre"].value == STORY_GENRE
        assert form["genre"].choices == [
            ("Plain", PLAIN.id),
            ("Noir (from the story)", STORY_GENRE),
        ]
        assert form["guidance"] == NOIR_GUIDANCE


def test_the_model_gets_the_genres_context_name(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    thriller = Genre("My thrillers", context_name="psychological thriller", guidance=NOIR.guidance)
    repo.save_genre(thriller)
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", thriller.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, 0, "one-shot", False, "(default)", None, False,
        *["(default)"] * 3, None, *["(default)"] * 3, *NOIR_GUIDANCE,
    )  # fmt: skip
    jobs.wait(run_id, timeout=10)

    run = repo.get_run(run_id)
    assert run is not None
    assert (run.genre_name, run.genre_context_name) == ("My thrillers", "psychological thriller")
    brainstorm = repo.get_steps(run_id)[0].step.prompt
    assert brainstorm.startswith(
        "Genre: psychological thriller\n\nGenre guidance (psychological thriller):"
    )
    assert "My thrillers" not in brainstorm
    # the app shows its own name
    _fingerprint, table, *_ = handler(app, "force_render")(run_id)
    assert table["data"][0][6] == "My thrillers"
    # and reusing the story carries both over
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["story_genre"][1:3] == ("My thrillers", "psychological thriller")


def test_generate_uses_edited_guidance_and_background(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    start_run = handler(build_app(workspace, repo, jobs), "start_run")
    gen = workspace.config.run_defaults
    tabs, run_id, _ = start_run(
        "run/model",  # planner
        "run/model",  # writer
        NOIR.id,
        None,  # no story's genre carried over
        "  Part one ended in fire.\n",
        NOIR_PROMPT,
        3,
        gen.words_per_chapter,
        gen.temperature,
        gen.min_p,
        0,  # max_tokens: an empty box, as the browser sends it
        "one-shot",
        False,  # no editor
        "(default)",
        None,  # not a sequel
        False,
        *["(default)"] * 3,  # reasoning: planner, writer, editor
        0,  # editor max tokens: an empty box
        *["(default)"] * 3,  # per-step models: brainstorm, plan, chapters
        "Fog, not rain.",  # edited brainstorm guidance
        "  ",  # blank: no plan guidance
        "",
        "",
        "End badly.",
    )
    jobs.wait(run_id, timeout=10)

    assert tabs.selected == "workspace"  # to watch it run
    run = repo.get_run(run_id)
    assert run is not None
    assert run.genre_guidance == {"brainstorm": "Fog, not rain.", "chapter_last": "End badly."}
    assert (run.genre_id, run.genre_name) == (NOIR.id, "Noir")
    assert run.background == "Part one ended in fire."
    assert run.settings.max_tokens is None  # 0: no limit
    brainstorm = repo.get_steps(run_id)[0].step.prompt
    assert "Genre guidance (Noir):\nFog, not rain." in brainstorm
    assert "Rain and regret." not in brainstorm
    assert "Background context:\n\nPart one ended in fire.\n\nPrompt:" in brainstorm


def select(row: int, col: int) -> gr.SelectData:
    return gr.SelectData(target=None, data={"index": [row, col], "value": "", "selected": True})


def app_with_finished_run(repo: Repository, workspace: Workspace, jobs: JobManager) -> gr.Blocks:
    """An app whose workspace has one run, with a background and the title step's fields."""
    settings = workspace.config.run_defaults.model_copy(
        update={"n_chapters": 4, "temperature": 1.1}
    )
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="My own premise.",
        planner_model="run/model",
        writer_model="run/model",
        settings=settings,
        model_overrides={"brainstorm": "ui/override", "chapters": "ui/chapters"},
    )
    repo.create_run(
        NewRun(
            id="run1",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=NOIR.guidance,
            story_prompt="My own premise.",
            settings=settings,
            background="Part one ended in fire.",
            genre_id=NOIR.id,
        ),
        steps,
    )
    repo.set_finalise(
        "run1",
        Finalise(
            title="The Last Witness",
            teaser="She solved every case but her own.",
            synopsis="She names the killer.",
            author_notes="Rain and regret.",
        ),
    )
    return build_app(workspace, repo, jobs)


def test_separate_planner_and_writer_models(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "planner/model", "writer/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
        None, False, *["(default)"] * 3, None, *["(default)"] * 3, *NOIR_GUIDANCE,
    )  # fmt: skip
    jobs.wait(run_id, timeout=10)

    run = repo.get_run(run_id)
    assert run is not None
    assert (run.planner_model, run.writer_model) == ("planner/model", "writer/model")
    assert [s.step.model_id for s in repo.get_steps(run_id)] == [
        "planner/model",
        "test/other",  # the plan's own model, from config
        *["writer/model"] * 3,
    ]
    _fingerprint, table, *_ = handler(app, "force_render")(run_id)
    assert table["data"][0][7] == "planner/model / writer/model"
    # reusing the run brings both back, with no per-step overrides
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert (form["planner"], form["writer"]) == ("planner/model", "writer/model")
    assert form["step_models"] == ["(default)"] * 3

    infos = handler(app, "update_default_infos")("p/model", "w/model")
    assert [info["info"] for info in infos] == [
        "(default) = p/model",
        "(default) = test/other (from config)",
        "(default) = w/model",
    ]


def unpack_form(values: list[Any]) -> dict[str, Any]:
    """select_in_table's outputs: selection, tabs, then the New story form's fields."""
    selected, tabs, planner, writer, genre, story_genre, background, prompt, *rest = values
    n_chapters, _words, temp, *rest = rest
    _min_p, _max_tokens, mode, use_editor, editor_model, previous, sees_all, *rest = rest
    planner_reasoning, writer_reasoning, editor_reasoning, editor_max_tokens, *per_step = rest
    return {
        "reasoning": (planner_reasoning, writer_reasoning, editor_reasoning),
        "editor_max_tokens": editor_max_tokens,
        "mode": mode,
        "use_editor": use_editor,
        "editor_model": editor_model,
        "previous_story": previous,
        "writer_sees_all": sees_all,
        "selected": selected,
        "tabs": tabs,
        "planner": planner,
        "writer": writer,
        "genre": genre,
        "story_genre": story_genre,
        "background": background,
        "prompt": prompt,
        "n_chapters": n_chapters,
        "temperature": temp,
        "step_models": per_step[:3],
        "guidance": per_step[3:],
    }


def test_reuse_cell_copies_run_parameters_to_new_story_form(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    select_in_table = handler(app_with_finished_run(repo, workspace, jobs), "select_in_table")

    form = unpack_form(select_in_table(["run1"], select(0, 0)))
    assert form["selected"] == gr.update()  # reusing doesn't change the Workspace selection
    assert form["tabs"].selected == "new"
    assert (form["planner"], form["writer"]) == ("run/model", "run/model")
    # its own copy of its genre, as the form's genre
    assert form["story_genre"] == StoryGenre(NOIR.id, "Noir", "Noir", tuple(NOIR.guidance.items()))
    assert form["genre"].value == STORY_GENRE
    assert ("Noir (from the story)", STORY_GENRE) in form["genre"].choices
    assert form["background"] == "Part one ended in fire."
    assert form["prompt"] == "My own premise."
    assert (form["n_chapters"], form["temperature"]) == (4, 1.1)
    # brainstorm, plan, chapters: plan used its config default, so it shows "(default)"
    assert form["step_models"] == ["ui/override", "(default)", "ui/chapters"]
    # guidance comes from what the run used (here, Noir's)
    assert form["guidance"] == NOIR_GUIDANCE


def test_reuse_carries_the_storys_genre_over_not_the_genres_tabs(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = app_with_finished_run(repo, workspace, jobs)
    # its genre renamed and given other guidance
    repo.save_genre(dataclasses.replace(NOIR, name="Neo-noir", guidance={"plan": "Be bleak."}))
    values = handler(app, "select_in_table")(["run1"], select(0, 0))
    form = unpack_form(values)
    assert form["guidance"] == NOIR_GUIDANCE

    # a new story from it gets its genre's id and name, as the story has them
    gen = workspace.config.run_defaults
    new_story = [*values[2:]]  # the form's fields
    new_story[2] = form["genre"].value
    _tabs, run_id, _ = handler(app, "start_run")(*new_story)
    jobs.wait(run_id, timeout=10)
    run = repo.get_run(run_id)
    assert run is not None
    assert (run.genre_id, run.genre_name) == (NOIR.id, "Noir")
    assert run.genre_guidance == NOIR.guidance
    assert run.settings.n_chapters == 4 != gen.n_chapters  # the reused story's


def test_reuse_carries_over_a_story_from_before_genre_ids(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = app_with_finished_run(repo, workspace, jobs)
    with sqlite3.connect(repo.path) as conn:
        conn.execute("UPDATE runs SET genre_id = NULL")
    form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 0)))
    assert form["story_genre"] == StoryGenre(None, "Noir", "Noir", tuple(NOIR.guidance.items()))
    assert form["genre"].value == STORY_GENRE


def test_changing_to_and_from_the_storys_genre(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    change_genre = handler(build_app(workspace, repo, jobs), "change_genre")
    carried = StoryGenre(None, "Old noir", "noir", (("plan", "Be bleak."),))
    story_guidance = ["", "Be bleak.", "", "", ""]
    # to Noir: the story's guidance was untouched, so it's swapped; its background is kept
    *shown, filled = change_genre(NOIR.id, carried, None, "My world.", *story_guidance)
    assert shown == [gr.update(), *NOIR_GUIDANCE]
    # and back: its guidance again, the background left alone
    *shown, filled = change_genre(STORY_GENRE, carried, filled, NOIR_BACKGROUND, *NOIR_GUIDANCE)
    assert shown == [gr.update(), *story_guidance]
    assert filled == (NOIR_BACKGROUND, *story_guidance)


def write_chapters(repo: Repository, count: int, run_id: str = "run1") -> None:
    chapters = [r for r in repo.get_steps(run_id) if r.step.kind == "chapter"]
    for record in chapters[:count]:
        text = f"Text of chapter {record.step.chapter_number}."
        repo.promote_step(run_id, record.step.index, output=text)


def test_sequel_cell_starts_from_synopsis_and_author_notes(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = app_with_finished_run(repo, workspace, jobs)
    write_chapters(repo, 1)  # only written chapters count
    table = handler(app, "force_render")(None)[1]
    assert table["data"][0][1] == "➕ Sequel"

    form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 1)))
    assert form["tabs"].selected == "new"
    assert (form["writer"], form["genre"].value, form["prompt"]) == ("run/model", STORY_GENRE, "")
    assert form["story_genre"] == StoryGenre(NOIR.id, "Noir", "Noir", tuple(NOIR.guidance.items()))
    assert form["background"] == (
        'This story is a sequel to "The Last Witness". '
        "The previous story's author's notes and synopsis follow.\n\n"
        "## Author's notes\n\nRain and regret.\n\n"
        "## Synopsis\n\nShe names the killer."
    )
    # the rest is reused as is
    assert form["step_models"] == ["ui/override", "(default)", "ui/chapters"]
    assert form["guidance"] == NOIR_GUIDANCE
    # with the story itself as the previous story, for the planning steps only by default
    previous = form["previous_story"]
    assert previous == PreviousStory("The Last Witness", ("Text of chapter 1.",), run_id="run1")
    assert form["writer_sees_all"] is False
    hash(previous)  # Gradio hashes it, held in a gr.State
    box, note = handler(app, "show_sequel")(previous)
    assert box.visible
    assert note.startswith('**Sequel to "The Last Witness"**: the planning steps read its full')


def test_sequel_carries_the_outputs_of_sequel_context_steps(tmp_path: Path, repo: Repository):
    config = MINIMAL_CONFIG + "sequel:\n  context_steps: [plan]\n"
    workspace = load_workspace(write_workspace(tmp_path, config=config))
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    try:
        app = app_with_finished_run(repo, workspace, jobs)
        repo.promote_step("run1", 2, output="The plan as accepted.")
        write_chapters(repo, 1)
        form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 1)))
        previous = form["previous_story"]
        assert previous.planning == (("Plan", "The plan as accepted."),)
        hash(previous)
        _box, note = handler(app, "show_sequel")(previous)
        assert "read its full text and Plan (1 chapters" in note
    finally:
        jobs.shutdown()


def test_generating_a_sequel_keeps_its_previous_story(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    app = app_with_finished_run(repo, workspace, jobs)
    write_chapters(repo, 4)
    values = handler(app, "select_in_table")(["run1"], select(0, 1))[2:]
    values[2] = values[2].value  # the genre: the story's
    values[5] = "What came next."  # the story prompt
    values[15] = True  # writer sees all
    _tabs, run_id, _ = handler(app, "start_run")(*values)
    jobs.wait(run_id, timeout=10)

    sequel = repo.get_run(run_id)
    assert sequel is not None and sequel.previous_story is not None
    assert (sequel.previous_story.title, sequel.previous_story.writer_sees_all) == (
        "The Last Witness",
        True,
    )
    assert (sequel.custom_title, sequel.title) == ("The Last Witness (sequel)", None)
    summary = handler(app, "force_render")(run_id)[-2]
    assert '*Sequel to "The Last Witness": its full text (4 chapters) went to the planning ' in (
        summary
    )

    # reusing the sequel keeps its previous story; reusing a plain story has none
    newest_first = [r.id for r in repo.list_runs()]
    form = unpack_form(
        handler(app, "select_in_table")(newest_first, select(newest_first.index(run_id), 0))
    )
    assert form["previous_story"] == sequel.previous_story
    assert form["writer_sees_all"] is True
    form = unpack_form(
        handler(app, "select_in_table")(newest_first, select(newest_first.index("run1"), 0))
    )
    assert form["previous_story"] is None
    assert handler(app, "not_a_sequel")() is None
    box, note = handler(app, "show_sequel")(None)
    assert (box.visible, note) == (False, "")


def test_sequel_cell_needs_a_synopsis_or_author_notes(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    assert handler(app, "force_render")(None)[1]["data"][0][1] == ""

    with pytest.warns(UserWarning, match="no synopsis or author's notes"):
        values = handler(app, "select_in_table")(["run1"], select(0, 1))
    assert all(value == gr.update() for value in values)


def test_clicking_other_cells_selects_the_run(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    select_in_table = handler(build_app(workspace, repo, jobs), "select_in_table")
    selected, tabs, *form = select_in_table(["run1"], select(0, 2))
    assert selected == "run1"
    assert tabs == gr.update()
    assert all(value == gr.update() for value in form)


def test_workspace_shows_title_and_teaser(
    repo: Repository, title_workspace: Workspace, jobs: JobManager
):
    create_run(repo, title_workspace)
    repo.set_finalise(
        "run1",
        Finalise(
            title="The Last Witness",
            teaser="She solved every case but her own.",
            synopsis="S.",
            author_notes="N.",
        ),
    )
    render = handler(build_app(title_workspace, repo, jobs), "force_render")
    _fingerprint, table, _ids, _detail, header, *_ = render("run1")

    assert table["headers"][5] == "Title"
    assert table["data"][0][5] == "The Last Witness"
    assert header.startswith("## The Last Witness\n\n> She solved every case but her own.\n")


def complete_button(app: gr.Blocks, run_id: str = "run1") -> gr.Button:
    return handler(app, "force_render")(run_id)[5]


class TestContinue:
    def test_hidden_for_active_and_finished_runs(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        repo.set_status("run1", "running")
        assert not complete_button(app).visible
        finish_run(repo)
        assert not complete_button(app).visible

    def test_finishes_a_cancelled_run(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        repo.set_status("run1", "cancelled")
        app = build_app(workspace, repo, jobs)
        button = complete_button(app)
        assert (button.visible, button.value) == (True, "Continue")

        handler(app, "continue_run")("run1")
        jobs.wait("run1", timeout=10)
        run = repo.get_run("run1")
        assert run is not None and (run.status, run.steps_done) == ("completed", 5)

    def test_adds_finalise_to_an_old_run_so_it_can_have_a_sequel(
        self, repo: Repository, workspace: Workspace, title_workspace: Workspace
    ):
        create_run(repo, workspace)  # before the pipeline had a title step
        finish_run(repo)
        jobs = JobManager(repo, title_llm(), max_concurrent=1)
        try:
            app = build_app(title_workspace, repo, jobs)
            button = complete_button(app)
            assert (button.visible, button.value) == (True, "Continue (+ Title)")

            handler(app, "continue_run")("run1")
            jobs.wait("run1", timeout=10)
        finally:
            jobs.shutdown()
        run = repo.get_run("run1")
        assert run is not None
        assert (run.status, run.steps_total, run.title) == ("completed", 6, "The Last Witness")
        _fingerprint, table, *_rest = handler(app, "force_render")("run1")
        assert table["data"][0][1] == "➕ Sequel"
        assert not complete_button(app).visible

    def test_redoes_an_old_format_title(
        self, repo: Repository, title_workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, title_workspace)
        finish_run(repo)
        button = complete_button(build_app(title_workspace, repo, jobs))
        assert (button.visible, button.value) == (True, "Continue (redo Title)")


class TestResolveTheme:
    @pytest.mark.parametrize("name", [None, "", "  "])
    def test_unset_means_gradio_default(self, name: str | None):
        assert resolve_theme(name) is None

    @pytest.mark.parametrize(("name", "cls"), [("soft", gr_themes.Soft), ("Neon", gr_themes.Neon)])
    def test_builtin_names_any_case(self, name: str, cls: type[gr_themes.Base]):
        assert type(resolve_theme(name)) is cls

    def test_hub_theme_passed_through(self):
        assert resolve_theme("gstaff/xkcd") == "gstaff/xkcd"

    def test_unknown_name_rejected(self):
        with pytest.raises(ValueError, match="Unknown theme 'sofft'"):
            resolve_theme("sofft")


def test_escaped_slot_gets_no_guidance_box(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "plan": "Make the plan. Literal: {{genre_guidance}}"}
    workspace = load_workspace(write_workspace(tmp_path, prompts=prompts))
    assert "plan" not in dict(_guidance_slots(workspace))
    assert "brainstorm" in dict(_guidance_slots(workspace))


def test_generate_with_interactive_mode_and_editor(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    start_run = handler(build_app(workspace, repo, jobs), "start_run")
    gen = workspace.config.run_defaults
    ids: list[str] = []
    for editor_choice in ("(default)", "ed/model"):
        _tabs, run_id, _ = start_run(
            "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
            gen.temperature, gen.min_p, gen.max_tokens, "interactive", True, editor_choice,
            None, False,
            *["(default)"] * 3, None, *["(default)"] * 3, *NOIR_GUIDANCE,
        )  # fmt: skip
        jobs.wait(run_id, timeout=10)
        ids.append(run_id)

    runs = [repo.get_run(run_id) for run_id in ids]
    assert [(r.mode, r.editor.model_id) for r in runs if r and r.editor] == [
        ("interactive", "run/model"),  # (default): the writer model
        ("interactive", "ed/model"),
    ]
    assert all(r and r.status == "awaiting_review" for r in runs)

    # reusing a run brings its mode and editor back
    select_in_table = handler(build_app(workspace, repo, jobs), "select_in_table")
    newest_first = [r.id for r in repo.list_runs()]
    form = unpack_form(select_in_table(newest_first, select(newest_first.index(ids[1]), 0)))
    assert (form["mode"], form["use_editor"], form["editor_model"]) == (
        "interactive",
        True,
        "ed/model",
    )
    form = unpack_form(select_in_table(newest_first, select(newest_first.index(ids[0]), 0)))
    assert form["editor_model"] == "(default)"


def test_generate_with_reasoning_efforts(repo: Repository, workspace: Workspace, jobs: JobManager):
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, gen.max_tokens, "interactive", True, "ed/model",
        None, False, "high", "(default)", "none", 3000, *["(default)"] * 3, *NOIR_GUIDANCE,
    )  # fmt: skip
    jobs.wait(run_id, timeout=10)

    run = repo.get_run(run_id)
    assert run is not None and run.editor is not None
    assert (run.settings.planner_reasoning, run.settings.writer_reasoning) == ("high", None)
    assert run.editor.settings.reasoning == "none"
    assert run.editor.settings.max_tokens == 3000  # its own, not the story's
    assert {(r.step.kind, r.step.settings.reasoning) for r in repo.get_steps(run_id)} == {
        ("prompt", "high"),
        ("chapter", None),
    }
    _fingerprint, _table, _ids, _detail, header, *_ = handler(app, "force_render")(run_id)
    assert "reasoning high / (default) · editor ed/model" in header
    # reusing the run brings them back
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["reasoning"] == ("high", "(default)", "none")
    assert form["editor_max_tokens"] == 3000

    with pytest.raises(gr.Error, match="Unknown reasoning effort"):
        handler(app, "start_run")(
            "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
            gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
            None, False, "extreme", "(default)", "(default)", None, *["(default)"] * 3,
            *NOIR_GUIDANCE,
        )  # fmt: skip


def test_a_model_takes_only_its_reasoning_efforts(repo: Repository, tmp_path: Path):
    config = MINIMAL_CONFIG.replace("  test/other:\n", "  test/other:\n    efforts: [none, low]\n")
    workspace = load_workspace(write_workspace(tmp_path, config=config))
    jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
    app = build_app(workspace, repo, jobs)
    try:
        gen = workspace.config.run_defaults
        # the plan is written by test/other
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            handler(app, "start_run")(
                "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
                gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
                None, False, "high", "(default)", "(default)", None, *["(default)"] * 3,
                *NOIR_GUIDANCE,
            )  # fmt: skip
        assert repo.list_runs() == []

        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm, on run/model, in review
        save = handler(app, "save_settings")
        save("run1", REVIEWING, None, None, None, None, None, "high")
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            handler(app, "regenerate")("run1", "test/other")
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            save("run1", REVIEWING, "test/other", None, None, None, None, None)
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            save("run1", "plan", None, None, None, None, None, "high")
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            handler(app, "run_editor_pass")("run1", "test/other", "high")
        assert repo.get_rounds("run1") == []
        steps = repo.get_steps("run1")
        assert [r.step.model_id for r in steps[:2]] == ["run/model", "test/other"]
        assert steps[1].step.settings.reasoning is None
        save("run1", "plan", None, None, None, None, None, "none")
        assert repo.get_steps("run1")[1].step.settings.reasoning == "none"
    finally:
        jobs.shutdown()


def review_view(app: gr.Blocks, run_id: str = "run1") -> dict[str, Any]:
    """The review panel's parts of a forced render."""
    values = handler(app, "force_render")(run_id)
    header, continue_btn, *_rest = values[4:]
    panel, review_header, chat, send, accept, accept_finish, cancel, regenerate = values[9:17]
    settings_panel, settings_steps, settings_btn = values[17:20]
    rework_step, review_again, fork, revisions = values[20:24]
    return {
        "header": header,
        "continue": continue_btn,
        "panel": panel,
        "review_header": review_header,
        "chat": chat,
        "buttons": (send, accept, accept_finish, cancel, regenerate),
        "settings": (settings_panel, settings_steps["choices"], settings_btn),
        "rework": (rework_step["choices"], review_again, fork),
        "revisions": revisions,
        "steps": values[-1],
    }


def editor_view(values: list[Any]) -> dict[str, Any]:
    """The review panel's editor parts of a render."""
    key, ticked, redo, apply, reject, group, note, run_editor = values[42:50]
    return {
        "key": key,
        "ticked": ticked,
        "redo": redo,
        "apply": apply,
        "reject": reject,
        "group": group,
        "note": note,
        "run_editor": run_editor,
    }


# Step settings' model and settings, empty: each step keeps its own
KEEP = (None,) * 9  # with the editor's model, reasoning and max tokens


class TestReview:
    def test_interactive_run_waits_with_the_review_panel(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        view = review_view(build_app(workspace, repo, jobs))

        assert view["panel"].visible
        assert "💬 Waiting for your review: *Brainstorm*" in view["header"]
        assert view["header"].count("<small>interactive · ") == 1
        assert not view["continue"].visible  # Accept carries the run on, not Continue
        assert view["review_header"].startswith("### Reviewing *Brainstorm*")
        assert [m["role"] for m in view["chat"]] == ["assistant"]
        assert all(button.interactive for button in view["buttons"])
        status, attempts, *_tokens_and_seconds, versions, notes = view["steps"]["data"][0][3:]
        assert (status, attempts, versions, notes) == ("review", 1, "writer", "")
        assert view["steps"]["headers"][5:8] == ["In tokens", "Cached", "Out tokens"]

    def test_feedback_then_accept_then_finish(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)

        with pytest.raises(gr.Error, match="Write some feedback first"):
            handler(app, "send_feedback")("run1", "  ")
        assert handler(app, "send_feedback")("run1", " Darker. ") == ""
        jobs.wait("run1", timeout=10)
        view = review_view(app)
        assert [(m["role"], m["content"]) for m in view["chat"]][1:] == [
            ("user", "Darker."),
            ("assistant", "[run/model] Revise it: Darker."),
        ]
        assert "### 2. Revision on feedback" in view["revisions"]
        assert view["steps"]["data"][0][-2] == "writer → 1 feedback"

        handler(app, "accept_review")("run1")
        jobs.wait("run1", timeout=10)
        steps = repo.get_steps("run1")
        assert (steps[0].output, steps[1].status) == ("[run/model] Revise it: Darker.", "review")

        handler(app, "accept_finish")("run1")
        jobs.wait("run1", timeout=10)
        run = repo.get_run("run1")
        assert run is not None
        assert (run.status, run.mode, run.steps_done) == ("completed", "one-shot", 5)
        assert not review_view(app)["panel"].visible
        with pytest.raises(gr.Error, match="isn't waiting for review"):
            handler(app, "accept_review")("run1")

    def test_run_editor_without_the_storys_editor_tells_it_the_context_name(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        repo.create_run(
            NewRun(
                id="run1",
                planner_model="run/model",
                writer_model="run/model",
                genre_name="Noir",
                genre_context_name="hardboiled noir",
                genre_guidance={},
                story_prompt="A prompt.",
                settings=workspace.config.run_defaults,
                mode="interactive",
            ),
            make_steps(workspace),
        )
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        for _ in range(2):  # brainstorm and plan
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
        handler(app, "run_review_editor")("run1")
        jobs.wait("run1", timeout=10)
        editor = repo.get_steps("run1")[2].versions[-1].editor
        assert editor is not None and editor.instructions == "Edit this hardboiled noir chapter."

    def test_accept_has_the_editor_propose_edits_to_decide_on(
        self, repo: Repository, workspace: Workspace
    ):
        def edits(_message: str) -> Edits:
            return [
                {"find": "Write", "replace": "Wrote", "reason": "Tense."},
                {"find": "chapter", "replace": "CHAPTER", "reason": "Loud."},
            ]

        llm = FakeLLM(edits=edits)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            for _ in range(2):  # brainstorm and plan: no editor
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)
            assert not llm.editor_calls  # nor on chapter 1's draft
            view = editor_view(handler(app, "force_render")("run1"))
            assert view["group"].visible and not view["apply"].visible
            assert view["note"].startswith("Editor: ed/model, reasoning")

            # another editor model for this chapter (Step settings), then Accept
            save = handler(app, "save_settings")
            save("run1", REVIEWING, *KEEP[:6], "other/ed", None)
            assert "Editor: other/ed" in editor_view(handler(app, "force_render")("run1"))["note"]
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            values = handler(app, "force_render")("run1")
            view = editor_view(values)
            assert (view["key"], view["ticked"]) == ("run1:3:2", [1, 2])
            assert view["apply"].visible and view["apply"].value == "Apply ticked & accept"
            assert not values[13].interactive  # Accept waits for the decision
            assert "The editor's edits to *Chapter 1*" in values[10]
            assert [model for model, _ in llm.editor_calls] == ["other/ed"]

            with pytest.raises(gr.Error, match="decided since"):  # e.g. from a stale tab
                handler(app, "apply_review_edits")("run1", "run1:3:1", [2])
            handler(app, "apply_review_edits")("run1", "run1:3:2", [2])
            jobs.wait("run1", timeout=10)
            chapter1, chapter2 = repo.get_steps("run1")[2:4]
            assert (chapter1.status, chapter1.output) == ("done", "[run/model] Write CHAPTER 1.")
            proposals = chapter1.versions[-1].proposals
            assert [p.status for p in proposals or []] == ["rejected", "applied"]
            assert chapter2.status == "review"

            # the next chapter starts from the story's editor; Run editor, then Reject all
            view = editor_view(handler(app, "force_render")("run1"))
            assert view["note"].startswith("Editor: ed/model")
            handler(app, "run_review_editor")("run1")
            jobs.wait("run1", timeout=10)
            key = editor_view(handler(app, "force_render")("run1"))["key"]
            handler(app, "reject_review_edits")("run1", key)
            chapter2 = repo.get_steps("run1")[3]
            assert chapter2.status == "review"  # not asked to accept
            assert chapter2.versions[-1].output == "[run/model] Write chapter 2."
            chat = review_view(app)["chat"]
            assert chat[-2]["metadata"]["title"] == "Editor (ed/model): 0 of 2 edits applied"

            # Run editor's own choices are for that pass only, and reset
            reset = handler(app, "run_review_editor")("run1", " pass/ed ", "high", 2500)
            assert reset == (None, None, None)
            jobs.wait("run1", timeout=10)
            chapter2 = repo.get_steps("run1")[3]
            pending = chapter2.pending_edits
            assert pending is not None and pending.editor is not None
            assert (
                pending.editor.model_id,
                pending.editor.settings.reasoning,
                pending.editor.settings.max_tokens,
            ) == ("pass/ed", "high", 2500)
            assert llm.editor_calls[-1][0] == "pass/ed"
            assert chapter2.editor is None  # the chapter's stays the story's
            view = editor_view(handler(app, "force_render")("run1"))
            assert view["note"].startswith("Editor: ed/model")
            handler(app, "reject_review_edits")("run1", view["key"])

            # Accept doesn't run it again over its own version
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            assert len(llm.editor_calls) == 3
            assert repo.get_steps("run1")[3].status == "done"
        finally:
            jobs.shutdown()

    def test_ask_the_editor_again_for_some_of_its_edits(
        self, repo: Repository, workspace: Workspace
    ):
        def edits(message: str) -> Edits:
            if REDO_ONLY in message:
                return [{"find": "chapter", "replace": "Chapter", "reason": "Quieter."}]
            return [
                {"find": "Write", "replace": "Wrote", "reason": "Tense."},
                {"find": "chapter", "replace": "CHAPTER", "reason": "Loud."},
            ]

        llm = FakeLLM(edits=edits)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            for _ in range(3):  # brainstorm, plan, then chapter 1: the editor proposes
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)
            view = editor_view(handler(app, "force_render")("run1"))
            assert (view["key"], view["ticked"], view["redo"]) == ("run1:3:2", [1, 2], {})

            handler(app, "apply_review_edits")("run1", "run1:3:2", [1, 2], {2: " Too loud. "})
            jobs.wait("run1", timeout=10)
            chapter1 = repo.get_steps("run1")[2]
            assert chapter1.status == "review"  # accepting waits for the edit asked again
            asked, again = chapter1.versions[-2:]
            assert [(p.status, p.comment) for p in asked.proposals or []] == [
                ("applied", None),
                ("redo", "Too loud."),
            ]
            assert asked.output == "[run/model] Wrote chapter 1."
            assert again.feedback is not None and again.feedback.endswith(
                "### 1. Chapter 1: Loud.\n\nMy comment: Too loud.\n\n"
                "Passage:\n> chapter\n\nProposed:\n> CHAPTER"
            )
            # the same editor, on the text with the ticked edit applied, asked for these only
            model_id, messages = llm.editor_calls[-1]
            assert model_id == "ed/model"
            assert user_prompts(messages)[-1].endswith(
                "# Chapter 1: edit this chapter\n\n[run/model] Wrote chapter 1."
                f"\n\n# Edits to redo\n\n{again.feedback}\n\n{REDO_ONLY}"
            )
            view = editor_view(handler(app, "force_render")("run1"))
            assert (view["key"], view["ticked"], view["redo"]) == ("run1:3:3", [1], {})
            assert view["apply"].value == "Apply ticked & accept"
            chat = review_view(app)["chat"]
            assert (chat[-2]["role"], chat[-2]["content"]) == ("user", again.feedback)

            handler(app, "apply_review_edits")("run1", "run1:3:3", [1])
            jobs.wait("run1", timeout=10)
            chapter1 = repo.get_steps("run1")[2]
            assert (chapter1.status, chapter1.output) == ("done", "[run/model] Wrote Chapter 1.")
        finally:
            jobs.shutdown()

    def test_accept_during_feedback_is_rejected(
        self,
        repo: Repository,
        workspace: Workspace,
        jobs: JobManager,
        monkeypatch: pytest.MonkeyPatch,
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        # hold send_feedback after its check, while accept is clicked
        checked, release = threading.Event(), threading.Event()
        add_feedback = repo.add_feedback

        def slow_add_feedback(*args: Any, **kwargs: Any) -> None:
            checked.set()
            assert release.wait(timeout=10)
            add_feedback(*args, **kwargs)

        monkeypatch.setattr(repo, "add_feedback", slow_add_feedback)
        errors: list[gr.Error] = []

        def accept() -> None:
            try:
                handler(app, "accept_review")("run1")
            except gr.Error as e:
                errors.append(e)

        feedback = threading.Thread(target=handler(app, "send_feedback"), args=("run1", "Darker."))
        feedback.start()
        assert checked.wait(timeout=10)
        accepting = threading.Thread(target=accept)
        accepting.start()
        accepting.join(timeout=0.2)  # without the lock, it would promote the step here
        release.set()
        feedback.join(timeout=10)
        accepting.join(timeout=10)
        jobs.wait("run1", timeout=10)

        assert [e.message for e in errors] == ["This run isn't waiting for review"]
        step = repo.get_steps("run1")[0]
        assert (step.status, step.versions[-1].output) == (
            "review",
            "[run/model] Revise it: Darker.",
        )

    def test_regenerate_with_another_model(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        handler(app, "send_feedback")("run1", "Darker.")
        jobs.wait("run1", timeout=10)

        model = next(iter(workspace.config.models))
        assert handler(app, "regenerate")("run1", f" {model} ") == "(same model)"
        jobs.wait("run1", timeout=10)
        view = review_view(app)
        brainstorm = repo.get_steps("run1")[0]
        assert (brainstorm.status, brainstorm.step.model_id) == ("review", model)
        assert brainstorm.step.settings.extras == workspace.config.models[model]
        assert [(m["role"], m["content"]) for m in view["chat"]][3:] == [
            ("user", f"*Write it again with {model}*"),
            ("assistant", f"[{model}] {brainstorm.step.prompt}"),
        ]
        assert f"(on {model} or another model)" in view["review_header"]
        assert all(button.interactive for button in view["buttons"])
        assert view["steps"]["data"][0][2] == model

        # the same model again, by default
        handler(app, "regenerate")("run1", "(same model)")
        jobs.wait("run1", timeout=10)
        brainstorm = repo.get_steps("run1")[0]
        assert [v.model_id for v in brainstorm.versions][-1] == model
        assert len(brainstorm.versions) == 4

        handler(app, "accept_finish")("run1")
        jobs.wait("run1", timeout=10)
        with pytest.raises(gr.Error, match="isn't waiting for review"):
            handler(app, "regenerate")("run1", None)

    def test_restore_brings_a_version_back_with_its_feedback_and_model(self, repo: Repository):
        workspace = load_workspace(write_workspace(repo.path.parent / "ws"))
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive")
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)  # brainstorm v1, on run/model
            app = build_app(workspace, repo, jobs)
            restore = handler(app, "restore_version")
            with pytest.raises(gr.Error, match="no earlier version"):
                restore("run1", None)
            handler(app, "send_feedback")("run1", "Darker.")  # v2
            jobs.wait("run1", timeout=10)
            handler(app, "regenerate")("run1", "test/other")  # v3
            jobs.wait("run1", timeout=10)
            values = handler(app, "force_render")("run1")
            assert values[50]["choices"] == [
                ("v2 · Revision on feedback (run/model)", 2),
                ("v1 · Writer's draft (run/model)", 1),
            ]
            assert values[51].interactive

            # empty: the one before, back on the model that revised it
            assert restore("run1", None) is None
            brainstorm = repo.get_steps("run1")[0]
            revised = brainstorm.versions[1].output
            assert (brainstorm.versions[-1].output, brainstorm.versions[-1].restored_from) == (
                revised,
                2,
            )
            assert (brainstorm.step.model_id, brainstorm.step.settings.extras) == ("run/model", {})
            assert review_view(app)["chat"][-1]["metadata"]["title"] == (
                "Restored version 2 (run/model)"
            )
            # its feedback is the context the next round builds on
            handler(app, "send_feedback")("run1", "Shorter.")  # v5
            jobs.wait("run1", timeout=10)
            model, messages = llm.calls[-1]
            assert model == "run/model"
            assert sum("Darker." in p for p in user_prompts(messages)) == 1

            # the first draft: the feedback since is dropped
            restore("run1", 1)
            with pytest.raises(gr.Error, match="latest version already"):
                restore("run1", 6)
            handler(app, "send_feedback")("run1", "Longer.")  # v7
            jobs.wait("run1", timeout=10)
            prompts = user_prompts(llm.calls[-1][1])
            assert not any("Darker." in p or "Shorter." in p for p in prompts)

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)  # the plan, which recalls only the feedback kept
            note = "\n".join(user_prompts(llm.calls[-1][1]))
            assert "Longer." in note and "Darker." not in note
            with pytest.raises(gr.Error, match="no earlier version"):  # the plan's first draft
                restore("run1", None)
        finally:
            jobs.shutdown()

    def test_a_restored_editor_version_isnt_edited_again_on_accept(self, repo: Repository):
        workspace = load_workspace(write_workspace(repo.path.parent / "ws"))
        llm = FakeLLM(edits=lambda _m: [{"find": "chapter", "replace": "CHAPTER", "reason": "R."}])
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            for _ in range(2):  # brainstorm and plan
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)
            handler(app, "run_review_editor")("run1")
            jobs.wait("run1", timeout=10)
            key = editor_view(handler(app, "force_render")("run1"))["key"]
            handler(app, "apply_review_edits")("run1", key, [1])  # v2, the editor's
            handler(app, "send_feedback")("run1", "Darker.")  # v3
            jobs.wait("run1", timeout=10)

            handler(app, "restore_version")("run1", 2)
            chapter1 = repo.get_steps("run1")[2]
            assert chapter1.step.model_id == "run/model"  # the writer's, not the editor's
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            chapter1 = repo.get_steps("run1")[2]
            assert len(llm.editor_calls) == 1
            assert (chapter1.status, chapter1.output) == ("done", chapter1.versions[1].output)
        finally:
            jobs.shutdown()

    def test_settings_for_the_step_in_review_then_regenerate(
        self, repo: Repository, tmp_path: Path
    ):
        chapter_first = "Write chapter 1 in {words_per_chapter} words.\n\n{genre_guidance}"
        prompts = {**MINIMAL_PROMPTS, "chapter_first": chapter_first}
        config_path = write_workspace(tmp_path, config=CAPPED_CONFIG, prompts=prompts)
        workspace = load_workspace(config_path)
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive")
            app = build_app(workspace, repo, jobs)
            save, describe = handler(app, "save_settings"), settings_note(app)
            regenerate = handler(app, "regenerate")
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            with pytest.raises(gr.Error, match="The word count is for chapters"):
                save("run1", REVIEWING, None, 1500, None, None, None)
            with pytest.raises(gr.Error, match="Choose a model or a setting"):
                save("run1", REVIEWING, " ", *KEEP[1:])
            for _ in range(2):  # brainstorm and plan
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)
            assert describe("run1", REVIEWING) == (
                "*Chapter 1* now: run/model · ~1000 words · temperature 0.7 · min_p 0.1 · "
                "max_tokens 8000 · reasoning model default"
            )
            with pytest.raises(gr.Error, match="Invalid settings"):
                save("run1", REVIEWING, None, None, None, 2, None)  # min_p above 1

            # saved without writing anything: Regenerate writes it with them
            calls = len(llm.calls)
            *cleared, note = save("run1", REVIEWING, None, 1500, 0.3, None, 3000)
            assert (tuple(cleared), note) == (KEEP, describe("run1", REVIEWING))
            assert "~1500 words · temperature 0.3" in note
            chapter1 = repo.get_steps("run1")[2]
            assert (chapter1.status, len(llm.calls)) == ("review", calls)
            assert chapter1.step.prompt == "Write chapter 1 in 1500 words."
            settings = chapter1.step.settings
            assert (settings.words_per_chapter, settings.temperature, settings.max_tokens) == (
                1500, 0.3, 3000
            )  # fmt: skip
            assert settings.min_p == 0.1  # left empty, so kept
            regenerate("run1", None)
            jobs.wait("run1", timeout=10)
            assert last_prompt(llm.calls[-1][1]) == "Write chapter 1 in 1500 words."

            save("run1", REVIEWING, None, 800, None, None, None)
            # max_tokens left empty: from the word count, the story's 8000 at least
            assert repo.get_steps("run1")[2].step.settings.max_tokens == 8000
            save("run1", REVIEWING, None, 4000, None, None, None)
            assert repo.get_steps("run1")[2].step.settings.max_tokens == 20000
            save("run1", REVIEWING, None, None, None, None, 0)  # 0: no limit
            assert repo.get_steps("run1")[2].step.settings.max_tokens is None
            assert "max_tokens unlimited" in describe("run1", REVIEWING)

            # not from a prompt file edited since: the edit would come with it
            workspace.prompts["chapter_first"] = "Write chapter 1, {words_per_chapter} words."
            with pytest.raises(gr.Error, match=r"prompts/chapter_first.md has changed"):
                save("run1", REVIEWING, None, 1200, None, None, None)
            save("run1", REVIEWING, None, None, 0.5, None, None)  # other settings still change
            chapter1 = repo.get_steps("run1")[2]
            assert (chapter1.step.prompt, chapter1.step.settings.temperature) == (
                "Write chapter 1 in 4000 words.",
                0.5,
            )
        finally:
            jobs.shutdown()

    def test_reasoning_effort_in_step_settings(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm in review
        app = build_app(workspace, repo, jobs)
        save, describe = handler(app, "save_settings"), settings_note(app)

        *cleared, note = save("run1", REVIEWING, None, None, None, None, None, "high")
        assert tuple(cleared) == KEEP
        assert note.endswith("reasoning high")
        # kept on another model, whose own setting comes with it for when it's reset
        handler(app, "regenerate")("run1", "test/other")
        jobs.wait("run1", timeout=10)
        settings = repo.get_steps("run1")[0].step.settings
        assert (settings.reasoning, settings.extras) == (
            "high",
            {"openrouter_reasoning": {"effort": "low"}},
        )
        save("run1", REVIEWING, None, None, None, None, None, "(default)")
        assert repo.get_steps("run1")[0].step.settings.reasoning is None
        assert describe("run1", REVIEWING).endswith("reasoning low (config.yaml)")

        save("run1", ALL_AHEAD, None, None, None, None, None, "none")
        assert {r.step.settings.reasoning for r in repo.get_steps("run1")[1:]} == {"none"}

    def test_editor_settings_for_every_chapter_ahead_and_the_story(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm in review
        app = build_app(workspace, repo, jobs)
        save = handler(app, "save_settings")
        with pytest.raises(gr.Error, match="editor's settings are for chapters"):
            save("run1", REVIEWING, *KEEP[:6], "other/ed", None)
        # the editor's boxes show only for steps with chapters: else emptied
        choose = handler(app, "choose_settings_steps")
        for target, shown in ((None, False), (REVIEWING, False), (ALL_AHEAD, True)):
            _note, row, *boxes = choose("run1", target)
            assert row.visible is shown
            assert boxes == ([{"__type__": "update"}] * 3 if shown else [None] * 3)

        *_, note = save("run1", ALL_AHEAD, *KEEP[:6], "other/ed", "high", 4000)
        run = repo.get_run("run1")
        assert run is not None and run.editor is not None
        assert (
            run.editor.model_id,
            run.editor.settings.reasoning,
            run.editor.settings.max_tokens,
        ) == ("other/ed", "high", 4000)
        chapters = [r for r in repo.get_steps("run1") if r.step.kind == "chapter"]
        assert {(r.editor.model_id if r.editor else None) for r in chapters} == {"other/ed"}
        assert "editor other/ed (reasoning high, max_tokens 4000)" in note
        assert run.settings.max_tokens is None  # the story's own is separate

        # max tokens alone: 0 is no limit, kept by the other boxes left empty
        *_, note = save("run1", ALL_AHEAD, *KEEP[:8], 0)
        run = repo.get_run("run1")
        assert run is not None and run.editor is not None
        assert (run.editor.model_id, run.editor.settings.max_tokens) == ("other/ed", None)
        assert "editor other/ed (reasoning high, max_tokens unlimited)" in note
        # the writers' models and settings are as they were
        assert {r.step.model_id for r in chapters} == {"run/model"}

    def test_settings_for_every_step_ahead_and_the_story(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        handler(app := build_app(workspace, repo, jobs), "accept_review")("run1")
        jobs.wait("run1", timeout=10)  # brainstorm done, plan in review
        before = repo.get_steps("run1")

        handler(app, "save_settings")("run1", ALL_AHEAD, "test/other", 1200, None, None, 0)
        run = repo.get_run("run1")
        assert run is not None and run.settings.max_tokens is None  # the story's default
        assert run.settings.words_per_chapter == 1000  # each chapter's own
        steps = repo.get_steps("run1")
        assert steps[:2] == before[:2]  # written, or in review: unchanged
        for record in steps[2:]:
            assert (record.step.model_id, record.step.settings.max_tokens) == ("test/other", None)
            assert record.step.settings.extras == workspace.config.models["test/other"]
            assert record.step.settings.words_per_chapter == 1200
        note = settings_note(app)("run1", ALL_AHEAD)
        assert note == (
            "*Chapters 1–3* now: test/other · ~1200 words · temperature 0.7 · min_p 0.1 · "
            "max_tokens unlimited · reasoning low (config.yaml). The story's: temperature 0.7 · "
            "min_p 0.1 · "
            "max_tokens unlimited"
        )

    def test_settings_show_for_an_unfinished_run_with_steps_to_change(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        repo.promote_step("run1", 1, output="Ideas.")
        repo.set_status("run1", "interrupted")
        panel, choices, button = review_view(build_app(workspace, repo, jobs))["settings"]
        assert panel.visible and button.interactive
        assert [value for _label, value in choices] == [ALL_AHEAD, "plan", "chapters"]

        finish_run(repo)
        panel, choices, _button = review_view(build_app(workspace, repo, jobs))["settings"]
        assert not panel.visible and choices == []

    def test_choosing_another_run_clears_the_choices(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        clear = handler(build_app(workspace, repo, jobs), "clear_choices")
        # the steps for settings and to fork from, Regenerate's model, the settings and note
        assert clear() == (None, None, "(same model)", *KEEP, "", None, None, None, None)

    def test_cancel_puts_a_new_step_back_to_be_written_afresh(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        handler(app, "send_feedback")("run1", "Darker.")
        jobs.wait("run1", timeout=10)
        assert review_view(app)["buttons"][3].interactive  # Cancel

        handler(app, "cancel_review")("run1")
        run, brainstorm = repo.get_run("run1"), repo.get_steps("run1")[0]
        assert run is not None and run.status == "cancelled"
        assert (brainstorm.status, brainstorm.output, brainstorm.rewrite) == ("pending", None, True)
        assert len(brainstorm.versions) == 2  # its drafts, kept
        view = review_view(app)
        assert not view["panel"].visible and view["continue"].visible
        with pytest.raises(gr.Error, match="isn't waiting for review"):
            handler(app, "cancel_review")("run1")

        # Continue writes it afresh, not from the draft or its feedback
        handler(app, "continue_run")("run1")
        jobs.wait("run1", timeout=10)
        brainstorm = repo.get_steps("run1")[0]
        assert brainstorm.status == "review"
        assert [v.source for v in brainstorm.versions] == ["writer", "feedback", "writer"]

    def test_cancel_keeps_a_reopened_steps_accepted_text(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        accepted = repo.get_steps("run1")[1].output
        handler(app, "review_again")("run1", 2)  # Plan
        handler(app, "send_feedback")("run1", "Darker.")
        jobs.wait("run1", timeout=10)

        handler(app, "cancel_review")("run1")
        run, plan = repo.get_run("run1"), repo.get_steps("run1")[1]
        assert run is not None and run.status == "completed"  # every step written
        assert (plan.status, plan.output, plan.rewrite) == ("done", accepted, False)
        # the accepted text again, so the cancelled draft and feedback aren't its latest
        assert [v.source for v in plan.versions] == ["writer", "feedback", "restore"]
        assert plan.versions[-1].output == accepted

    def test_cancel_drops_feedback_whose_revision_left_the_text_as_it_was(
        self, repo: Repository, workspace: Workspace
    ):
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace)
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            accepted = repo.get_steps("run1")[1].output
            assert accepted is not None
            llm.reply = lambda model, prompt: accepted if prompt.startswith("Revise") else prompt
            handler(app, "review_again")("run1", 2)  # Plan
            handler(app, "send_feedback")("run1", "Darker.")
            jobs.wait("run1", timeout=10)
            assert repo.get_steps("run1")[1].versions[-1].output == accepted  # the same text

            handler(app, "cancel_review")("run1")
            plan = repo.get_steps("run1")[1]
            assert [v.source for v in plan.versions] == ["writer", "feedback", "restore"]
            later = build_history(repo.get_steps("run1"), 3)
            assert "Darker." not in str(later)  # not passed on to the steps after it
        finally:
            jobs.shutdown()

    def test_cancel_with_nothing_new_keeps_the_feedback_accepted_before(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        handler(app, "send_feedback")("run1", "Darker.")
        jobs.wait("run1", timeout=10)
        handler(app, "accept_finish")("run1")
        jobs.wait("run1", timeout=10)
        before = repo.get_steps("run1")[0].versions

        handler(app, "review_again")("run1", 1)  # Brainstorm
        handler(app, "cancel_review")("run1")
        brainstorm = repo.get_steps("run1")[0]
        assert (brainstorm.status, brainstorm.versions) == ("done", before)  # no restore
        assert "Darker." in str(build_history(repo.get_steps("run1"), 2))  # still passed on

    def test_review_panel_while_regenerating(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        brainstorm = repo.get_steps("run1")[0]
        repo.regenerate_step("run1", 1, model_id="new/model", settings=brainstorm.step.settings)
        repo.set_status("run1", "cancelled")  # stopped before it was written again
        view = review_view(build_app(workspace, repo, jobs))

        assert view["review_header"] == "### Writing *Brainstorm* again with new/model…"
        assert view["chat"][1:] == [
            {"role": "user", "content": "*Write it again with new/model*"},
            {"role": "assistant", "content": "*Writing…*"},
        ]
        assert not any(button.interactive for button in view["buttons"])
        assert view["continue"].visible  # which writes it

    def test_earlier_versions_are_folded_away_in_the_chat(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        repo.add_version("run1", 1, source="writer", model_id="run/model", output="Draft.")
        for version, (feedback, output) in enumerate(
            (("Darker.", "Darker draft."), ("Shorter.", "Short draft.")), 2
        ):
            repo.add_feedback("run1", 1, model_id="run/model", feedback=feedback, prompt=feedback)
            repo.fill_version("run1", 1, version, output=output)
        repo.add_feedback("run1", 1, model_id="run/model", feedback="Again.", prompt="Again.")
        repo.set_step_status("run1", 1, "review")
        repo.set_status("run1", "awaiting_review")
        chat = review_view(build_app(workspace, repo, jobs))["chat"]

        assert [(m["role"], m["content"], m.get("metadata")) for m in chat] == [
            ("assistant", "Draft.", {"title": "v1 · Writer's draft (run/model)", "status": "done"}),
            ("user", "Darker.", None),  # the feedback stays in view
            (
                "assistant",
                "Darker draft.",
                {"title": "v2 · Revision on feedback (run/model)", "status": "done"},
            ),
            ("user", "Shorter.", None),
            ("assistant", "Short draft.", None),  # the current version
            ("user", "Again.", None),
            ("assistant", "*Revising…*", None),  # being written: not folded
        ]

    def test_a_folded_version_keeps_its_edits_title_and_takes_its_label_for_its_text(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace, mode="interactive")
        edits = [StepEdit(find="one", replace="One", reason="Capitalise.")]
        repo.add_version("run1", 1, source="writer", model_id="run/model", output="Draft one.")
        repo.add_version(
            "run1", 1, source="editor", model_id="ed/model", output="Draft One.", edits=edits
        )
        repo.edit_step("run1", 1, output="My draft.")
        repo.add_feedback("run1", 1, model_id="run/model", feedback="More.", prompt="More.")
        repo.fill_version("run1", 1, 4, output="More draft.")
        repo.set_step_status("run1", 1, "review")
        repo.set_status("run1", "awaiting_review")
        chat = review_view(build_app(workspace, repo, jobs))["chat"]

        assert [m.get("metadata") for m in chat if m["role"] == "assistant"] == [
            {"title": "v1 · Writer's draft (run/model)", "status": "done"},
            {"title": "Editor (ed/model): 1 edits", "status": "done"},
            {"title": "v2 · Editor's edits (ed/model)", "status": "done"},
            {"title": "v3 · Your edit", "status": "done"},  # not its own "Your edit"
            None,  # the current version
        ]

    def test_editor_versions_in_the_chat(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        editor = make_editor(workspace)
        create_run(repo, workspace, mode="interactive", editor=editor)
        repo.promote_step("run1", 1, output="Ideas.")
        repo.promote_step("run1", 2, output="Plan.")
        edits = [StepEdit(find="one", replace="One", reason="Capitalise.")]
        repo.add_version("run1", 3, source="writer", model_id="run/model", output="Chapter one.")
        repo.add_version(
            "run1", 3, source="editor", model_id="ed/model", output="Chapter One.", edits=edits
        )
        repo.set_step_status("run1", 3, "review")
        repo.set_status("run1", "awaiting_review")
        view = review_view(build_app(workspace, repo, jobs))

        draft, edit_list, edited = view["chat"]
        # the draft is folded away; the current version's edits and text are open
        assert draft["metadata"] == {
            "title": "v1 · Writer's draft (run/model)",
            "status": "done",
        }
        assert edit_list["metadata"] == {"title": "Editor (ed/model): 1 edits"}
        assert edit_list["content"] == "1. Capitalise.\n   - ~~one~~\n   - One"
        assert edited["content"] == "Chapter One." and "metadata" not in edited
        assert view["steps"]["data"][2][-2] == "writer → editor (1 edits)"
        assert "editor ed/model" in view["header"]


class TestRework:
    def finished_app(
        self, repo: Repository, workspace: Workspace
    ) -> tuple[gr.Blocks, JobManager, FakeLLM]:
        llm = FakeLLM(reply=lambda m, p: TITLE_REPLY if p.startswith("Title it") else f"[{m}] {p}")
        jobs = JobManager(repo, llm, max_concurrent=1)
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        return build_app(workspace, repo, jobs), jobs, llm

    def test_fork_from_a_chapter_with_new_models_ahead(
        self, repo: Repository, title_workspace: Workspace
    ):
        app, jobs, llm = self.finished_app(repo, title_workspace)
        try:
            original = repo.get_steps("run1")
            _, review_again, fork_btn = review_view(app)["rework"]
            assert review_again.interactive and fork_btn.interactive
            with pytest.raises(gr.Error, match="Choose a step"):
                handler(app, "fork")("run1", None)

            fork_id = handler(app, "fork")("run1", 4)  # Chapter 2
            run = repo.get_run(fork_id)
            assert run is not None
            assert (run.status, run.mode, run.copied_from) == (
                "awaiting_review",
                "interactive",
                "run1",
            )
            assert run.title is None  # Finalise is to be written again
            # titled from the original's, which Finalise doesn't replace
            assert run.custom_title == "The Last Witness (fork)"
            assert run.started_at is None  # set when it carries on, after it was created
            steps = repo.get_steps(fork_id)
            assert steps[:3] == original[:3]
            assert (steps[3].status, steps[3].versions) == ("review", original[3].versions)
            for record in steps[4:]:
                assert (record.status, record.output, record.versions, record.attempts) == (
                    "pending", None, [], 0
                )  # fmt: skip
            assert repo.get_steps("run1") == original

            view = review_view(app, fork_id)
            assert view["review_header"].startswith("### Reviewing *Chapter 2*")
            assert all(button.interactive for button in view["buttons"])
            assert view["settings"][1] == [
                ("Every step not written yet, and the story's defaults", ALL_AHEAD),
                ("Chapter 2 (in review) · run/model", REVIEWING),
                ("Chapter 3 · run/model", "chapters"),
                ("Title · run/model", "title"),
            ]
            assert view["rework"][0] == [("Brainstorm", 1), ("Plan", 2), ("Chapter 1", 3)]

            with pytest.raises(gr.Error, match="Choose a model or a setting"):
                handler(app, "save_settings")(fork_id, "chapters", " ", *KEEP[1:])
            handler(app, "save_settings")(fork_id, "chapters", " test/other ", *KEEP[1:])
            chapter3 = repo.get_steps(fork_id)[4]
            assert chapter3.step.model_id == "test/other"
            assert chapter3.step.settings.extras == {"openrouter_reasoning": {"effort": "low"}}
            choices = review_view(app, fork_id)["settings"][1]
            assert ("Chapter 3 · test/other", "chapters") in choices

            handler(app, "accept_finish")(fork_id)
            jobs.wait(fork_id, timeout=10)
            run = repo.get_run(fork_id)
            assert run is not None and (run.status, run.title) == ("completed", "The Last Witness")
            assert run.started_at is not None and run.started_at >= run.created_at
            steps = repo.get_steps(fork_id)
            assert steps[3].output == original[3].output  # accepted as it was
            assert steps[4].output is not None and steps[4].output.startswith("[test/other]")
            # the new chapter 3 followed the fork's chapters
            model, messages = llm.calls[-2]
            assert model == "test/other"
            assert str(original[3].output) in str(messages)
        finally:
            jobs.shutdown()

    def test_review_a_chapter_again_in_place(self, repo: Repository, title_workspace: Workspace):
        app, jobs, llm = self.finished_app(repo, title_workspace)
        try:
            original = repo.get_steps("run1")
            with pytest.raises(gr.Error, match="Choose a step"):
                handler(app, "review_again")("run1", None)

            handler(app, "review_again")("run1", 4)  # Chapter 2
            run = repo.get_run("run1")
            assert run is not None
            assert (run.status, run.mode, run.finished_at) == ("awaiting_review", "one-shot", None)
            steps = repo.get_steps("run1")
            assert (steps[3].status, steps[3].output) == ("review", original[3].output)
            assert steps[4:] == original[4:]
            view = review_view(app)
            assert view["review_header"].startswith("### Reviewing *Chapter 2*")
            assert all(button.interactive for button in view["buttons"])
            assert view["chat"][-1]["content"] == original[3].output
            # one step in review at a time
            assert not view["rework"][1].interactive
            with pytest.raises(gr.Error, match="Accept the step in review first"):
                handler(app, "review_again")("run1", 3)

            handler(app, "send_feedback")("run1", "Darker.")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and run.status == "awaiting_review"  # paused again
            chapter2 = repo.get_steps("run1")[3]
            assert chapter2.versions[-1].output == "[run/model] Revise it: Darker."
            assert chapter2.output == original[3].output  # until it's accepted
            # nor are the steps after it flagged until then
            rows = review_view(app)["steps"]["data"]
            assert [row[3] for row in rows] == ["done"] * 3 + ["review", "done", "done"]

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and (run.status, run.steps_done) == ("completed", 6)
            steps = repo.get_steps("run1")
            assert steps[3].output == "[run/model] Revise it: Darker."
            # the steps after it are kept, flagged as drafted before it changed
            assert [r.output for r in steps[4:]] == [r.output for r in original[4:]]
            rows = review_view(app)["steps"]["data"]
            assert [row[3] for row in rows] == [
                "done", "done", "done", "done", *["done ⚠️ earlier steps changed since"] * 2
            ]  # fmt: skip
            assert sum(last_prompt(m).startswith("Title it") for _, m in llm.calls) == 1
        finally:
            jobs.shutdown()

    def test_copy_the_story_as_it_is(self, repo: Repository, title_workspace: Workspace):
        app, jobs, _llm = self.finished_app(repo, title_workspace)
        try:
            repo.set_published("run1", True)
            original, steps = repo.get_run("run1"), repo.get_steps("run1")
            repo.set_status("run1", "running")
            with pytest.raises(gr.Error, match="Copying is available once nothing is running"):
                handler(app, "copy_whole_story")("run1")
            repo.set_status("run1", "completed")

            copy_id = handler(app, "copy_whole_story")("run1")
            copy = repo.get_run(copy_id)
            assert copy is not None and original is not None
            assert (copy.status, copy.copied_from, copy.published_at) == (
                "completed", "run1", None
            )  # fmt: skip
            assert (copy.custom_title, copy.title) == ("The Last Witness (copy)", original.title)
            assert repo.get_steps(copy_id) == steps  # nothing rolled back or changed
            assert repo.get_steps("run1") == steps
            assert handler(app, "load_title")(copy_id) == "The Last Witness (copy)"
        finally:
            jobs.shutdown()

    def test_rework_needs_a_written_step_and_an_idle_run(
        self, repo: Repository, workspace: Workspace
    ):
        app, jobs, _llm = self.finished_app(repo, workspace)
        try:
            repo.set_status("run1", "running")
            with pytest.raises(gr.Error, match="Forking is available once nothing is running"):
                handler(app, "fork")("run1", 3)
            with pytest.raises(gr.Error, match="Reviewing a step again is available once"):
                handler(app, "review_again")("run1", 3)
            with pytest.raises(gr.Error, match="Changing settings is available once"):
                handler(app, "save_settings")("run1", "chapters", "test/other", *KEEP[1:])
            repo.set_status("run1", "completed")
            repo.set_step_status("run1", 5, "pending")
            with pytest.raises(gr.Error, match="Fork from a step that's been written"):
                handler(app, "fork")("run1", 5)
            with pytest.raises(gr.Error, match="Review a step that's been written"):
                handler(app, "review_again")("run1", 5)
            with pytest.raises(gr.Error, match="all been written"):
                handler(app, "save_settings")("run1", "plan", "test/other", *KEEP[1:])
            assert len(repo.list_runs()) == 1
        finally:
            jobs.shutdown()


def test_editor_guidance_box_when_its_prompt_has_a_slot(tmp_path: Path):
    prompts = {**MINIMAL_PROMPTS, "editor": "Edit it.\n\n{genre_guidance}"}
    workspace = load_workspace(write_workspace(tmp_path, prompts=prompts))
    assert dict(_guidance_slots(workspace))["editor"] == "Editor (if on)"


def revise_tab(values: list[Any]) -> dict[str, Any]:
    """The Revise tab's parts of a render, in `view_outputs` order."""
    note, chat, key, ticks, ask_again, apply, copy, reject, send, editor_pass, redo = values[24:35]
    return {
        "note": note,
        "chat": chat,
        "key": key,
        "ticks": ticks,
        "ask_again": ask_again,
        "apply": apply,
        "copy": copy,
        "reject": reject,
        "send": send,
        "editor_pass": editor_pass,
        "redo": redo,
        "story": values[-4],
    }


def test_settings_label_names_steps_in_the_story_order(repo: Repository, workspace: Workspace):
    create_run(repo, workspace)
    steps = repo.get_steps("run1")  # brainstorm, plan, chapters 1–3
    assert _settings_label(steps[2:5]) == "Chapters 1–3"
    assert _settings_label([steps[2], steps[4], steps[1]]) == "Chapter 1, Chapter 3, Plan"
    assert _settings_label(steps[1:]) == "Plan, Chapters 1–3"


def test_an_edits_apply_and_ask_again_boxes_are_exclusive():
    # ticking Ask again unticks Apply and shows the comment, kept with it
    ticked, redo, apply, comment = _redo_box(2)(True, [1, 2], {}, "Darker.")
    assert (ticked, redo, apply, comment.visible) == ([1], {2: "Darker."}, False, True)
    assert _comment_box(2)("Darker still.", redo) == {2: "Darker still."}
    assert _comment_box(3)("Not this one.", redo) == redo  # not being regenerated
    # ticking Apply again unticks Ask again and hides the comment
    ticked, redo, again, comment = _apply_box(2)(True, ticked, redo)
    assert (ticked, redo, again, comment.visible) == ([1, 2], {}, False, False)
    # unticking either leaves the other alone: the edit is rejected
    ticked, redo, again, _comment = _apply_box(2)(False, ticked, redo)
    assert (ticked, redo, again) == ([1], {}, gr.update())
    ticked, redo, apply, comment = _redo_box(3)(False, ticked, {3: ""}, "")
    assert (ticked, redo, apply, comment.visible) == ([1], {}, gr.update(), False)


# the minimal pipeline's chapter steps, which the Revise chat edits in a finished story
CHAPTERS = [3, 4, 5]

VERB_EDITS: Reply = {
    "message": "Changed the verbs.",
    "edits": [
        {"part": "Chapter 1", "find": "Write", "replace": "Wrote", "reason": "Past tense."},
        {"part": "Chapter 2", "find": "Write", "replace": "Penned", "reason": "Livelier."},
    ],
}


class TestRevise:
    def finished_app(
        self, repo: Repository, workspace: Workspace, llm: FakeLLM
    ) -> tuple[gr.Blocks, JobManager]:
        jobs = JobManager(repo, llm, max_concurrent=1)
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        return build_app(workspace, repo, jobs), jobs

    def test_chat_proposes_edits_to_tick_and_apply(self, repo: Repository, workspace: Workspace):
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            idle = revise_tab(handler(app, "force_render")("run1"))
            assert idle["send"].interactive and idle["editor_pass"].interactive
            assert idle["key"] == gr.update()  # still no edits to decide on
            assert not idle["apply"].visible
            assert not idle["redo"].visible  # no title step

            with pytest.raises(gr.Error, match="Write a message first"):
                handler(app, "send_revision")("run1", "rev/model", " ", CHAPTERS)
            assert handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS) == ""
            jobs.wait("run1", timeout=10)

            view = revise_tab(handler(app, "force_render")("run1"))
            assert (view["key"], view["ticks"]) == ("run1:1", [1, 2])
            assert view["apply"].visible and view["reject"].visible
            assert not view["send"].interactive  # decide on the edits first
            assert "**2 proposed edits** below" in view["note"]
            assert [m["role"] for m in view["chat"]] == ["user", "assistant"]
            assert view["chat"][1]["content"] == (
                "Changed the verbs.\n\n- #1 Chapter 1: Past tense. •\n- #2 Chapter 2: Livelier. •"
            )
            with pytest.raises(gr.Error, match="Decide on the proposed edits first"):
                handler(app, "send_revision")("run1", "rev/model", "More.", CHAPTERS)

            # a render while the same round is pending leaves the cards (and ticks) alone
            same = revise_tab(handler(app, "force_render")("run1", "run1:1"))
            assert same["key"] == gr.update() and same["ticks"] == gr.update()

            with pytest.raises(gr.Error, match="out of date"):
                handler(app, "apply_ticked")("run1", "run1:0", [1, 2])  # an older round's cards
            handler(app, "apply_ticked")("run1", "run1:1", [2])
            view = revise_tab(handler(app, "force_render")("run1", "run1:1"))
            assert (view["key"], view["ticks"]) == (None, [])
            assert "[run/model] Penned chapter 2." in view["story"]
            assert "[run/model] Write chapter 1." in view["story"]
            assert view["chat"][1]["content"].endswith("Livelier. ✅")
            assert view["send"].interactive
        finally:
            jobs.shutdown()

    def test_ask_again_sends_edits_back_to_the_chat(self, repo: Repository, workspace: Workspace):
        redone: Reply = {
            "message": "Scrawled it.",
            "edits": [
                {"part": "Chapter 2", "find": "Write", "replace": "Scrawled", "reason": "Rough."}
            ],
        }
        answers = iter([VERB_EDITS, redone])
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: next(answers)))
        try:
            handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS)
            jobs.wait("run1", timeout=10)
            view = revise_tab(handler(app, "force_render")("run1"))
            assert view["ask_again"] == {}
            assert "tick **Ask again**" in view["note"]

            handler(app, "apply_ticked")("run1", "run1:1", [1], {2: "Rougher."})
            jobs.wait("run1", timeout=10)
            view = revise_tab(handler(app, "force_render")("run1", "run1:1"))
            assert (view["key"], view["ticks"], view["ask_again"]) == ("run1:2", [1], {})
            assert "[run/model] Wrote chapter 1." in view["story"]
            # the request asking again is the chat's next message
            assert [m["role"] for m in view["chat"]] == ["user", "assistant"] * 2
            assert view["chat"][1]["content"].endswith("Livelier. 🔁")
            assert "My comment: Rougher." in view["chat"][2]["content"]
            (_first, again) = repo.get_rounds("run1")
            assert [e.edit.replace for e in again.edits] == ["Scrawled"]
        finally:
            jobs.shutdown()

    def test_apply_ticked_to_a_copy(self, repo: Repository, workspace: Workspace):
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS)
            jobs.wait("run1", timeout=10)
            assert revise_tab(handler(app, "force_render")("run1"))["copy"].visible

            with pytest.raises(gr.Error, match="Tick the edits"):
                handler(app, "apply_ticked_to_copy")("run1", "run1:1", [])
            assert len(repo.list_runs()) == 1
            with pytest.raises(gr.Error, match="out of date"):
                handler(app, "apply_ticked_to_copy")("run1", "run1:0", [2])
            copy_id = handler(app, "apply_ticked_to_copy")("run1", "run1:1", [2])

            # the copy has the edit, decided like Apply ticked would, and its history
            # rendered with the original's cards still showing, which it clears
            copy = revise_tab(handler(app, "force_render")(copy_id, "run1:1"))
            assert "[run/model] Penned chapter 2." in copy["story"]
            assert "[run/model] Write chapter 1." in copy["story"]
            assert copy["key"] is None and copy["send"].interactive
            assert copy["chat"][1]["content"].endswith("Livelier. ✅")
            (current,) = repo.get_rounds(copy_id)
            assert [e.status for e in current.edits] == ["rejected", "applied"]
            chapter2 = repo.get_steps(copy_id)[3]
            assert [v.source for v in chapter2.versions] == ["writer", "revision"]

            values = handler(app, "force_render")(copy_id)
            assert f"copy of `{'run1'[:8]}`" in values[4]
            assert values[2][0] == copy_id  # listed first, as the newest

            # the original is as it was, its edits still to decide on
            view = revise_tab(handler(app, "force_render")("run1"))
            assert view["key"] == "run1:1"
            assert "[run/model] Write chapter 2." in view["story"]
            assert [v.source for v in repo.get_steps("run1")[3].versions] == ["writer"]
        finally:
            jobs.shutdown()

    def test_concurrent_sends_start_one_round(
        self, repo: Repository, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ):
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            # hold the first send after its check, while a second is clicked
            checked, release = threading.Event(), threading.Event()
            start_round = repo.start_round

            def slow_start_round(*args: Any, **kwargs: Any) -> int:
                checked.set()
                assert release.wait(timeout=10)
                return start_round(*args, **kwargs)

            monkeypatch.setattr(repo, "start_round", slow_start_round)
            errors: list[gr.Error] = []

            def send(message: str) -> None:
                try:
                    handler(app, "send_revision")("run1", "rev/model", message, CHAPTERS)
                except gr.Error as e:
                    errors.append(e)

            first = threading.Thread(target=send, args=("Past tense.",))
            first.start()
            assert checked.wait(timeout=10)
            second = threading.Thread(target=send, args=("Also this.",))
            second.start()
            second.join(timeout=0.2)  # without the lock, it would pass the check here
            release.set()
            first.join(timeout=10)
            second.join(timeout=10)
            jobs.wait("run1", timeout=10)

            assert len(errors) == 1
            assert [r.request for r in repo.get_rounds("run1")] == ["Past tense."]
        finally:
            jobs.shutdown()

    def test_a_rounds_own_reasoning_and_max_tokens(self, repo: Repository, workspace: Workspace):
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            (model, reasoning, max_tokens, editor_model, editor_reasoning, editor_max_tokens) = (
                handler(app, "revise_models")("run1")[:6]
            )
            # the model's own reasoning, and no limit (the run has none); no editor configured
            assert (model, reasoning, max_tokens) == ("run/model", "(default)", None)
            assert (editor_model, editor_reasoning, editor_max_tokens) == (
                "run/model",
                "(default)",
                None,
            )

            handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS, "high", 0)
            jobs.wait("run1", timeout=10)
            handler(app, "reject_all")("run1", "run1:1")
            handler(app, "run_editor_pass")("run1", "ed/model", "(default)", 5000.0)
            jobs.wait("run1", timeout=10)
            chat, editor = repo.get_rounds("run1")
            assert (chat.reasoning, chat.max_tokens) == ("high", 0)
            assert (editor.reasoning, editor.max_tokens) == (None, 5000)
        finally:
            jobs.shutdown()

    def test_editor_pass_then_reject_all(self, repo: Repository, workspace: Workspace):
        def shout(_m: str) -> list[dict[str, str]]:
            return [{"find": "chapter", "replace": "CHAPTER", "reason": "Emphasis."}]

        app, jobs = self.finished_app(repo, workspace, FakeLLM(edits=shout))
        try:
            handler(app, "run_editor_pass")("run1", "ed/model")
            jobs.wait("run1", timeout=10)
            view = revise_tab(handler(app, "force_render")("run1"))
            assert view["ticks"] == [1, 2, 3]
            assert view["chat"][0]["content"].startswith("Editor pass (ed/model)")

            handler(app, "reject_all")("run1", "run1:1")
            (current,) = repo.get_rounds("run1")
            assert [e.status for e in current.edits] == ["rejected"] * 3
            assert "CHAPTER" not in revise_tab(handler(app, "force_render")("run1"))["story"]
        finally:
            jobs.shutdown()

    def test_redo_finalise_after_edits(self, repo: Repository, title_workspace: Workspace):
        llm = title_llm()
        llm.revise = lambda _m: VERB_EDITS
        app, jobs = self.finished_app(repo, title_workspace, llm)
        try:
            handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS)
            jobs.wait("run1", timeout=10)
            handler(app, "apply_ticked")("run1", "run1:1", [1, 2])
            view = revise_tab(handler(app, "force_render")("run1"))
            assert view["redo"].visible
            assert "**Redo Finalise** writes the title" in view["note"]

            handler(app, "redo_finalise")("run1")
            jobs.wait("run1", timeout=10)
            # written again for review, whatever the run's mode
            run = repo.get_run("run1")
            assert run is not None and (run.status, run.mode) == ("awaiting_review", "one-shot")
            titles = [m for _, m in llm.calls if last_prompt(m).startswith("Title it")]
            assert len(titles) == 2
            # the second Finalise replayed the edited chapters
            assert "Wrote chapter 1." in str(titles[-1])
            view = review_view(app)
            assert view["review_header"].startswith("### Reviewing *Title*")
            assert all(button.interactive for button in view["buttons"])

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and (run.status, run.steps_done) == ("completed", 6)
            assert not revise_tab(handler(app, "force_render")("run1"))["redo"].visible
            # rewritten in place: the first Finalise is still in its history
            title = repo.get_steps("run1")[-1]
            assert (len(title.versions), title.attempts, title.rewrite) == (2, 2, False)
        finally:
            jobs.shutdown()

    def test_a_running_revision_can_be_cancelled(self, repo: Repository, workspace: Workspace):
        started = threading.Event()

        def factory(model_id: str) -> FunctionModel:
            async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                if info.output_tools:  # the Revise chat: hang until cancelled
                    started.set()
                    await asyncio.Event().wait()
                return ModelResponse(parts=[TextPart(last_prompt(messages))])

            return FunctionModel(respond, model_name=model_id)

        jobs = JobManager(repo, factory, max_concurrent=1)
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        try:
            handler(app, "send_revision")("run1", "rev/model", "Past tense.", CHAPTERS)
            assert started.wait(timeout=10)
            values = handler(app, "force_render")("run1")
            stop, delete = values[6], values[7]
            assert stop.visible and not delete.visible

            handler(app, "stop")("run1")
            jobs.wait("run1", timeout=10)
            (current,) = repo.get_rounds("run1")
            assert (current.status, current.error) == ("failed", "cancelled")
            run = repo.get_run("run1")
            assert run is not None and run.status == "completed"
            values = handler(app, "force_render")("run1")
            assert not values[6].visible and values[7].visible
        finally:
            jobs.shutdown()

    def test_not_while_the_story_is_being_written(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        view = revise_tab(handler(app, "force_render")("run1"))
        assert view["note"] == (
            "*Revising is available once nothing is being written; this story is pending.*"
        )
        assert not view["send"].interactive
        for name, args in (
            ("send_revision", ("run1", "m", "Hi.", CHAPTERS)),
            ("run_editor_pass", ("run1", "m")),
            ("redo_finalise", ("run1",)),
        ):
            with pytest.raises(gr.Error, match="Revising is available once nothing is being"):
                handler(app, name)(*args)

    def test_a_stopped_story_can_be_revised_and_complete_waits_for_the_edits(
        self, repo: Repository, workspace: Workspace
    ):
        plan_edit: Reply = {
            "message": "Changed course.",
            "edits": [
                {"part": "Plan", "find": "Make the plan.", "replace": "New.", "reason": "R."}
            ],
        }
        llm = FakeLLM(revise=lambda _m: plan_edit)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace)
            repo.promote_step("run1", 1, output="Ideas.")
            repo.promote_step("run1", 2, output="[run/model] Make the plan.")
            repo.set_status("run1", "cancelled")
            app = build_app(workspace, repo, jobs)
            view = revise_tab(handler(app, "force_render")("run1"))
            assert view["send"].interactive
            assert "**Continue** carries on once you've decided" in view["note"]

            handler(app, "send_revision")("run1", "rev/model", "Change course.", [2])
            jobs.wait("run1", timeout=10)
            values = handler(app, "force_render")("run1")
            assert not values[5].interactive  # Continue, while the edits await a decision
            calls = len(llm.calls)
            with pytest.warns(UserWarning, match="Decide on the Revise tab's proposed edits"):
                handler(app, "continue_run")("run1")  # refused: nothing written
            assert len(llm.calls) == calls and not jobs.is_active("run1")

            handler(app, "apply_ticked")("run1", "run1:1", [1])
            assert handler(app, "force_render")("run1")[5].interactive
            handler(app, "continue_run")("run1")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and run.status == "completed"
            assert "New." in str(llm.calls[-1][1])  # the chapters replayed the revised plan
        finally:
            jobs.shutdown()


class TestReviseWhilePaused:
    def test_revise_the_plan_then_regenerate_the_chapter_in_review(
        self, repo: Repository, workspace: Workspace
    ):
        plan_edit: Reply = {
            "message": "Changed course.",
            "edits": [
                {"part": "Plan", "find": "Make the plan.", "replace": "New.", "reason": "R."}
            ],
        }
        jobs = JobManager(repo, FakeLLM(revise=lambda _m: plan_edit), max_concurrent=1)
        create_run(repo, workspace, mode="interactive")
        app = build_app(workspace, repo, jobs)
        try:
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            for _ in range(3):  # brainstorm, plan, chapter 1
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)
            assert repo.get_steps("run1")[3].status == "review"  # chapter 2

            # it defaults to the planner, editing the plan (here, the editor's context steps)
            model, *_, targets = handler(app, "revise_models")("run1")
            assert model == "run/model"
            assert targets["choices"] == [("Brainstorm", 1), ("Plan", 2), ("Chapter 1", 3)]
            assert targets["value"] == []  # the minimal config's editor sees no steps
            with pytest.raises(gr.Error, match="Tick what the chat may edit"):
                handler(app, "send_revision")("run1", "rev/model", "Change course.", [])
            with pytest.raises(gr.Error, match="aren't written"):
                handler(app, "send_revision")("run1", "rev/model", "Change course.", [4])
            handler(app, "send_revision")("run1", "rev/model", "Change course.", [2])
            jobs.wait("run1", timeout=10)

            values = handler(app, "force_render")("run1")
            view = revise_tab(values)
            assert view["key"] == "run1:1" and view["apply"].visible
            assert "Review resumes once you've decided" in view["note"]
            assert not view["redo"].visible
            # reviewing waits for the decision
            assert not values[13].interactive
            assert "Decide on the Revise tab's proposed edits" in values[10]
            with pytest.raises(gr.Error, match="Decide on the Revise tab's proposed edits"):
                handler(app, "accept_review")("run1")
            with pytest.raises(gr.Error, match="once the story is finished"):
                handler(app, "redo_finalise")("run1")

            handler(app, "apply_ticked")("run1", "run1:1", [1])
            values = handler(app, "force_render")("run1")
            assert values[13].interactive
            assert "⚠️ Plan changed after this draft was written" in values[10]
            assert repo.get_steps("run1")[1].output == "[test/other] New."

            handler(app, "regenerate")("run1", None)
            jobs.wait("run1", timeout=10)
            values = handler(app, "force_render")("run1")
            assert "changed after this draft" not in values[10]
        finally:
            jobs.shutdown()


class TestEditDiffHtml:
    TEXT = "It was late. She let out a breath she didn't know she was holding. The hall was dark."

    def test_before_and_after_with_their_changes_marked(self):
        edit = StepEdit(
            "She let out a breath she didn't know she was holding.", "She breathed.", ""
        )
        lead = '<span class="diff-context">It was late. </span>'
        trail = '<span class="diff-context"> The hall was dark.</span>'
        assert edit_diff_html(self.TEXT, edit) == (
            '<div class="diff-pair">'
            '<div class="diff-side"><div class="diff-label">Before</div><div class="diff">'
            f'{lead}She <del class="diff-del">let out a breath she didn&#x27;t know she was '
            f"holding.</del>{trail}</div></div>"
            '<div class="diff-side"><div class="diff-label">After</div><div class="diff">'
            f'{lead}She <ins class="diff-ins">breathed.</ins>{trail}</div></div>'
            "</div>"
        )

    def test_a_cut_is_marked_in_the_after(self):
        html = edit_diff_html(self.TEXT, StepEdit(" The hall was dark.", "", ""))
        before, after = html.split('<div class="diff-label">After</div>')
        assert '<del class="diff-del"> The hall was dark.</del>' in before
        assert '<span class="diff-cut">[cut]</span>' in after and "hall" not in after

    def test_escapes_html_and_trims_long_context(self):
        text = "word " * 100 + "<b>bold</b>" + " word" * 100
        html = edit_diff_html(text, StepEdit("<b>bold</b>", "<i>it</i>", ""))
        assert "<b>" not in html and "&lt;b&gt;" in html and "&lt;i&gt;it" in html
        assert html.count("…") == 4  # both ends of both passages
        assert '<span class="diff-context">…word' in html


def test_fingerprint_changes_when_a_job_starts_or_stops(repo: Repository, workspace: Workspace):
    # a revision job leaves the run's status and rows alone, but the view still changes
    create_run(repo, workspace)
    runs = repo.list_runs()
    assert _fingerprint(runs, runs[0], active=True) != _fingerprint(runs, runs[0], active=False)


class TestPastRounds:
    def test_view_reopen_and_restore(self, repo: Repository, workspace: Workspace):
        jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        try:
            # two editor passes: one rejected, one applied
            for model, edit in (
                ("a/model", StepEdit("Write", "Wrote", "Tense.")),
                ("b/model", StepEdit("chapter", "part", "Word.")),
            ):
                number = repo.start_round("run1", "editor", model)
                repo.add_round_edits("run1", number, [(3, edit)])
                repo.finish_round("run1", number, status="ready")
            handler(app, "reject_all")("run1", "run1:1")
            handler(app, "apply_ticked")("run1", "run1:2", [1])

            choices = handler(app, "force_render")("run1")[35]["choices"]
            assert choices == [
                ("#2 · Editor pass · b/model · 1 edits: 1 applied", 2),
                ("#1 · Editor pass · a/model · 1 edits: 1 rejected", 1),
            ]

            view_round = handler(app, "view_round")
            page, reopen, restore = view_round("run1", 1)
            # shown against the text it was proposed for, with what became of it
            assert "Tense. · ✖️ rejected" in page
            assert '<del class="diff-del">Write</del>' in page
            assert '<ins class="diff-ins">Wrote</ins>' in page
            assert (reopen.interactive, restore.interactive) == (True, False)
            _page, reopen, restore = view_round("run1", 2)
            assert (reopen.interactive, restore.interactive) == (False, True)

            handler(app, "reopen_past")("run1", 1)
            view = revise_tab(handler(app, "force_render")("run1"))
            assert (view["key"], view["ticks"]) == ("run1:3", [1])
            assert view["chat"][-1]["content"].startswith("Reopened round #1 (a/model)")
            with pytest.raises(gr.Error, match="Decide on the proposed edits first"):
                handler(app, "restore_past")("run1", 2)
            handler(app, "apply_ticked")("run1", "run1:3", [1])
            assert (
                "[run/model] Wrote part 1."
                in revise_tab(handler(app, "force_render")("run1"))["story"]
            )

            handler(app, "restore_past")("run1", 2)
            story = revise_tab(handler(app, "force_render")("run1"))["story"]
            assert "[run/model] Write chapter 1." in story
            assert view_round("run1", None)[0] == ""  # nothing picked
        finally:
            jobs.shutdown()


CHAPTER_1 = "[run/model] Write chapter 1."


def edit_tab(values: list[Any]) -> dict[str, Any]:
    """The Edit tab's parts of a render, in `view_outputs` order."""
    note, step, save = values[37:40]
    return {
        "note": note,
        "choices": step["choices"],
        "save": save,
        "header": values[4],
        "revisions": values[23],
        "story": values[-4],
        "steps": values[-1],
    }


def loaded_edit(values: list[Any]) -> dict[str, Any]:
    """`load_edit`'s outputs by name."""
    text, fields, title, teaser, synopsis, notes, loaded = values
    return {
        "text": text,
        "fields": fields,
        "finalise": (title, teaser, synopsis, notes),
        "loaded": loaded,
    }


class TestEdit:
    def finished_app(self, repo: Repository, workspace: Workspace, jobs: JobManager) -> gr.Blocks:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        return build_app(workspace, repo, jobs)

    def test_edit_a_chapter_of_a_finished_story(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        app = self.finished_app(repo, workspace, jobs)
        view = edit_tab(handler(app, "force_render")("run1"))
        assert view["save"].interactive
        assert view["choices"] == [
            ("Brainstorm", 1),
            ("Plan", 2),
            ("Chapter 1", 3),
            ("Chapter 2", 4),
            ("Chapter 3", 5),
        ]

        shown = loaded_edit(handler(app, "load_edit")("run1", 3))
        assert (shown["text"].value, shown["text"].visible) == (CHAPTER_1, True)
        assert not shown["fields"].visible
        loaded = shown["loaded"]
        assert loaded == {"index": 3, "text": CHAPTER_1, "fields": False}

        save = handler(app, "save_edit")
        with pytest.raises(gr.Error, match="The text is empty"):
            save("run1", loaded, "  ", "", "", "", "")
        assert save("run1", loaded, CHAPTER_1, "", "", "", "") == loaded  # no changes
        assert len(repo.get_steps("run1")[2].versions) == 1

        saved = save("run1", loaded, " My own chapter one. ", "", "", "", "")
        assert saved == {**loaded, "text": "My own chapter one."}
        chapter1 = repo.get_steps("run1")[2]
        assert chapter1.output == "My own chapter one."
        assert [(v.source, v.model_id) for v in chapter1.versions] == [
            ("writer", "run/model"),
            ("manual", "you"),
        ]
        view = edit_tab(handler(app, "force_render")("run1"))
        assert "My own chapter one." in view["story"]
        assert "### 2. Edited by you" in view["revisions"]
        assert view["steps"]["data"][2][-2] == "writer → your edit"

    def test_a_stale_edit_is_refused(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        app = self.finished_app(repo, workspace, jobs)
        loaded = loaded_edit(handler(app, "load_edit")("run1", 3))["loaded"]
        repo.edit_step("run1", 3, output="Changed elsewhere.")  # e.g. edits applied meanwhile
        with pytest.raises(gr.Error, match="Chapter 1 has changed since you opened it"):
            handler(app, "save_edit")("run1", loaded, "Mine.", "", "", "", "")
        assert repo.get_steps("run1")[2].output == "Changed elsewhere."

    def test_not_while_running(self, repo: Repository, workspace: Workspace, jobs: JobManager):
        create_run(repo, workspace)
        repo.promote_step("run1", 1, output="Ideas.")
        repo.set_status("run1", "running")
        app = build_app(workspace, repo, jobs)
        view = edit_tab(handler(app, "force_render")("run1"))
        assert not view["save"].interactive
        assert "once nothing is running" in view["note"]
        assert view["choices"] == [("Brainstorm", 1)]  # only steps with text
        loaded = loaded_edit(handler(app, "load_edit")("run1", 1))["loaded"]
        with pytest.raises(gr.Error, match="once nothing is running"):
            handler(app, "save_edit")("run1", loaded, "Mine.", "", "", "", "")

    def test_save_and_complete_dont_interleave(
        self, repo: Repository, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ):
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace)
            repo.promote_step("run1", 1, output="Ideas.")
            repo.set_status("run1", "failed")
            app = build_app(workspace, repo, jobs)
            loaded = loaded_edit(handler(app, "load_edit")("run1", 1))["loaded"]
            # hold the save after its check, while Continue is clicked
            checked, release = threading.Event(), threading.Event()
            edit_step = repo.edit_step

            def slow_edit_step(*args: Any, **kwargs: Any) -> None:
                checked.set()
                assert release.wait(timeout=10)
                edit_step(*args, **kwargs)

            monkeypatch.setattr(repo, "edit_step", slow_edit_step)
            save = threading.Thread(
                target=handler(app, "save_edit"),
                args=("run1", loaded, "My ideas.", "", "", "", ""),
            )
            save.start()
            assert checked.wait(timeout=10)
            continuing = threading.Thread(target=handler(app, "continue_run"), args=("run1",))
            continuing.start()
            continuing.join(timeout=0.2)  # without the lock, the run would start here
            assert continuing.is_alive()
            release.set()
            save.join(timeout=10)
            continuing.join(timeout=10)
            jobs.wait("run1", timeout=10)

            # the plan was written after the edit, replaying it
            _, messages = llm.calls[0]
            assert "My ideas." in str(messages)
        finally:
            jobs.shutdown()

    def test_title_and_summary_fields(self, repo: Repository, title_workspace: Workspace):
        jobs = JobManager(repo, title_llm(), max_concurrent=1)
        try:
            app = self.finished_app(repo, title_workspace, jobs)
            assert edit_tab(handler(app, "force_render")("run1"))["choices"][-1] == (
                "Title & summary",
                6,
            )
            shown = loaded_edit(handler(app, "load_edit")("run1", 6))
            assert not shown["text"].visible and shown["fields"].visible
            title, teaser, synopsis, notes = shown["finalise"]
            assert (title, teaser) == ("The Last Witness", "She solved every case but her own.")
            loaded = shown["loaded"]
            assert loaded["fields"]

            save = handler(app, "save_edit")
            with pytest.raises(gr.Error, match="The teaser is 281 characters"):
                save("run1", loaded, "", title, "x" * 281, synopsis, notes)
            with pytest.raises(gr.Error, match="Fill in the title"):
                save("run1", loaded, "", " ", teaser, synopsis, notes)
            with pytest.raises(gr.Error, match="starts like the next section"):
                save("run1", loaded, "", title, teaser, "Then.\nAuthor's notes: oops", notes)
            assert save("run1", loaded, "", title, teaser, synopsis, notes) == loaded

            save("run1", loaded, "", " The  First Witness ", teaser, synopsis, notes)
            run = repo.get_run("run1")
            assert run is not None
            assert (run.title, run.teaser) == ("The First Witness", teaser)
            assert "The First Witness" in edit_tab(handler(app, "force_render")("run1"))["header"]
            # saved as a Finalise reply, which loads back into the fields
            again = loaded_edit(handler(app, "load_edit")("run1", 6))
            assert again["finalise"] == ("The First Witness", teaser, synopsis, notes)
        finally:
            jobs.shutdown()

    def test_edit_the_step_in_review_then_accept_it(self, repo: Repository, workspace: Workspace):
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive")
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            loaded = loaded_edit(handler(app, "load_edit")("run1", 1))["loaded"]
            handler(app, "save_edit")("run1", loaded, "My ideas.", "", "", "", "")

            brainstorm = repo.get_steps("run1")[0]
            assert (brainstorm.status, brainstorm.output) == ("review", None)  # Accept promotes
            assert review_view(app)["chat"][-1] == {
                "role": "assistant",
                "content": "My ideas.",
                "metadata": {"title": "Your edit"},
            }
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            assert repo.get_steps("run1")[0].output == "My ideas."
            # the next step replayed the edited text
            assert "My ideas." in str(llm.calls[-1])
        finally:
            jobs.shutdown()


def test_planning_tabs_are_rebuilt_only_when_the_planning_changes(
    repo: Repository, workspace: Workspace, jobs: JobManager
):
    create_run(repo, workspace)
    finish_run(repo)
    render = handler(build_app(workspace, repo, jobs), "force_render")
    planning = render("run1")[-3]
    assert render("run1")[-3] == planning  # unchanged: the tabs (and the one chosen) stay

    repo.edit_step("run1", 2, output="A better plan.")
    replanned = render("run1")[-3]
    assert replanned != planning
    repo.edit_step("run1", 3, output="A better chapter.")  # not planning
    assert render("run1")[-3] == replanned


def test_story_tab_links_each_chapter(repo: Repository, workspace: Workspace, jobs: JobManager):
    app = build_app(workspace, repo, jobs)
    create_run(repo, workspace)
    assert handler(app, "force_render")("run1")[41] == ""  # nothing written yet

    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    nav = handler(app, "force_render")("run1")[41]
    assert nav.startswith('<nav class="chapter-nav"><a href="#" data-chapter="top">Top</a>')
    assert nav.count("data-chapter=") == 4  # Top and 3 chapters
    assert '<a href="#" data-chapter="3">Ch 3</a></nav>' in nav


class TestPublished:
    def test_publishing_marks_the_story_and_puts_it_in_the_library(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        render, set_published = handler(app, "force_render"), handler(app, "set_published")
        box = render("run1")[40]
        # nothing to read yet
        assert (box.value, box.interactive) == (False, False)
        with pytest.raises(gr.Error, match="once it has a chapter"):
            set_published("run1", True)

        finish_run(repo)
        assert render("run1")[40].interactive
        set_published("run1", True)
        _fingerprint, table, *_rest = values = render("run1")
        assert values[40].value is True
        assert table["data"][0][5] == "📖 run1"
        assert 'data-nav="story/run1"' in handler(app, "refresh_library")("")

        set_published("run1", False)
        assert render("run1")[40].value is False
        assert 'data-nav="story/run1"' not in handler(app, "refresh_library")("")

    def test_the_library_refreshes_where_it_is(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ):
        create_run(repo, workspace)
        finish_run(repo)
        repo.set_published("run1", True)
        app = build_app(workspace, repo, jobs)
        refresh = handler(app, "refresh_library")
        chapter = refresh(page_html(repo, "story/run1/2"))
        assert '<h2 class="reader-chapter-title">Chapter 2</h2>' in chapter
        # taken out of the Library meanwhile: says so, with the way back
        repo.set_published("run1", False)
        assert "isn't in the Library" in refresh(chapter)


def test_tabs(repo: Repository, workspace: Workspace, jobs: JobManager):
    app = build_app(workspace, repo, jobs)
    tabs = {b.label: b.id for b in app.blocks.values() if isinstance(b, gr.Tab)}
    assert {name: tabs[name] for name in ("New story", "Workspace", "Library")} == {
        "New story": "new",
        "Workspace": "workspace",
        "Library": "library",
    }
