"""Smoke tests for the Gradio UI."""

import asyncio
import dataclasses
import sqlite3
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import gradio as gr
import gradio.themes as gr_themes
import pytest
from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.function import AgentInfo, FunctionModel

from longform_writer.config import load_workspace
from longform_writer.db import Repository
from longform_writer.domain import Finalise, Genre, NewRun, PreviousStory, StepEdit
from longform_writer.editor import REDO_ONLY
from longform_writer.jobs import JobManager
from longform_writer.pipeline import build_history, plan_steps, sees_full_previous_story
from longform_writer.publish import Published, PublishError
from longform_writer.reader import page_html
from longform_writer.ui import (
    ALL_AHEAD,
    DEFAULT_CHOICE,
    EDITOR,
    NO_SETTING,
    REGENERATE,
    REVIEWING,
    REWRITE,
    STEP_HEADERS,
    STORY_GENRE,
    SUGGEST_EDITS,
    WORK_ACTIONS,
    LoadedEdit,
    StoryGenre,
    _apply_box,
    _comment_box,
    _fingerprint,
    _guidance_slots,
    _redo_box,
    _retry_kind,
    _round_title,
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

    from longform_writer.config import PublishSettings, Workspace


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
) -> None:
    app = build_app(workspace, repo, jobs)
    labels = {getattr(block, "label", None) for block in app.blocks.values()}
    assert {"Brainstorm", "Plan", "Chapters (all chapters)"} <= labels


def test_render_completed_run_shows_story_and_downloads(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
) -> None:
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    first = handler(app, "force_render")("run1")
    second = handler(app, "render")("run1", first[0])
    assert all(update == gr.update() for update in second)


def test_refreshes_take_no_dropdowns(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    # a server restart leaves an open tab's dropdown choices empty server-side, so a dropdown
    # input would fail every refresh, and with it the refresh that puts the choices back
    app = build_app(workspace, repo, jobs)
    refreshes = [f for f in app.fns.values() if f.name in ("render", "force_render")]
    assert refreshes
    for block_fn in refreshes:
        assert not any(isinstance(block, gr.Dropdown) for block in block_fn.inputs)


def test_delete_removes_exports_and_forced_render_clears_workspace(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
) -> None:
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
) -> None:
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


def test_render_shows_retry_reasons(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    create_run(repo, workspace)
    repo.set_status("run1", "running")
    repo.start_step("run1", 1)
    repo.record_failed_attempt("run1", 1, note="attempt 1: no text: max_tokens used up")
    render = handler(build_app(workspace, repo, jobs), "force_render")

    header, steps = render("run1")[4], render("run1")[-1]
    assert "Working on: *Brainstorm* (run/model) · attempt 2 · started" in header
    assert "⚠️ Last retry: attempt 1: no text: max_tokens used up" in header
    assert steps["data"][0][-1] == "attempt 1: no text: max_tokens used up"


def _render_drafted_chapter(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> tuple[int, Callable[[], str]]:
    """A running one-shot story with an editor, its first chapter drafted: its header."""
    create_run(repo, workspace, editor=make_editor(workspace, "run/ed"))
    steps = repo.get_steps("run1")
    chapter = next(r for r in steps if r.step.kind == "chapter").step.index
    for record in steps[: chapter - 1]:
        repo.promote_step("run1", record.step.index, output="Done.")
    repo.set_status("run1", "running")
    repo.start_step("run1", chapter)
    repo.add_version("run1", chapter, source="writer", model_id="run/model", output="Draft.")
    render = handler(build_app(workspace, repo, jobs), "force_render")
    return chapter, lambda: render("run1")[4]


def test_render_names_the_chapters_own_editor(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    chapter, header = _render_drafted_chapter(repo, workspace, jobs)
    assert "· editing with run/ed" in header()
    repo.set_step_settings("run1", [], editors={chapter: make_editor(workspace, "own/ed")})
    assert "· editing with own/ed" in header()


def test_render_doesnt_say_editing_once_edited(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    chapter, header = _render_drafted_chapter(repo, workspace, jobs)
    repo.add_version("run1", chapter, source="editor", model_id="run/ed", output="Edited.")
    assert "editing with" not in header()
    assert "· attempt 2 · started" in header()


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
) -> None:
    app = build_app(workspace, repo, jobs)
    assert not textbox(app, "Story prompt").value
    assert textbox(app, "Background context").value == NOIR_BACKGROUND
    assert textbox(app, "Brainstorm").value == "Rain and regret."
    assert textbox(app, "Plan").value == ""
    assert textbox(app, "Chapters: last chapter (chapter_last)").value == "End badly."


def test_new_story_form_refreshes_genres_on_load(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
    guidance, (filled, genre_list, ids, *_genres_form) = (
        guidance_and_genres_tab[:5],
        guidance_and_genres_tab[5:],
    )
    assert filled == (background, *guidance)
    # by name: Gothic comes first now
    assert [name for name, _ in choices.choices] == ["Gothic", "Noir", "Plain"]
    assert choices.value == gothic.id
    assert (background, guidance) == ("A crumbling abbey.", ["", "Dread.", "", "", ""])
    assert [row[0] for row in genre_list["data"]] == ["Gothic", "Noir", "Plain"]
    assert ids == [gothic.id, NOIR.id, PLAIN.id]


def test_new_story_form_without_genres(workspace: Workspace, tmp_path: Path) -> None:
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
                NO_SETTING, *["(default)"] * 3, None, "standard", *["(default)"] * 3, *NO_GUIDANCE,
            )  # fmt: skip
    finally:
        jobs.shutdown()


def test_changing_genre_swaps_untouched_values_only(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
) -> None:
    # the form filled in Noir's, then Noir was deleted (or edited) in the Genres tab
    app = build_app(workspace, repo, jobs)
    handler(app, "delete_genre")(NOIR.id, NOIR.id, None)
    *shown, _filled = handler(app, "change_genre")(
        PLAIN.id, None, NOIR_FILLED, NOIR_BACKGROUND, *NOIR_GUIDANCE
    )
    assert shown == ["", *NO_GUIDANCE]


def pick_genre(app: gr.Blocks, repo: Repository, genre_id: str) -> list[Any]:
    """Choose a genre's row in the Genres tab's list."""
    ids = [g.id for g in repo.list_genres()]
    return handler(app, "select_genre")(ids, select(ids.index(genre_id), 1))


class TestGenresTab:
    """The Genres tab: its list, and the form for the genre chosen in it (or a new one)."""

    @staticmethod
    def form(values: list[Any]) -> dict[str, Any]:
        """genre_form's values, by name."""
        editing, name, context_name, background, *rest = values
        guidance, (note, delete, confirm, title, copy, _copied) = rest[:5], rest[5:]
        return {
            "editing": editing,
            "name": name,
            "context_name": context_name,
            "background": background,
            "guidance": guidance,
            "note": note,
            "delete": delete.visible,
            "confirm": confirm.visible,
            "title": title,
            "copy": copy.visible,
        }

    def test_picking_a_genre_shows_it(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        form = self.form(pick_genre(build_app(workspace, repo, jobs), repo, NOIR.id))
        assert form == {
            "editing": NOIR.id,
            "name": "Noir",
            "context_name": "Noir",
            "background": NOIR_BACKGROUND,
            "guidance": NOIR_GUIDANCE,
            "note": "",
            "delete": True,
            "confirm": False,
            "title": "### Editing Noir",
            "copy": True,
        }

    def test_a_row_out_of_the_list_clears_the_form(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        form = self.form(
            handler(build_app(workspace, repo, jobs), "select_genre")([], select(0, 0))
        )
        assert (form["editing"], form["title"]) == (None, "### New genre")

    def test_new_genre_clears_the_form(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        form = self.form(handler(build_app(workspace, repo, jobs), "new_genre")())
        assert (form["editing"], form["name"], form["background"]) == (None, "", "")
        assert form["guidance"] == NO_GUIDANCE
        assert (form["title"], form["delete"], form["copy"]) == ("### New genre", False, False)

    def test_copy_as_new(self, repo: Repository, workspace: Workspace, jobs: JobManager) -> None:
        app = build_app(workspace, repo, jobs)
        form = self.form(handler(app, "copy_genre")(NOIR.id))
        assert (form["editing"], form["name"], form["context_name"]) == (
            None,
            "Noir (copy)",
            "Noir",
        )
        assert (form["background"], form["guidance"]) == (NOIR_BACKGROUND, NOIR_GUIDANCE)
        assert form["title"] == "### New genre, copied from Noir"
        assert not (form["delete"] or form["copy"])
        # saving it saves a new genre, leaving Noir as it was
        _list, ids, _new_story, *values = handler(app, "save_genre")(
            None, NOIR.id, None, None, "Noir (copy)", "Noir", NOIR_BACKGROUND, *NOIR_GUIDANCE
        )
        copied = self.form(values)["editing"]
        assert copied not in (None, NOIR.id) and copied in ids
        assert [g.name for g in repo.list_genres()] == ["Noir", "Noir (copy)", "Plain"]
        assert repo.get_genre(NOIR.id) == NOIR
        with pytest.raises(gr.Error, match="Choose a genre in the list to copy"):
            handler(app, "copy_genre")(None)

    def test_saving_a_new_genre(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        genre_list, ids, new_story, *values = save_genre(
            None,
            NOIR.id,
            None,
            None,
            "  Gothic ",
            "",
            " A crumbling abbey.\n",
            "Dread.",
            " ",
            "",
            "",
            "",
        )
        saved = self.form(values)["editing"]  # saving again saves over it
        assert repo.get_genre(saved) == Genre(
            "Gothic",
            context_name="Gothic",  # left empty: the name
            background="A crumbling abbey.",
            guidance={"brainstorm": "Dread."},
            id=saved,
        )
        assert [row[0] for row in genre_list["data"]] == ["Gothic", "Noir", "Plain"]
        assert ids[0] == saved
        assert new_story.value == NOIR.id  # the New story form keeps its choice
        assert self.form(values)["title"] == "### Editing Gothic"

    def test_saving_over_a_genre_can_rename_it(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        # the form still has its context name
        _list, _ids, new_story, editing, *_ = save_genre(
            NOIR.id, NOIR.id, None, None, "Neo-noir", "Noir", "", *NOIR_GUIDANCE
        )
        assert repo.get_genre(NOIR.id) == Genre(
            "Neo-noir", context_name="Noir", guidance=NOIR.guidance, id=NOIR.id
        )
        assert [g.name for g in repo.list_genres()] == ["Neo-noir", "Plain"]
        # the New story form's choice is the same genre, by id, now with its new name
        assert (editing, new_story.value) == (NOIR.id, NOIR.id)
        assert ("Neo-noir", NOIR.id) in new_story.choices

    def test_saving_needs_a_new_name(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        save_genre = handler(build_app(workspace, repo, jobs), "save_genre")
        with pytest.raises(gr.Error, match="Give the genre a name"):
            save_genre(None, NOIR.id, None, None, "  ", "", "", *NO_GUIDANCE)
        with pytest.raises(gr.Error, match="already a genre called 'Noir'"):
            save_genre(None, NOIR.id, None, None, "noir", "", "", *NO_GUIDANCE)
        with pytest.raises(gr.Error, match="already a genre called 'Plain'"):
            save_genre(NOIR.id, NOIR.id, None, None, "Plain", "", "", *NO_GUIDANCE)
        save_genre(
            NOIR.id, NOIR.id, None, None, "NOIR", "", "", *NO_GUIDANCE
        )  # its own name, in another case
        assert [g.name for g in repo.list_genres()] == ["NOIR", "Plain"]

    def test_copy_as_new_keeps_guidance_for_prompts_without_a_box(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        old = Genre("Old", context_name="Old", guidance={"epilogue": "Tie it up."})
        repo.save_genre(old)
        app = build_app(workspace, repo, jobs)
        *_form, copied = handler(app, "copy_genre")(old.id)
        assert copied == old.id
        _list, _ids, _new_story, saved, *_ = handler(app, "save_genre")(
            None, None, None, copied, "Old (copy)", "", "", *NO_GUIDANCE
        )
        genre = repo.get_genre(saved)
        assert genre is not None and genre.guidance == {"epilogue": "Tie it up."}

    def test_guidance_for_prompts_without_a_box_is_kept(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        old = Genre(
            "Old", context_name="Old", guidance={"epilogue": "Tie it up.", "plan": "Be bleak."}
        )
        repo.save_genre(old)
        app = build_app(workspace, repo, jobs)
        form = self.form(pick_genre(app, repo, old.id))
        assert form["guidance"] == ["", "Be bleak.", "", "", ""]
        assert "guidance for `epilogue`, which no prompt in the pipeline takes now" in form["note"]

        handler(app, "save_genre")(old.id, None, None, None, "Old", "", "", *NO_GUIDANCE)
        assert repo.get_genre(old.id) == Genre(
            "Old", context_name="Old", guidance={"epilogue": "Tie it up."}, id=old.id
        )

    def test_deleting_a_genre(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        delete, confirm = handler(app, "confirm_delete_genre")()
        assert (delete.visible, confirm.visible) == (False, True)

        genre_list, ids, new_story, *values = handler(app, "delete_genre")(NOIR.id, NOIR.id, None)
        assert [g.name for g in repo.list_genres()] == ["Plain"]
        assert (genre_list["data"][0][0], ids) == ("Plain", [PLAIN.id])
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
) -> None:
    thriller = Genre("My thrillers", context_name="psychological thriller", guidance=NOIR.guidance)
    repo.save_genre(thriller)
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", thriller.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, 0, "one-shot", False, "(default)", None, False, NO_SETTING,
        *["(default)"] * 3, None, "standard", *["(default)"] * 3, *NOIR_GUIDANCE,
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


def test_empty_or_zero_sampling_boxes_leave_it_to_each_model(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    repo.save_genre(NOIR)
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    # the browser sends an untouched empty box as 0, a cleared one as None
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        0, None, 0, "one-shot", False, "(default)", None, False, NO_SETTING,
        *["(default)"] * 3, None, "standard", *["(default)"] * 3, *NOIR_GUIDANCE,
    )  # fmt: skip
    jobs.wait(run_id, timeout=10)
    run = repo.get_run(run_id)
    assert run is not None
    assert (run.settings.temperature, run.settings.min_p) == (None, None)


def test_generate_uses_edited_guidance_and_background(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
        "",  # no lore
        *["(default)"] * 3,  # reasoning: planner, writer, editor
        0,  # editor max tokens: an empty box
        "standard",  # editor style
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
) -> None:
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "planner/model", "writer/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
        None, False, "", *["(default)"] * 3, None, "standard", *["(default)"] * 3, *NOIR_GUIDANCE,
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

    assert form["lore"] == NO_SETTING  # no setting

    infos = handler(app, "update_default_infos")("p/model", "w/model")
    assert [info["info"] for info in infos] == [
        "(default) = p/model",
        "(default) = test/other (from config)",
        "(default) = w/model",
    ]


LORE_STEP_CONFIG = MINIMAL_CONFIG.replace(
    "  chapters:\n", "  lore_brief:\n    type: lore\n  chapters:\n"
)


def start_with_lore(app: gr.Blocks, workspace: Workspace, setting_id: str) -> str:
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
        None, False, setting_id, *["(default)"] * 3, None, "standard",
        *["(default)"] * len(workspace.config.steps),  # each step's model
        *NOIR_GUIDANCE,
    )  # fmt: skip
    return run_id


def save_setting(
    app: gr.Blocks, name: str, folder: str = "", glossary: str = "", canon: str = ""
) -> str:
    """Save a new setting in the Lore tab; returns its id."""
    _list, ids, _new_story, editing, *_ = handler(app, "save_setting")(
        None, NO_SETTING, name, folder, glossary, canon
    )
    assert editing in ids
    return editing


def pick_setting(app: gr.Blocks, repo: Repository, setting_id: str) -> list[Any]:
    """Choose a setting's row in the Lore tab's list."""
    ids = [s.id for s in repo.list_settings()]
    return handler(app, "select_setting")(ids, select(ids.index(setting_id), 0))


def test_generate_in_a_setting(repo: Repository, jobs: JobManager, tmp_path: Path) -> None:
    lore = tmp_path / "lore"
    lore.mkdir()
    (lore / "index.md").write_text("# The World\n\nIt is hidden.")
    prompts = {**MINIMAL_PROMPTS, "lore_brief": "Brief the lore."}
    workspace = load_workspace(
        write_workspace(tmp_path / "ws", config=LORE_STEP_CONFIG, prompts=prompts)
    )
    app = build_app(workspace, repo, jobs)
    # relative to config.yaml's folder
    setting_id = save_setting(app, "World", "../lore", "./glossary.md", "The sea is sweet.")

    # from the files' sizes; the glossary it names isn't there
    assert handler(app, "show_lore")(setting_id) == (
        "*1 files, its canon: ~1K tokens.* *No glossary at `./glossary.md`: the editor won't "
        "get glossary entries.*"
    )
    (lore / "glossary.md").write_text("### Veil\n\nWhat hides the world.")
    assert handler(app, "show_lore")(setting_id) == "*2 files, its canon: ~1K tokens.*"
    assert handler(app, "show_lore")(NO_SETTING) == ""
    run_id = start_with_lore(app, workspace, setting_id)
    jobs.wait(run_id, timeout=10)
    run = repo.get_run(run_id)
    assert run is not None and run.lore is not None
    assert (run.lore.name, run.lore.path) == ("World", str(lore))  # without the `..`
    assert run.lore.setting_id == setting_id
    assert [path for path, _ in run.lore.files] == ["glossary.md", "index.md", "canon.md"]
    assert [term.name for term in run.lore.glossary] == ["Veil"]
    prompt = repo.get_steps(run_id)[0].step.prompt
    assert "It is hidden." in prompt and "The sea is sweet." in prompt
    assert "Lore brief" in [r.step.label for r in repo.get_steps(run_id)]
    # the run's lore isn't listed, but its view has it
    assert (
        f"*Lore: World, 2 files from `{lore}` and its canon (" in rendered(app, run_id)["summary"]
    )
    # reusing the run chooses its setting again, read again when the story starts
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["lore"] == setting_id

    # once the setting's deleted, Reuse chooses none, and says so
    repo.delete_setting(setting_id)
    with pytest.warns(UserWarning, match="This story's setting, World, isn't in the Lore tab"):
        form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["lore"] == NO_SETTING
    with pytest.raises(gr.Error, match="That setting no longer exists"):
        start_with_lore(app, workspace, setting_id)
    # one made again with its name is found by it
    again = save_setting(app, "world", canon="Canon.")
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["lore"] == again


def test_reusing_an_older_story_finds_its_setting_by_name(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    run_id = create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    setting_id = save_setting(app, "World", canon="Canon.")
    with sqlite3.connect(repo.path) as conn:  # as config.yaml's `lore` list wrote it
        conn.execute(
            "INSERT INTO run_lore (run_id, lore_json) VALUES (?, ?)",
            (run_id, '{"path": "/w", "files": [], "glossary": [], "name": "World"}'),
        )
    form = unpack_form(handler(app, "select_in_table")([run_id], select(0, 0)))
    assert form["lore"] == setting_id


def test_a_setting_folder_that_isnt_there(
    repo: Repository, jobs: JobManager, tmp_path: Path
) -> None:
    prompts = {**MINIMAL_PROMPTS, "lore_brief": "Brief the lore."}
    workspace = load_workspace(
        write_workspace(tmp_path / "ws", config=LORE_STEP_CONFIG, prompts=prompts)
    )
    app = build_app(workspace, repo, jobs)
    setting_id = save_setting(app, "World", "../lore")
    missing = tmp_path / "lore"
    assert handler(app, "show_lore")(setting_id) == f"*Lore folder not found: {missing}*"
    with pytest.raises(gr.Error, match="Lore folder not found"):
        start_with_lore(app, workspace, setting_id)


def test_the_setting_dropdown_is_only_shown_with_a_setting(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    app = build_app(workspace, repo, jobs)
    (dropdown,) = [b for b in app.blocks.values() if getattr(b, "label", None) == "Setting"]
    assert isinstance(dropdown, gr.Dropdown)
    assert (dropdown.visible, dropdown.value) == (False, NO_SETTING)
    # saving one in the Lore tab shows it, with the setting, keeping the form's choice
    _list, _ids, new_story, *_ = handler(app, "save_setting")(
        None, NO_SETTING, "World", "", "", "C."
    )
    assert (new_story.visible, new_story.value) == (True, NO_SETTING)
    assert [name for name, _ in new_story.choices] == ["None", "World"]


def test_a_setting_needs_a_lore_step(repo: Repository, jobs: JobManager, tmp_path: Path) -> None:
    workspace = load_workspace(write_workspace(tmp_path / "ws"))
    app = build_app(workspace, repo, jobs)
    setting_id = save_setting(app, "World", canon="# The World")
    with pytest.raises(gr.Error, match="no `type: lore` step"):
        start_with_lore(app, workspace, setting_id)


class TestLoreTab:
    def test_names_are_unique_and_needed(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        app = build_app(workspace, repo, jobs)
        save_setting(app, "World", canon="C.")
        with pytest.raises(gr.Error, match="already a setting called 'World'"):
            save_setting(app, "world", canon="C.")
        with pytest.raises(gr.Error, match="Give the setting a name"):
            save_setting(app, " ", canon="C.")

    def test_editing_renames_and_deleting_clears(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        app = build_app(workspace, repo, jobs)
        setting_id = save_setting(app, "World", canon="C.")
        form = pick_setting(app, repo, setting_id)
        assert form[:5] == [setting_id, "World", "", "", "C."]
        assert (form[10], form[11].visible) == ("### Editing World", True)

        # Copy as new: a new setting's form, as the copy
        copy = handler(app, "copy_setting")(setting_id)
        assert copy[:5] == [None, "World (copy)", "", "", "C."]
        assert (copy[8].visible, copy[10]) == (False, "### New setting, copied from World")
        assert handler(app, "new_setting")()[10] == "### New setting"

        handler(app, "save_setting")(setting_id, setting_id, "Earth", "", "", "D.")
        assert [(s.id, s.name, s.canon) for s in repo.list_settings()] == [
            (setting_id, "Earth", "D.")
        ]
        setting_list, _ids, new_story, editing, *_ = handler(app, "delete_setting")(
            setting_id, setting_id
        )
        assert setting_list["data"] == []
        assert (editing, new_story.value, new_story.visible) == (None, NO_SETTING, False)
        assert repo.list_settings() == []


def unpack_form(values: list[Any]) -> dict[str, Any]:
    """select_in_table's outputs: selection, tabs, then the New story form's fields."""
    selected, tabs, planner, writer, genre, story_genre, background, prompt, *rest = values
    n_chapters, _words, temp, *rest = rest
    _min_p, _max_tokens, mode, use_editor, editor_model, previous, sees_all, lore, *rest = rest
    planner_reasoning, writer_reasoning, editor_reasoning, editor_max_tokens, *rest = rest
    editor_style, *per_step = rest
    *per_step, stories, _listed, stories_for = per_step
    return {
        "reasoning": (planner_reasoning, writer_reasoning, editor_reasoning),
        "editor_max_tokens": editor_max_tokens,
        "editor_style": editor_style,
        "mode": mode,
        "use_editor": use_editor,
        "editor_model": editor_model,
        "previous_story": previous,
        "writer_sees_all": sees_all,
        "lore": lore.value,  # its choices read afresh, e.g. added in another browser tab
        "stories": stories,  # the setting's stories' additions read, ticked as it read them
        "stories_for": stories_for,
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
) -> None:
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
) -> None:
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
    new_story[16] = form["lore"]
    _tabs, run_id, _ = handler(app, "start_run")(*new_story)
    jobs.wait(run_id, timeout=10)
    run = repo.get_run(run_id)
    assert run is not None
    assert (run.genre_id, run.genre_name) == (NOIR.id, "Noir")
    assert run.genre_guidance == NOIR.guidance
    assert run.settings.n_chapters == 4 != gen.n_chapters  # the reused story's


def test_reuse_carries_over_a_story_from_before_genre_ids(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    app = app_with_finished_run(repo, workspace, jobs)
    with sqlite3.connect(repo.path) as conn:
        conn.execute("UPDATE runs SET genre_id = NULL")
    form = unpack_form(handler(app, "select_in_table")(["run1"], select(0, 0)))
    assert form["story_genre"] == StoryGenre(None, "Noir", "Noir", tuple(NOIR.guidance.items()))
    assert form["genre"].value == STORY_GENRE


def test_changing_to_and_from_the_storys_genre(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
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
) -> None:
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


def test_a_sequels_writer_sees_all_is_changed_in_step_settings(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    previous = PreviousStory("The Last Witness", ("Chapter one.",), run_id="old", planning=())
    create_run(repo, workspace, "plain")
    repo.create_run(
        NewRun(
            id="sequel",
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=dict(NOIR.guidance),
            story_prompt="What came next.",
            settings=workspace.config.run_defaults,
            mode="interactive",
            previous_story=previous,
        ),
        plan_steps(
            workspace,
            genre_name="Noir",
            story_prompt="What came next.",
            planner_model="run/model",
            writer_model="run/model",
            settings=workspace.config.run_defaults,
            previous_story=previous,
        ),
    )
    app = build_app(workspace, repo, jobs)
    assert not handler(app, "sees_all_setting")("plain").visible  # not a sequel
    box = handler(app, "sees_all_setting")("sequel")
    assert box.visible and box.value is False
    with pytest.raises(gr.Error, match="once nothing is running"):  # still pending
        handler(app, "set_sees_all")("sequel", True)
    repo.set_status("sequel", "awaiting_review")
    repo.set_status("plain", "awaiting_review")
    with pytest.raises(gr.Error, match="isn't a sequel"):
        handler(app, "set_sees_all")("plain", True)

    handler(app, "set_sees_all")("sequel", True)
    run = repo.get_run("sequel")
    assert run is not None and run.previous_story is not None
    # the change is recorded, for what each chapter saw
    assert replace(run.previous_story, changes=()) == replace(previous, writer_sees_all=True)
    assert [sees_all for _, sees_all in run.previous_story.changes] == [True]
    chapter = next(r for r in repo.get_steps("sequel") if r.step.kind == "chapter")
    assert sees_full_previous_story(
        repo.get_steps("sequel"), chapter.step.index, run.previous_story
    )
    assert handler(app, "sees_all_setting")("sequel").value is True

    handler(app, "set_sees_all")("sequel", False)
    run = repo.get_run("sequel")
    assert run is not None and run.previous_story is not None
    assert replace(run.previous_story, changes=()) == previous
    assert [sees_all for _, sees_all in run.previous_story.changes] == [True, False]
    # Reuse starts a new story: the changes were this one's
    form = unpack_form(handler(app, "select_in_table")(["sequel"], select(0, 0)))
    assert form["previous_story"] == previous


def test_sequel_carries_the_outputs_of_sequel_context_steps(
    tmp_path: Path, repo: Repository
) -> None:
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
) -> None:
    app = app_with_finished_run(repo, workspace, jobs)
    write_chapters(repo, 4)
    values = handler(app, "select_in_table")(["run1"], select(0, 1))[2:]
    values[2] = values[2].value  # the genre: the story's
    values[16] = values[16].value  # the setting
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
) -> None:
    create_run(repo, workspace)
    app = build_app(workspace, repo, jobs)
    assert handler(app, "force_render")(None)[1]["data"][0][1] == ""

    with pytest.warns(UserWarning, match="no synopsis or author's notes"):
        values = handler(app, "select_in_table")(["run1"], select(0, 1))
    assert all(value == gr.update() for value in values)


def test_clicking_other_cells_selects_the_run(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    create_run(repo, workspace)
    select_in_table = handler(build_app(workspace, repo, jobs), "select_in_table")
    selected, tabs, *form = select_in_table(["run1"], select(0, 2))
    assert selected == "run1"
    assert tabs == gr.update()
    assert all(value == gr.update() for value in form)


def test_workspace_shows_title_and_teaser(
    repo: Repository, title_workspace: Workspace, jobs: JobManager
) -> None:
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
    ) -> None:
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        repo.set_status("run1", "running")
        assert not complete_button(app).visible
        finish_run(repo)
        assert not complete_button(app).visible

    def test_finishes_a_cancelled_run(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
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
    ) -> None:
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
    ) -> None:
        create_run(repo, title_workspace)
        finish_run(repo)
        button = complete_button(build_app(title_workspace, repo, jobs))
        assert (button.visible, button.value) == (True, "Continue (redo Title)")


class TestResolveTheme:
    @pytest.mark.parametrize("name", [None, "", "  "])
    def test_unset_means_gradio_default(self, name: str | None) -> None:
        assert resolve_theme(name) is None

    @pytest.mark.parametrize(("name", "cls"), [("soft", gr_themes.Soft), ("Neon", gr_themes.Neon)])
    def test_builtin_names_any_case(self, name: str, cls: type[gr_themes.Base]) -> None:
        assert type(resolve_theme(name)) is cls

    def test_hub_theme_passed_through(self) -> None:
        assert resolve_theme("gstaff/xkcd") == "gstaff/xkcd"

    def test_unknown_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown theme 'sofft'"):
            resolve_theme("sofft")


def test_escaped_slot_gets_no_guidance_box(tmp_path: Path) -> None:
    prompts = {**MINIMAL_PROMPTS, "plan": "Make the plan. Literal: {{genre_guidance}}"}
    workspace = load_workspace(write_workspace(tmp_path, prompts=prompts))
    assert "plan" not in dict(_guidance_slots(workspace))
    assert "brainstorm" in dict(_guidance_slots(workspace))


def test_generate_with_interactive_mode_and_editor(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    start_run = handler(build_app(workspace, repo, jobs), "start_run")
    gen = workspace.config.run_defaults
    ids: list[str] = []
    for editor_choice in ("(default)", "ed/model"):
        _tabs, run_id, _ = start_run(
            "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
            gen.temperature, gen.min_p, gen.max_tokens, "interactive", True, editor_choice,
            None, False, "",
            *["(default)"] * 3, None, "standard", *["(default)"] * 3, *NOIR_GUIDANCE,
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


def test_generate_with_reasoning_efforts(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    app = build_app(workspace, repo, jobs)
    gen = workspace.config.run_defaults
    _tabs, run_id, _ = handler(app, "start_run")(
        "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
        gen.temperature, gen.min_p, gen.max_tokens, "interactive", True, "ed/model",
        None, False, "", "high", "(default)", "none", 3000, "deslop", *["(default)"] * 3,
        *NOIR_GUIDANCE,
    )  # fmt: skip
    jobs.wait(run_id, timeout=10)

    run = repo.get_run(run_id)
    assert run is not None and run.editor is not None
    assert (run.settings.planner_reasoning, run.settings.writer_reasoning) == ("high", None)
    assert run.editor.settings.reasoning == "none"
    assert run.editor.settings.max_tokens == 3000  # its own, not the story's
    assert run.editor.style == "deslop"
    assert run.editor.instructions == "De-slop this Noir chapter."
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
    assert form["editor_style"] == "deslop"

    with pytest.raises(gr.Error, match="Unknown reasoning effort"):
        handler(app, "start_run")(
            "run/model", "run/model", NOIR.id, None, "", NOIR_PROMPT, 3, gen.words_per_chapter,
            gen.temperature, gen.min_p, gen.max_tokens, "one-shot", False, "(default)",
            None, False, "", "extreme", "(default)", "(default)", None, "standard",
            *["(default)"] * 3,
            *NOIR_GUIDANCE,
        )  # fmt: skip


def test_a_model_takes_only_its_reasoning_efforts(repo: Repository, tmp_path: Path) -> None:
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
                None, False, "", "high", "(default)", "(default)", None, "standard",
            *["(default)"] * 3,
                *NOIR_GUIDANCE,
            )  # fmt: skip
        assert repo.list_runs() == []

        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm, on run/model, in review
        save = handler(app, "save_settings")
        save("run1", REVIEWING, None, None, None, None, None, "high")
        # the step's own reasoning, unless another's chosen
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            regenerate(app, repo, "test/other")
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            save("run1", REVIEWING, "test/other", None, None, None, None, None)
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            save("run1", "plan", None, None, None, None, None, "high")
        with pytest.raises(gr.Error, match="test/other takes reasoning none, low, not high"):
            send(app, SUGGEST_EDITS, [1], "Hi.", "test/other", "high")
        assert repo.get_rounds("run1") == []
        assert repo.get_steps("run1")[0].step.model_id == "run/model"  # nothing changed
        steps = repo.get_steps("run1")
        assert [r.step.model_id for r in steps[:2]] == ["run/model", "test/other"]
        assert steps[1].step.settings.reasoning is None
        save("run1", "plan", None, None, None, None, None, "none")
        assert repo.get_steps("run1")[1].step.settings.reasoning == "none"
    finally:
        jobs.shutdown()


# `render`'s outputs, by name, in `view_outputs` order
VIEW = [
    "fingerprint",
    "runs",
    "run_ids",
    "detail",
    "header",
    "continue",
    "stop",
    "retry",
    "delete",
    "confirm_delete",
    "work_header",
    "chat",
    "review_actions",
    "accept",
    "accept_next",
    "accept_finish",
    "cancel",
    "send",
    "contradictions",
    "contradictions_text",
    "settings_panel",
    "settings_steps",
    "settings_btn",
    "rework_step",
    "review_again",
    "fork",
    "revisions",
    "key",
    "ticked",
    "redo",
    "apply",
    "copy",
    "reject",
    "past_round",
    "work_steps",
    "focus",
    "edit_note",
    "edit_step",
    "save_edit",
    "published",
    "fill_titles",
    "chapter_nav",
    "restore_choice",
    "restore",
    "story_dl",
    "planning_dl",
    "bundle_dl",
    "story",
    "planning_key",
    "summary",
    "steps",
]


def rendered(
    app: gr.Blocks,
    run_id: str = "run1",
    *,
    key: str | None = None,
    chosen: list[int] | None = None,
) -> dict[str, Any]:
    """A forced render's outputs, by name; `key`, the edit cards' showing."""
    values = handler(app, "force_render")(run_id, key, None, chosen)
    assert len(values) == len(VIEW)
    return dict(zip(VIEW, values, strict=True))


def review_view(app: gr.Blocks, run_id: str = "run1") -> dict[str, Any]:
    """The review's parts of a forced render."""
    view = rendered(app, run_id)
    return {
        **view,
        "panel": view["review_actions"],
        "review_header": view["work_header"],
        "buttons": (view["send"], view["accept"], view["accept_finish"], view["cancel"]),
        "settings": (
            view["settings_panel"],
            view["settings_steps"]["choices"],
            view["settings_btn"],
        ),
        "rework": (view["rework_step"]["choices"], view["review_again"], view["fork"]),
    }


def send(
    app: gr.Blocks,
    action: str,
    steps: list[int],
    message: str = "",
    model_id: str | None = None,
    reasoning: str | None = None,
    max_tokens: float | None = None,
    temperature: float | None = None,
    min_p: float | None = None,
    run_id: str = "run1",
    editor_style: str = DEFAULT_CHOICE,
) -> str:
    """Send a request from the Write tab: its boxes empty (each the default) unless given."""
    return handler(app, "send_work")(
        run_id,
        action,
        steps,
        message,
        model_id,
        reasoning,
        max_tokens,
        temperature,
        min_p,
        editor_style,
    )


def in_review(repo: Repository, run_id: str = "run1") -> int:
    return next(r.step.index for r in repo.get_steps(run_id) if r.status == "review")


def feedback(app: gr.Blocks, repo: Repository, text: str, run_id: str = "run1") -> str:
    """Rewrite the step in review on `text`."""
    return send(app, REWRITE, [in_review(repo, run_id)], text, run_id=run_id)


def regenerate(app: gr.Blocks, repo: Repository, model_id: str | None = None) -> str:
    return send(app, REGENERATE, [in_review(repo)], "", model_id)


# Step settings' model and settings, empty: each step keeps its own
KEEP = (None,) * 9  # with the editor's model, reasoning and max tokens


class TestReview:
    def test_accepting_the_last_step_says_the_story_is_finished(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        steps = repo.get_steps("run1")
        for record in steps[:-1]:
            repo.promote_step("run1", record.step.index, output="Done.")
        repo.add_version("run1", steps[-1].step.index, source="writer", model_id="m", output="X.")
        repo.set_step_status("run1", steps[-1].step.index, "review")
        repo.set_status("run1", "awaiting_review")
        assert review_view(build_app(workspace, repo, jobs))["accept_next"] == (
            "Next: the story's finished"
        )

    def test_interactive_run_waits_with_the_review_panel(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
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
        assert view["accept_next"] == "Next: *Plan*"  # under Accept & continue
        assert view["work_steps"]["choices"] == [("Brainstorm (in review)", 1)]
        assert view["focus"] == "run1:1"  # choosing the step in review
        status, attempts, *_tokens_and_seconds, versions, notes = view["steps"]["data"][0][3:]
        assert (status, attempts, versions, notes) == ("review", 1, "writer", "")
        assert view["steps"]["headers"][5:9] == ["In tokens", "Cached", "Provider", "Out tokens"]

    def test_the_request_starts_from_the_steps_own_model_and_settings(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        assert handler(app, "reset_work")("run1")["value"] == [1]
        defaults = handler(app, "work_defaults")
        model, reasoning, max_tokens, temperature, min_p, note = defaults("run1", REWRITE, [1])
        assert (model, reasoning, max_tokens, temperature, min_p) == (
            "run/model",
            "(default)",
            0,  # no limit
            0.7,
            0.1,
        )
        assert "replies with the whole step" in note
        assert defaults("run1", SUGGEST_EDITS, [1])[:3] == ("run/model", "(default)", 0)

    def test_feedback_then_accept_then_finish(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)

        with pytest.raises(gr.Error, match="Write what should change first"):
            feedback(app, repo, "  ")
        assert feedback(app, repo, " Darker. ") == ""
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

    def test_the_editor_without_the_storys_tells_it_the_context_name(
        self, repo: Repository
    ) -> None:
        workspace = load_workspace(write_workspace(repo.path.parent / "ws"))
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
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
            send(app, EDITOR, [3])
            jobs.wait("run1", timeout=10)
            [(_model, messages)] = llm.editor_calls
            assert "Edit this hardboiled noir chapter." in str(messages)
        finally:
            jobs.shutdown()

    def test_rewrite_with_another_model_and_settings(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        with pytest.raises(gr.Error, match="Temperature goes from 0 to 2"):
            send(app, REWRITE, [1], "Darker.", temperature=3)
        send(app, REWRITE, [1], "Darker.", "test/other", "high", 2500, 0.2, 0.3)
        jobs.wait("run1", timeout=10)

        brainstorm = repo.get_steps("run1")[0]
        assert brainstorm.versions[-1].model_id == "test/other"
        s = brainstorm.step.settings
        assert (brainstorm.step.model_id, s.reasoning, s.max_tokens, s.temperature, s.min_p) == (
            "test/other",
            "high",
            2500,
            0.2,
            0.3,
        )
        assert s.extras == workspace.config.models["test/other"]
        assert brainstorm.versions[-1].output == "[test/other] Revise it: Darker."

    def test_accept_has_the_editor_propose_edits_to_decide_on(
        self, repo: Repository, workspace: Workspace
    ) -> None:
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
            assert not rendered(app)["apply"].visible
            defaults = handler(app, "work_defaults")
            assert defaults("run1", EDITOR, [3])[0] == "ed/model"  # the chapter's editor

            # another editor model for this chapter (Step settings), then Accept
            save = handler(app, "save_settings")
            save("run1", REVIEWING, *KEEP[:6], "other/ed", None)
            assert defaults("run1", EDITOR, [3])[0] == "other/ed"
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            view = rendered(app)
            assert (view["key"], view["ticked"]) == ("run1:1", [1, 2])
            assert view["apply"].visible and view["apply"].value == "Apply ticked & accept"
            assert not view["accept"].interactive  # Accept waits for the decision
            assert "then it's accepted and the story carries on" in view["work_header"]
            assert [model for model, _ in llm.editor_calls] == ["other/ed"]

            with pytest.raises(gr.Error, match="out of date"):  # e.g. from a stale tab
                handler(app, "apply_ticked")("run1", "run1:0", [2])
            handler(app, "apply_ticked")("run1", "run1:1", [2])
            jobs.wait("run1", timeout=10)
            chapter1, chapter2 = repo.get_steps("run1")[2:4]
            assert (chapter1.status, chapter1.output) == ("done", "[run/model] Write CHAPTER 1.")
            assert [e.status for e in repo.get_rounds("run1")[0].edits] == ["rejected", "applied"]
            assert chapter2.status == "review"

            # the next chapter starts from the story's editor; Editor, then Reject all
            assert defaults("run1", EDITOR, [4])[0] == "ed/model"
            send(app, EDITOR, [4])
            jobs.wait("run1", timeout=10)
            key = rendered(app)["key"]
            handler(app, "reject_all")("run1", key)
            chapter2 = repo.get_steps("run1")[3]
            assert chapter2.status == "review"  # not asked to accept
            assert chapter2.versions[-1].output == "[run/model] Write chapter 2."
            chat = review_view(app)["chat"]
            rejected = (
                "Editor pass (ed/model): Chapter 2\n\n"
                "- #1 Chapter 2: Tense. ✖️\n- #2 Chapter 2: Loud. ✖️"
            )
            assert any(m["content"] == rejected for m in chat)
            assert chat[-2]["content"] == "No edits applied."

            # the request's own model and settings are for that pass only
            send(app, EDITOR, [4], "Watch the tense.", " pass/ed ", "high", 2500)
            jobs.wait("run1", timeout=10)
            current = repo.get_rounds("run1")[-1]
            assert (current.model_id, current.reasoning, current.max_tokens, current.request) == (
                "pass/ed",
                "high",
                2500,
                "Watch the tense.",
            )
            assert llm.editor_calls[-1][0] == "pass/ed"
            assert repo.get_steps("run1")[3].editor is None  # the chapter's stays the story's
            assert defaults("run1", EDITOR, [4])[0] == "ed/model"
            handler(app, "reject_all")("run1", rendered(app)["key"])

            # Accept doesn't run it again over its own version
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            assert len(llm.editor_calls) == 3
            assert repo.get_steps("run1")[3].status == "done"
        finally:
            jobs.shutdown()

    def test_retry_an_accepts_editor_pass_after_an_http_error(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        attempts = 0

        def edits(_message: str) -> Edits:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(402, "ed/model")
            return []

        llm = FakeLLM(edits=edits)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            for _ in range(2):
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            chapter = repo.get_steps("run1")[2]
            assert chapter.status == "review" and chapter.accepting
            view = rendered(app)
            assert view["retry"].visible and view["retry"].interactive

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            assert repo.get_steps("run1")[2].status == "done"
            assert repo.get_steps("run1")[3].status == "review"
            assert not rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_another_request_clears_kept_accepting(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        def edits(_message: str) -> Edits:
            raise ModelHTTPError(402, "ed/model")

        llm = FakeLLM(edits=edits)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive", editor=make_editor(workspace))
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            for _ in range(2):
                handler(app, "accept_review")("run1")
                jobs.wait("run1", timeout=10)

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            assert repo.get_steps("run1")[2].accepting

            # instead of Retry, ask the chat: the chapter isn't accepted on afterwards
            send(app, SUGGEST_EDITS, [3], "Tighten.", "rev/model")
            jobs.wait("run1", timeout=10)
            chapter = repo.get_steps("run1")[2]
            assert (chapter.status, chapter.accepting) == ("review", False)
            assert not rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_ask_the_editor_again_for_some_of_its_edits(
        self, repo: Repository, workspace: Workspace
    ) -> None:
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
            view = rendered(app)
            assert (view["key"], view["ticked"], view["redo"]) == ("run1:1", [1, 2], {})

            handler(app, "apply_ticked")("run1", "run1:1", [1], {2: " Too loud. "})
            jobs.wait("run1", timeout=10)
            chapter1 = repo.get_steps("run1")[2]
            assert chapter1.status == "review"  # accepting waits for the edit asked again
            asked, again = repo.get_rounds("run1")
            assert [(e.status, e.comment) for e in asked.edits] == [
                ("applied", None),
                ("redo", "Too loud."),
            ]
            assert chapter1.latest_text == "[run/model] Wrote chapter 1."
            assert (again.kind, again.redo_of) == ("editor", 1)
            assert again.request is not None and again.request.endswith(
                "### 1. Chapter 1: Loud.\n\nMy comment: Too loud.\n\n"
                "Passage:\n> chapter\n\nProposed:\n> CHAPTER"
            )
            # the same editor, on the text with the ticked edit applied, asked for these only
            model_id, messages = llm.editor_calls[-1]
            assert model_id == "ed/model"
            assert user_prompts(messages)[-1].endswith(
                "# Chapter 1: edit this chapter\n\n[run/model] Wrote chapter 1."
                f"\n\n# Edits to redo\n\n{again.request}\n\n{REDO_ONLY}"
            )
            view = rendered(app)
            assert (view["key"], view["ticked"], view["redo"]) == ("run1:2", [1], {})
            assert view["apply"].value == "Apply ticked & accept"
            chat = review_view(app)["chat"]
            assert (chat[-2]["role"], chat[-2]["content"]) == ("user", again.request)

            handler(app, "apply_ticked")("run1", "run1:2", [1])
            jobs.wait("run1", timeout=10)
            chapter1 = repo.get_steps("run1")[2]
            assert (chapter1.status, chapter1.output) == ("done", "[run/model] Wrote Chapter 1.")
        finally:
            jobs.shutdown()

    def test_suggest_edits_to_the_step_in_review(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        reply: Reply = {
            "message": "Darkened the opening.",
            "edits": [
                {
                    "part": "Brainstorm",
                    "find": "[run/model] Genre",
                    "replace": "GENRE",
                    "reason": "R.",
                }
            ],
        }
        llm = FakeLLM(revise=lambda _m: reply)
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive")
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)
            app = build_app(workspace, repo, jobs)
            send(app, SUGGEST_EDITS, [1], "Darker, cheaply.", "rev/model", None, 3000, 0.2)
            jobs.wait("run1", timeout=10)
            (current,) = repo.get_rounds("run1")
            assert (current.model_id, current.targets, current.max_tokens, current.temperature) == (
                "rev/model",
                [1],
                3000,
                0.2,
            )
            view = review_view(app)
            assert view["key"] == "run1:1" and not view["accept"].interactive
            assert [(m["role"], m["content"]) for m in view["chat"][-2:]] == [
                ("user", "Darker, cheaply."),
                ("assistant", "Darkened the opening.\n\n- #1 Brainstorm: R. •"),
            ]
            assert not llm.calls[1:]  # no rewrite of the whole step

            handler(app, "apply_ticked")("run1", "run1:1", [1])
            brainstorm = repo.get_steps("run1")[0]
            assert (brainstorm.status, brainstorm.output) == ("review", None)
            assert brainstorm.latest_text is not None
            assert brainstorm.latest_text.startswith("GENRE: Noir")
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            brainstorm = repo.get_steps("run1")[0]
            assert brainstorm.status == "done"
            assert brainstorm.output is not None and brainstorm.output.startswith("GENRE")
        finally:
            jobs.shutdown()

    def test_accept_during_feedback_is_rejected(
        self,
        repo: Repository,
        workspace: Workspace,
        jobs: JobManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        # hold Rewrite after its check, while accept is clicked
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

        revising = threading.Thread(target=lambda: feedback(app, repo, "Darker."))
        revising.start()
        assert checked.wait(timeout=10)
        accepting = threading.Thread(target=accept)
        accepting.start()
        accepting.join(timeout=0.2)  # without the lock, it would promote the step here
        release.set()
        revising.join(timeout=10)
        accepting.join(timeout=10)
        jobs.wait("run1", timeout=10)

        assert [e.message for e in errors] == ["This run isn't waiting for review"]
        step = repo.get_steps("run1")[0]
        assert (step.status, step.versions[-1].output) == (
            "review",
            "[run/model] Revise it: Darker.",
        )

    def test_each_kind_of_request_has_a_switch_and_regenerate_greys_out_the_message(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        choose = handler(build_app(workspace, repo, jobs), "choose_action")
        for kind, with_editor, from_text, action in [
            (SUGGEST_EDITS, False, True, SUGGEST_EDITS),
            (SUGGEST_EDITS, True, True, EDITOR),
            (REWRITE, True, True, REWRITE),  # the other kind's switch doesn't count
            (REWRITE, False, False, REGENERATE),
        ]:
            chosen, editor_box, text_box, message = choose(kind, with_editor, from_text)
            assert chosen == action
            # only the kind's own switch can be ticked
            assert (editor_box.interactive, text_box.interactive) == (
                kind == SUGGEST_EDITS,
                kind == REWRITE,
            )
            assert message.interactive is (action != REGENERATE)
        assert choose(REWRITE, False, False)[3].label == "Message (not used by Regenerate)"

    def test_regenerate_with_another_model(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        feedback(app, repo, "Darker.")
        jobs.wait("run1", timeout=10)
        # its Message is greyed out: what's left in it isn't used, and is kept
        assert send(app, REGENERATE, [1], "Darker still.") == "Darker still."
        jobs.wait("run1", timeout=10)
        brainstorm = repo.get_steps("run1")[0]
        assert brainstorm.versions[-1].source == "writer"
        assert all(v.feedback != "Darker still." for v in brainstorm.versions)

        model = next(iter(workspace.config.models))
        assert regenerate(app, repo, f" {model} ") == ""
        jobs.wait("run1", timeout=10)
        view = review_view(app)
        brainstorm = repo.get_steps("run1")[0]
        assert (brainstorm.status, brainstorm.step.model_id) == ("review", model)
        assert brainstorm.step.settings.extras == workspace.config.models[model]
        assert [(m["role"], m["content"]) for m in view["chat"]][5:] == [
            ("user", f"*Write it again with {model}*"),
            ("assistant", f"[{model}] {brainstorm.step.prompt}"),
        ]
        assert all(button.interactive for button in view["buttons"])
        assert view["steps"]["data"][0][2] == model

        # the same model again, by default
        regenerate(app, repo)
        jobs.wait("run1", timeout=10)
        brainstorm = repo.get_steps("run1")[0]
        assert [v.model_id for v in brainstorm.versions][-1] == model
        assert len(brainstorm.versions) == 5  # with the Regenerate above

        handler(app, "accept_finish")("run1")
        jobs.wait("run1", timeout=10)
        with pytest.raises(gr.Error, match="isn't waiting for review"):
            handler(app, "accept_review")("run1")

    def test_rewrite_or_regenerate_a_done_step_puts_it_back_in_review(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        with pytest.raises(gr.Error, match="one step at a time"):
            send(app, REGENERATE, [3, 4])

        send(app, REGENERATE, [3], "", "test/other")
        jobs.wait("run1", timeout=10)
        run = repo.get_run("run1")
        assert run is not None and run.status == "awaiting_review"  # a one-shot run too
        steps = repo.get_steps("run1")
        chapter1 = steps[2]
        assert (chapter1.status, chapter1.step.model_id) == ("review", "test/other")
        assert chapter1.output == "[run/model] Write chapter 1."  # until it's accepted
        assert chapter1.latest_text == "[test/other] Write chapter 1."
        assert [r.status for r in steps[3:]] == ["done", "done"]  # the steps after it kept
        with pytest.raises(gr.Error, match="Accept or cancel Chapter 1 first"):
            send(app, REWRITE, [4], "Shorter.")

        handler(app, "accept_review")("run1")
        jobs.wait("run1", timeout=10)
        run = repo.get_run("run1")
        assert run is not None and run.status == "completed"
        assert repo.get_steps("run1")[2].output == "[test/other] Write chapter 1."

        before = repo.get_steps("run1")[4].output
        send(app, REWRITE, [5], "Shorter.")
        jobs.wait("run1", timeout=10)
        chapter3 = repo.get_steps("run1")[4]
        assert (chapter3.status, chapter3.versions[-1].feedback) == ("review", "Shorter.")
        handler(app, "cancel_review")("run1")  # it keeps the text it had
        chapter3 = repo.get_steps("run1")[4]
        assert (chapter3.status, chapter3.output) == ("done", before)

    def test_restore_brings_a_version_back_with_its_feedback_and_model(
        self, repo: Repository
    ) -> None:
        workspace = load_workspace(write_workspace(repo.path.parent / "ws"))
        llm = FakeLLM()
        jobs = JobManager(repo, llm, max_concurrent=1)
        try:
            create_run(repo, workspace, mode="interactive")
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)  # brainstorm v1, on run/model
            app = build_app(workspace, repo, jobs)

            def restore(version: int | None, steps: list[int] | None = None) -> None:
                handler(app, "restore_version")("run1", steps, version)

            with pytest.raises(gr.Error, match="no earlier version"):
                restore(None)
            feedback(app, repo, "Darker.")  # v2
            jobs.wait("run1", timeout=10)
            regenerate(app, repo, "test/other")  # v3
            jobs.wait("run1", timeout=10)
            view = rendered(app)
            assert view["restore_choice"]["choices"] == [
                ("v2 · Revision on feedback (run/model)", 2),
                ("v1 · Writer's draft (run/model)", 1),
            ]
            assert view["restore"].interactive

            # empty: the one before, back on the model that revised it
            restore(None)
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
            feedback(app, repo, "Shorter.")  # v5
            jobs.wait("run1", timeout=10)
            model, messages = llm.calls[-1]
            assert model == "run/model"
            assert sum("Darker." in p for p in user_prompts(messages)) == 1

            # the first draft: the feedback since is dropped
            restore(1)
            with pytest.raises(gr.Error, match="latest version already"):
                restore(6)
            feedback(app, repo, "Longer.")  # v7
            jobs.wait("run1", timeout=10)
            prompts = user_prompts(llm.calls[-1][1])
            assert not any("Darker." in p or "Shorter." in p for p in prompts)

            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)  # the plan, which recalls only the feedback kept
            note = "\n".join(user_prompts(llm.calls[-1][1]))
            assert "Longer." in note and "Darker." not in note
            with pytest.raises(gr.Error, match="no earlier version"):  # the plan's first draft
                restore(None)

            # a done step's: chosen, it goes back in review
            handler(app, "accept_review")("run1")
            jobs.wait("run1", timeout=10)
            handler(app, "cancel_review")("run1")  # chapter 1, never accepted: unwritten
            assert rendered(app, chosen=[1])["restore_choice"]["choices"][0] == (
                "v6 · Restored v1 (run/model)",
                6,
            )
            with pytest.raises(gr.Error, match="Choose the one step"):
                restore(None, [1, 2])
            restore(2, [1])
            brainstorm = repo.get_steps("run1")[0]
            assert (brainstorm.status, brainstorm.versions[-1].restored_from) == ("review", 2)
        finally:
            jobs.shutdown()

    def test_cancel_puts_the_step_back_on_the_model_of_the_text_it_keeps(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm v1, on run/model
        app = build_app(workspace, repo, jobs)
        send(app, REWRITE, [1], "Darker.", "test/other")  # v2, in review, on test/other
        jobs.wait("run1", timeout=10)
        assert repo.get_steps("run1")[0].step.model_id == "test/other"

        handler(app, "cancel_review")("run1")
        brainstorm = repo.get_steps("run1")[0]
        assert brainstorm.output == brainstorm.versions[0].output
        assert brainstorm.step.model_id == "run/model"  # v1's writer, not the cancelled draft's

    def test_cancel_keeps_a_model_chosen_in_review_with_nothing_written(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        handler(app, "review_again")("run1", 1)  # Brainstorm, written on run/model
        handler(app, "save_settings")("run1", REVIEWING, "test/other", *KEEP[1:])

        handler(app, "cancel_review")("run1")
        brainstorm = repo.get_steps("run1")[0]
        assert [v.source for v in brainstorm.versions] == ["writer"]  # nothing to undo
        assert brainstorm.step.model_id == "test/other"  # the user's choice, kept

    def test_cancel_stays_on_the_drafts_model_if_its_writers_wont_take_the_effort(
        self, repo: Repository, tmp_path: Path
    ) -> None:
        config = MINIMAL_CONFIG.replace("models:\n", "models:\n  run/model:\n    efforts: [low]\n")
        workspace = load_workspace(write_workspace(tmp_path, config=config))
        jobs = JobManager(repo, FakeLLM(), max_concurrent=1)
        try:
            create_run(repo, workspace)
            jobs.submit("run1")
            jobs.wait("run1", timeout=10)  # brainstorm v1, on run/model
            app = build_app(workspace, repo, jobs)
            send(app, REWRITE, [1], "Darker.", "test/other", "high")  # v2, on test/other
            jobs.wait("run1", timeout=10)

            with pytest.warns(UserWarning, match="Brainstorm stays on test/other: run/model"):
                handler(app, "cancel_review")("run1")
            brainstorm = repo.get_steps("run1")[0]
            assert brainstorm.output == brainstorm.versions[0].output  # cancelled all the same
            assert brainstorm.step.model_id == "test/other"
        finally:
            jobs.shutdown()

    def test_restoring_a_cancelled_reviews_text_goes_back_to_its_writer(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm v1, on run/model
        app = build_app(workspace, repo, jobs)
        send(app, REWRITE, [1], "Darker.", "test/other")  # v2, in review
        jobs.wait("run1", timeout=10)
        handler(app, "cancel_review")("run1")  # v3: v1's text again, no origin
        send(app, REWRITE, [1], "Shorter.", "test/other")  # v4
        jobs.wait("run1", timeout=10)

        handler(app, "restore_version")("run1", None, 3)
        brainstorm = repo.get_steps("run1")[0]
        assert brainstorm.versions[-1].output == brainstorm.versions[0].output
        assert brainstorm.step.model_id == "run/model"  # v1's writer, not the cancelled draft's

    def test_a_restored_editor_version_isnt_edited_again_on_accept(self, repo: Repository) -> None:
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
            send(app, EDITOR, [3])
            jobs.wait("run1", timeout=10)
            handler(app, "apply_ticked")("run1", rendered(app)["key"], [1])  # v2, the editor's
            feedback(app, repo, "Darker.")  # v3
            jobs.wait("run1", timeout=10)

            handler(app, "restore_version")("run1", None, 2)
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
    ) -> None:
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
            regenerate(app, repo)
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
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)  # brainstorm in review
        app = build_app(workspace, repo, jobs)
        save, describe = handler(app, "save_settings"), settings_note(app)

        *cleared, note = save("run1", REVIEWING, None, None, None, None, None, "high")
        assert tuple(cleared) == KEEP
        assert note.endswith("reasoning high")
        # kept on another model, whose own setting comes with it for when it's reset
        regenerate(app, repo, "test/other")  # its reasoning box empty: the step's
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
    ) -> None:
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
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        handler(app := build_app(workspace, repo, jobs), "accept_review")("run1")
        jobs.wait("run1", timeout=10)  # brainstorm done, plan in review
        before = repo.get_steps("run1")

        # a temperature and min_p of 0 (an untouched empty box) keep each step's own
        handler(app, "save_settings")("run1", ALL_AHEAD, "test/other", 1200, 0, 0, 0)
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
    ) -> None:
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
    ) -> None:
        clear = handler(build_app(workspace, repo, jobs), "clear_choices")
        # the steps for settings and to fork from, the settings and note, the version to
        # restore, the message, and the past round viewed
        assert clear() == (None, None, *KEEP, "", None, "", None)

    def test_cancel_puts_a_new_step_back_to_be_written_afresh(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        feedback(app, repo, "Darker.")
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
    ) -> None:
        create_run(repo, workspace)
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        accepted = repo.get_steps("run1")[1].output
        handler(app, "review_again")("run1", 2)  # Plan
        feedback(app, repo, "Darker.")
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
    ) -> None:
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
            feedback(app, repo, "Darker.")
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
    ) -> None:
        create_run(repo, workspace, mode="interactive")
        jobs.submit("run1")
        jobs.wait("run1", timeout=10)
        app = build_app(workspace, repo, jobs)
        feedback(app, repo, "Darker.")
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
    ) -> None:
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
    ) -> None:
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
    ) -> None:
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

    def test_the_steps_table_gives_providers_by_session(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        write = repo.add_version
        write("run1", 1, source="writer", model_id="run/model", output="A.", provider="Google")
        write("run1", 2, source="writer", model_id="run/model", output="B.", provider="Google")
        repo.add_feedback("run1", 2, model_id="run/model", feedback="More.", prompt="More.")
        repo.fill_version("run1", 2, 2, output="B, more.", provider="Google Vertex")
        write("run1", 3, source="writer", model_id="run/model", output="C.", provider="Google")
        write("run1", 3, source="editor", model_id="ed/model", output="C!", provider="Anthropic")
        rows = review_view(build_app(workspace, repo, jobs))["steps"]["data"]

        column = STEP_HEADERS.index("Provider")
        assert [row[column] for row in rows[:3]] == [
            "Google",
            "Google, Google Vertex",  # one session, two providers: rerouted
            "run/model: Google\neditor ed/model: Anthropic",  # the writer's and the editor's
        ]

    def test_editor_versions_in_the_chat(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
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
    ) -> None:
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

    def test_review_a_chapter_again_in_place(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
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

            feedback(app, repo, "Darker.")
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

    def test_copy_the_story_as_it_is(self, repo: Repository, title_workspace: Workspace) -> None:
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
    ) -> None:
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


def test_editor_guidance_box_when_its_prompt_has_a_slot(tmp_path: Path) -> None:
    prompts = {**MINIMAL_PROMPTS, "editor": "Edit it.\n\n{genre_guidance}"}
    workspace = load_workspace(write_workspace(tmp_path, prompts=prompts))
    assert dict(_guidance_slots(workspace))["editor"] == "Editor (if on)"


def test_settings_label_names_steps_in_the_story_order(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    steps = repo.get_steps("run1")  # brainstorm, plan, chapters 1–3
    assert _settings_label(steps[2:5]) == "Chapters 1–3"
    assert _settings_label([steps[2], steps[4], steps[1]]) == "Chapter 1, Chapter 3, Plan"
    assert _settings_label(steps[1:]) == "Plan, Chapters 1–3"


def test_an_edits_apply_and_ask_again_boxes_are_exclusive() -> None:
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

    def test_chat_proposes_edits_to_tick_and_apply(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            idle = rendered(app)
            assert idle["send"].interactive
            assert idle["key"] == gr.update()  # still no edits to decide on
            assert not idle["apply"].visible
            assert not idle["review_actions"].visible  # no step in review
            assert idle["work_header"].startswith("Choose the steps and what to do.")
            # a finished story's chapters, by default
            assert handler(app, "reset_work")("run1")["value"] == CHAPTERS

            with pytest.raises(gr.Error, match="Write a message first"):
                send(app, SUGGEST_EDITS, CHAPTERS, " ", "rev/model")
            with pytest.raises(gr.Error, match="Choose the steps"):
                send(app, SUGGEST_EDITS, [], "Past tense.", "rev/model")
            assert send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model") == ""
            jobs.wait("run1", timeout=10)

            view = rendered(app)
            assert (view["key"], view["ticked"]) == ("run1:1", [1, 2])
            assert view["apply"].visible and view["reject"].visible
            assert not view["send"].interactive  # decide on the edits first
            assert "**2 proposed edits** below" in view["work_header"]
            assert [m["role"] for m in view["chat"]] == ["user", "assistant"]
            assert view["chat"][1]["content"] == (
                "Changed the verbs.\n\n- #1 Chapter 1: Past tense. •\n- #2 Chapter 2: Livelier. •"
            )
            with pytest.raises(gr.Error, match="Decide on the proposed edits first"):
                send(app, SUGGEST_EDITS, CHAPTERS, "More.", "rev/model")

            # a render while the same round is pending leaves the cards (and ticks) alone
            same = rendered(app, key="run1:1")
            assert same["key"] == gr.update() and same["ticked"] == gr.update()

            with pytest.raises(gr.Error, match="out of date"):
                handler(app, "apply_ticked")("run1", "run1:0", [1, 2])  # an older round's cards
            handler(app, "apply_ticked")("run1", "run1:1", [2])
            view = rendered(app, key="run1:1")
            assert (view["key"], view["ticked"]) == (None, [])
            assert "[run/model] Penned chapter 2." in view["story"]
            assert "[run/model] Write chapter 1." in view["story"]
            assert view["chat"][1]["content"].endswith("Livelier. ✅")
            assert view["send"].interactive
        finally:
            jobs.shutdown()

    def test_ask_again_sends_edits_back_to_the_chat(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        redone: Reply = {
            "message": "Scrawled it.",
            "edits": [
                {"part": "Chapter 2", "find": "Write", "replace": "Scrawled", "reason": "Rough."}
            ],
        }
        answers = iter([VERB_EDITS, redone])
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: next(answers)))
        try:
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            jobs.wait("run1", timeout=10)
            view = rendered(app)
            assert view["redo"] == {}
            assert "tick **Ask again**" in view["work_header"]

            handler(app, "apply_ticked")("run1", "run1:1", [1], {2: "Rougher."})
            jobs.wait("run1", timeout=10)
            view = rendered(app, key="run1:1")
            assert (view["key"], view["ticked"], view["redo"]) == ("run1:2", [1], {})
            assert "[run/model] Wrote chapter 1." in view["story"]
            # the request asking again is the chat's next message
            assert [m["role"] for m in view["chat"]] == ["user", "assistant"] * 2
            assert view["chat"][1]["content"].endswith("Livelier. 🔁")
            assert "My comment: Rougher." in view["chat"][2]["content"]
            (_first, again) = repo.get_rounds("run1")
            assert [e.edit.replace for e in again.edits] == ["Scrawled"]
        finally:
            jobs.shutdown()

    def test_apply_ticked_to_a_copy(self, repo: Repository, workspace: Workspace) -> None:
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            jobs.wait("run1", timeout=10)
            assert rendered(app)["copy"].visible

            with pytest.raises(gr.Error, match="Tick the edits"):
                handler(app, "apply_ticked_to_copy")("run1", "run1:1", [])
            assert len(repo.list_runs()) == 1
            with pytest.raises(gr.Error, match="out of date"):
                handler(app, "apply_ticked_to_copy")("run1", "run1:0", [2])
            copy_id = handler(app, "apply_ticked_to_copy")("run1", "run1:1", [2])

            # the copy has the edit, decided like Apply ticked would, and its history
            # rendered with the original's cards still showing, which it clears
            copy = rendered(app, copy_id, key="run1:1")
            assert "[run/model] Penned chapter 2." in copy["story"]
            assert "[run/model] Write chapter 1." in copy["story"]
            assert copy["key"] is None and copy["send"].interactive
            assert copy["chat"][1]["content"].endswith("Livelier. ✅")
            (current,) = repo.get_rounds(copy_id)
            assert [e.status for e in current.edits] == ["rejected", "applied"]
            chapter2 = repo.get_steps(copy_id)[3]
            assert [v.source for v in chapter2.versions] == ["writer", "revision"]
            assert f"copy of `{'run1'[:8]}`" in copy["header"]
            assert copy["run_ids"][0] == copy_id  # listed first, as the newest

            # the original is as it was, its edits still to decide on
            view = rendered(app)
            assert view["key"] == "run1:1"
            assert "[run/model] Write chapter 2." in view["story"]
            assert [v.source for v in repo.get_steps("run1")[3].versions] == ["writer"]
        finally:
            jobs.shutdown()

    def test_concurrent_sends_start_one_round(
        self, repo: Repository, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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

            def ask(message: str) -> None:
                try:
                    send(app, SUGGEST_EDITS, CHAPTERS, message, "rev/model")
                except gr.Error as e:
                    errors.append(e)

            first = threading.Thread(target=ask, args=("Past tense.",))
            first.start()
            assert checked.wait(timeout=10)
            second = threading.Thread(target=ask, args=("Also this.",))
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

    def test_a_rounds_own_model_and_settings(self, repo: Repository, workspace: Workspace) -> None:
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _m: VERB_EDITS))
        try:
            defaults = handler(app, "work_defaults")
            # the writer's model, its own reasoning, and no limit (the run has none); the
            # story's temperature and min_p
            assert defaults("run1", SUGGEST_EDITS, CHAPTERS)[:5] == (
                "run/model",
                "(default)",
                0,
                0.7,
                0.1,
            )
            # no editor configured: on the writer's model
            assert defaults("run1", EDITOR, CHAPTERS)[:3] == ("run/model", "(default)", 0)

            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model", "high", 0, 0.3, 0.2)
            jobs.wait("run1", timeout=10)
            handler(app, "reject_all")("run1", "run1:1")
            # a temperature and min_p of 0 (an untouched empty box) keep the default's
            send(app, EDITOR, CHAPTERS, "", "ed/model", "(default)", 5000.0, 0, 0)
            jobs.wait("run1", timeout=10)
            chat, editor = repo.get_rounds("run1")
            assert (editor.temperature, editor.min_p) == (None, None)
            assert (chat.reasoning, chat.max_tokens, chat.temperature, chat.min_p) == (
                "high",
                0,
                0.3,
                0.2,
            )
            assert (editor.model_id, editor.reasoning, editor.max_tokens) == (
                "ed/model",
                None,
                5000,
            )
            assert editor.request is None  # no note
        finally:
            jobs.shutdown()

    def test_editor_pass_then_reject_all(self, repo: Repository, workspace: Workspace) -> None:
        def shout(_m: str) -> list[dict[str, str]]:
            return [{"find": "chapter", "replace": "CHAPTER", "reason": "Emphasis."}]

        app, jobs = self.finished_app(repo, workspace, FakeLLM(edits=shout))
        try:
            with pytest.raises(gr.Error, match="The editor edits chapters"):
                send(app, EDITOR, [2, 3], "", "ed/model")
            send(app, EDITOR, [3, 5], "", "ed/model")  # the chapters chosen
            jobs.wait("run1", timeout=10)
            view = rendered(app)
            assert view["ticked"] == [1, 2]
            assert view["chat"][0]["content"].startswith("Editor pass (ed/model): Chapters 1, 3")

            handler(app, "reject_all")("run1", "run1:1")
            (current,) = repo.get_rounds("run1")
            assert [e.status for e in current.edits] == ["rejected"] * 2
            assert current.editor_style is None  # each chapter's editor's own
            assert "CHAPTER" not in rendered(app)["story"]

            send(app, EDITOR, [3], "", "ed/model", editor_style="deslop")
            jobs.wait("run1", timeout=10)
            assert repo.get_rounds("run1")[-1].editor_style == "deslop"
            # Past rounds tells it from a pass in the chapters' own style
            assert _round_title(repo.get_rounds("run1")[-1]) == "Editor pass (deslop)"
            assert _round_title(current) == "Editor pass"
        finally:
            jobs.shutdown()

    def test_regenerate_finalise_after_edits(
        self, repo: Repository, title_workspace: Workspace
    ) -> None:
        llm = title_llm()
        llm.revise = lambda _m: VERB_EDITS
        app, jobs = self.finished_app(repo, title_workspace, llm)
        try:
            with pytest.raises(gr.Error, match="Suggest edits can't edit Title"):
                send(app, SUGGEST_EDITS, [6], "Snappier.", "rev/model")
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            jobs.wait("run1", timeout=10)
            handler(app, "apply_ticked")("run1", "run1:1", [1, 2])
            view = rendered(app)
            assert "choose Finalise and **Regenerate**" in view["work_header"]

            send(app, REGENERATE, [6])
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
            assert "choose Finalise" not in rendered(app)["work_header"]
            # rewritten in place: the first Finalise is still in its history
            title = repo.get_steps("run1")[-1]
            assert (len(title.versions), title.attempts, title.rewrite) == (2, 2, False)
        finally:
            jobs.shutdown()

    def test_retry_a_failed_chat_request(self, repo: Repository, workspace: Workspace) -> None:
        attempts = 0

        def revise(_message: str) -> Reply:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(402, "rev/model")
            return VERB_EDITS

        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=revise))
        try:
            assert not rendered(app)["retry"].visible
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model", "high", 2500, 0.3, 0.2)
            jobs.wait("run1", timeout=10)
            view = rendered(app)
            assert view["retry"].visible and view["retry"].interactive
            (failed,) = repo.get_rounds("run1")
            assert failed.status == "failed" and "ModelHTTPError" in (failed.error or "")

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            rounds = repo.get_rounds("run1")
            assert [r.status for r in rounds] == ["failed", "ready"]
            retried = rounds[-1]
            assert (
                retried.kind,
                retried.model_id,
                retried.request,
                retried.targets,
                retried.reasoning,
                retried.max_tokens,
                retried.temperature,
                retried.min_p,
            ) == (
                "chat",
                "rev/model",
                "Past tense.",
                CHAPTERS,
                "high",
                2500,
                0.3,
                0.2,
            )
            view = rendered(app)
            assert not view["retry"].visible
            assert view["key"] == "run1:2"
        finally:
            jobs.shutdown()

    def test_retry_a_failed_editor_pass(self, repo: Repository, workspace: Workspace) -> None:
        attempts = 0

        def edits(_message: str) -> Edits:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(402, "pass/ed")
            return []

        app, jobs = self.finished_app(repo, workspace, FakeLLM(edits=edits))
        try:
            send(
                app,
                EDITOR,
                [3],
                "Tighten.",
                "pass/ed",
                "high",
                2500,
                0.3,
                0.2,
                editor_style="deslop",
            )
            jobs.wait("run1", timeout=10)
            (failed,) = repo.get_rounds("run1")
            assert failed.status == "failed" and "ModelHTTPError" in (failed.error or "")
            assert rendered(app)["retry"].visible

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            rounds = repo.get_rounds("run1")
            assert [r.status for r in rounds] == ["failed", "done"]
            retried = rounds[-1]
            assert (
                retried.kind,
                retried.model_id,
                retried.request,
                retried.targets,
                retried.reasoning,
                retried.max_tokens,
                retried.temperature,
                retried.min_p,
                retried.editor_style,
            ) == ("editor", "pass/ed", "Tighten.", [3], "high", 2500, 0.3, 0.2, "deslop")
            assert not rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_a_partly_finished_editor_pass_can_still_be_retried(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        attempts = 0

        def edits(_message: str) -> Edits:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelHTTPError(402, "ed/model")
            return []

        app, jobs = self.finished_app(repo, workspace, FakeLLM(edits=edits))
        try:
            repo.review_step("run1", 4)
            send(app, EDITOR, [3, 4], "", "ed/model")
            jobs.wait("run1", timeout=10)
            rounds = repo.get_rounds("run1")
            assert rounds[0].status == "failed" and "ModelHTTPError" in (rounds[0].error or "")
            # the editor left Chapter 2 in review an unchanged editor version
            versions = repo.get_steps("run1")[3].versions
            assert versions[-1].source == "editor"
            assert versions[-1].output == versions[-2].output
            assert rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_retry_a_failed_rewrite(self, repo: Repository, workspace: Workspace) -> None:
        attempts = 0

        def reply(model_id: str, prompt: str) -> str:
            nonlocal attempts
            if prompt.startswith("Revise it:"):
                attempts += 1
                if attempts == 1:
                    raise ModelHTTPError(402, model_id)
            return f"[{model_id}] {prompt}"

        app, jobs = self.finished_app(repo, workspace, FakeLLM(reply=reply))
        try:
            send(app, REWRITE, [3], "Darker.", "rev/model")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and run.status == "failed"
            assert run.error is not None and "ModelHTTPError" in run.error
            view = rendered(app)
            assert view["retry"].visible and view["retry"].interactive

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and run.status == "awaiting_review"
            chapter = repo.get_steps("run1")[2]
            assert chapter.latest_text == "[rev/model] Revise it: Darker."
            assert not rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_no_retry_for_a_stale_round(self, repo: Repository, workspace: Workspace) -> None:
        def revise(_message: str) -> Reply:
            raise ModelHTTPError(402, "rev/model")

        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=revise))
        try:
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            jobs.wait("run1", timeout=10)
            assert rendered(app)["retry"].visible

            send(app, REWRITE, [3], "Darker.", "rev/model")
            jobs.wait("run1", timeout=10)
            assert not rendered(app)["retry"].visible
        finally:
            jobs.shutdown()

    def test_retry_prefers_a_newer_failed_run(self, repo: Repository, workspace: Workspace) -> None:
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _: VERB_EDITS))
        try:
            number = repo.start_round("run1", "chat", "rev/model", request="Past tense.")
            repo.finish_round(
                "run1",
                number,
                status="failed",
                error="ModelHTTPError: status_code: 402, model_name: rev/model",
                retryable=True,
            )
            repo.set_status(
                "run1",
                "failed",
                error="ModelHTTPError: status_code: 402, model_name: run/model",
                retryable=True,
            )

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            run = repo.get_run("run1")
            assert run is not None and run.status == "completed"
            assert len(repo.get_rounds("run1")) == 1
        finally:
            jobs.shutdown()

    def test_retry_prefers_a_newer_failed_round(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=lambda _: VERB_EDITS))
        try:
            repo.set_status(
                "run1",
                "failed",
                error="ModelHTTPError: status_code: 402, model_name: run/model",
                retryable=True,
            )
            with sqlite3.connect(repo.path) as conn:
                conn.execute(
                    "UPDATE runs SET finished_at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
                    ("run1",),
                )
            number = repo.start_round("run1", "chat", "rev/model", request="Past tense.")
            repo.finish_round(
                "run1",
                number,
                status="failed",
                error="ModelHTTPError: status_code: 402, model_name: rev/model",
                retryable=True,
            )

            handler(app, "retry_request")("run1")
            jobs.wait("run1", timeout=10)
            rounds = repo.get_rounds("run1")
            assert [r.status for r in rounds] == ["failed", "ready"]
            assert rounds[-1].request == "Past tense."
            run = repo.get_run("run1")
            assert run is not None and run.status == "failed"
        finally:
            jobs.shutdown()

    def test_no_retry_for_a_refused_request(self, repo: Repository, workspace: Workspace) -> None:
        def refuse(_message: str) -> Reply:
            raise ModelHTTPError(403, "rev/model", body="Request flagged by moderation")

        app, jobs = self.finished_app(repo, workspace, FakeLLM(revise=refuse))
        try:
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            jobs.wait("run1", timeout=10)
            (current,) = repo.get_rounds("run1")
            assert current.status == "failed" and (current.error or "").startswith("refused")
            assert not rendered(app)["retry"].visible
            with pytest.raises(gr.Error, match="no failed request"):
                handler(app, "retry_request")("run1")
        finally:
            jobs.shutdown()

    def test_a_running_revision_can_be_cancelled(
        self, repo: Repository, workspace: Workspace
    ) -> None:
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
            send(app, SUGGEST_EDITS, CHAPTERS, "Past tense.", "rev/model")
            assert started.wait(timeout=10)
            view = rendered(app)
            assert view["stop"].visible and not view["delete"].visible

            handler(app, "stop")("run1")
            jobs.wait("run1", timeout=10)
            (current,) = repo.get_rounds("run1")
            assert (current.status, current.error) == ("failed", "cancelled")
            run = repo.get_run("run1")
            assert run is not None and run.status == "completed"
            view = rendered(app)
            assert not view["stop"].visible and view["delete"].visible
            assert not view["retry"].visible
        finally:
            jobs.shutdown()

    def test_not_while_the_story_is_being_written(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        view = rendered(app)
        assert view["work_header"] == (
            "*Reworking the story is available once nothing is being written; it's pending.*"
        )
        assert not view["send"].interactive
        for action in WORK_ACTIONS:
            with pytest.raises(gr.Error, match="Reworking the story is available once nothing"):
                send(app, action, [1], "Hi.")

    def test_a_stopped_story_can_be_revised_and_complete_waits_for_the_edits(
        self, repo: Repository, workspace: Workspace
    ) -> None:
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
            view = rendered(app)
            assert view["send"].interactive
            assert "**Continue** carries on once you've decided" in view["work_header"]

            send(app, SUGGEST_EDITS, [2], "Change course.", "rev/model")
            jobs.wait("run1", timeout=10)
            assert not rendered(app)["continue"].interactive  # while the edits await
            calls = len(llm.calls)
            with pytest.warns(UserWarning, match="Decide on the proposed edits first"):
                handler(app, "continue_run")("run1")  # refused: nothing written
            assert len(llm.calls) == calls and not jobs.is_active("run1")

            handler(app, "apply_ticked")("run1", "run1:1", [1])
            assert rendered(app)["continue"].interactive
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
    ) -> None:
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

            # it defaults to the planner, and the chapter in review
            assert handler(app, "work_defaults")("run1", SUGGEST_EDITS, [4])[0] == "run/model"
            steps = handler(app, "reset_work")("run1")
            assert steps["choices"] == [
                ("Brainstorm", 1),
                ("Plan", 2),
                ("Chapter 1", 3),
                ("Chapter 2 (in review)", 4),
            ]
            assert steps["value"] == [4]
            with pytest.raises(gr.Error, match="aren't there"):
                send(app, SUGGEST_EDITS, [9], "Change course.", "rev/model")
            send(app, SUGGEST_EDITS, [2], "Change course.", "rev/model")
            jobs.wait("run1", timeout=10)

            view = rendered(app)
            assert view["key"] == "run1:1" and view["apply"].visible
            # reviewing waits for the decision
            assert not view["accept"].interactive
            assert "**1 proposed edits** below" in view["work_header"]
            assert view["work_header"].startswith("### Reviewing *Chapter 2*")
            with pytest.raises(gr.Error, match="Decide on the proposed edits first"):
                handler(app, "accept_review")("run1")

            handler(app, "apply_ticked")("run1", "run1:1", [1])
            view = rendered(app)
            assert view["accept"].interactive
            assert "⚠️ Plan changed after this draft was written" in view["work_header"]
            assert repo.get_steps("run1")[1].output == "[test/other] New."

            regenerate(app, repo)
            jobs.wait("run1", timeout=10)
            assert "changed after this draft" not in rendered(app)["work_header"]
        finally:
            jobs.shutdown()


class TestEditDiffHtml:
    TEXT = "It was late. She let out a breath she didn't know she was holding. The hall was dark."

    def test_before_and_after_with_their_changes_marked(self) -> None:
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

    def test_a_cut_is_marked_in_the_after(self) -> None:
        html = edit_diff_html(self.TEXT, StepEdit(" The hall was dark.", "", ""))
        before, after = html.split('<div class="diff-label">After</div>')
        assert '<del class="diff-del"> The hall was dark.</del>' in before
        assert '<span class="diff-cut">[cut]</span>' in after and "hall" not in after

    def test_escapes_html_and_trims_long_context(self) -> None:
        text = "word " * 100 + "<b>bold</b>" + " word" * 100
        html = edit_diff_html(text, StepEdit("<b>bold</b>", "<i>it</i>", ""))
        assert "<b>" not in html and "&lt;b&gt;" in html and "&lt;i&gt;it" in html
        assert html.count("…") == 4  # both ends of both passages
        assert '<span class="diff-context">…word' in html

    def test_a_title_edit_shows_the_titles_alone(self) -> None:
        html = edit_diff_html(self.TEXT, StepEdit("Rain", "Storm", "", title=True))
        assert "diff-context" not in html and "hall" not in html
        assert '<del class="diff-del">Rain</del>' in html
        assert '<ins class="diff-ins">Storm</ins>' in html
        untitled = edit_diff_html("", StepEdit("", "Storm", "", title=True))
        assert '<del class="diff-del">(untitled)</del>' in untitled


def test_fingerprint_changes_when_a_job_starts_or_stops(
    repo: Repository, workspace: Workspace
) -> None:
    # a revision job leaves the run's status and rows alone, but the view still changes
    create_run(repo, workspace)
    runs = repo.list_runs()
    assert _fingerprint(runs, runs[0], active=True) != _fingerprint(runs, runs[0], active=False)


class TestPastRounds:
    def test_view_reopen_and_restore(self, repo: Repository, workspace: Workspace) -> None:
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

            choices = rendered(app)["past_round"]["choices"]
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
            view = rendered(app)
            assert (view["key"], view["ticked"]) == ("run1:3", [1])
            assert view["chat"][-1]["content"].startswith("Reopened round #1 (a/model)")
            with pytest.raises(gr.Error, match="Decide on the proposed edits first"):
                handler(app, "restore_past")("run1", 2)
            handler(app, "apply_ticked")("run1", "run1:3", [1])
            assert "[run/model] Wrote part 1." in rendered(app)["story"]

            handler(app, "restore_past")("run1", 2)
            story = rendered(app)["story"]
            assert "[run/model] Write chapter 1." in story
            assert view_round("run1", None)[0] == ""  # nothing picked
        finally:
            jobs.shutdown()


CHAPTER_1 = "[run/model] Write chapter 1."


def edit_tab(values: list[Any]) -> dict[str, Any]:
    """The Edit tab's parts of a render."""
    view = dict(zip(VIEW, values, strict=True))
    return {
        "note": view["edit_note"],
        "choices": view["edit_step"]["choices"],
        "save": view["save_edit"],
        "header": view["header"],
        "revisions": view["revisions"],
        "story": view["story"],
        "steps": view["steps"],
    }


def loaded_edit(values: list[Any]) -> dict[str, Any]:
    """`load_edit`'s outputs by name."""
    text, fields, title, teaser, synopsis, notes, chapter_title, loaded = values
    return {
        "text": text,
        "fields": fields,
        "finalise": (title, teaser, synopsis, notes),
        "chapter_title": chapter_title,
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
    ) -> None:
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
        assert loaded == LoadedEdit(step_index=3, text=CHAPTER_1, fields=False)

        save = handler(app, "save_edit")
        with pytest.raises(gr.Error, match="The text is empty"):
            save("run1", loaded, "  ", "", "", "", "")
        assert save("run1", loaded, CHAPTER_1, "", "", "", "") == loaded  # no changes
        assert len(repo.get_steps("run1")[2].versions) == 1

        saved = save("run1", loaded, " My own chapter one. ", "", "", "", "")
        assert saved == loaded._replace(text="My own chapter one.")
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
    ) -> None:
        app = self.finished_app(repo, workspace, jobs)
        loaded = loaded_edit(handler(app, "load_edit")("run1", 3))["loaded"]
        repo.edit_step("run1", 3, output="Changed elsewhere.")  # e.g. edits applied meanwhile
        with pytest.raises(gr.Error, match="Chapter 1 has changed since you opened it"):
            handler(app, "save_edit")("run1", loaded, "Mine.", "", "", "", "")
        assert repo.get_steps("run1")[2].output == "Changed elsewhere."

    def test_not_while_running(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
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
    ) -> None:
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

    def test_title_and_summary_fields(self, repo: Repository, title_workspace: Workspace) -> None:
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
            assert loaded.fields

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

    def test_edit_the_step_in_review_then_accept_it(
        self, repo: Repository, workspace: Workspace
    ) -> None:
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
) -> None:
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


def test_story_tab_links_each_chapter(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    app = build_app(workspace, repo, jobs)
    create_run(repo, workspace)
    assert rendered(app)["chapter_nav"] == ""  # nothing written yet

    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    nav = rendered(app)["chapter_nav"]
    assert nav.startswith('<nav class="chapter-nav"><a href="#" data-chapter="top">Top</a>')
    assert nav.count("data-chapter=") == 4  # Top and 3 chapters
    assert '<a href="#" data-chapter="3">Ch 3</a></nav>' in nav


class TestPublished:
    def test_publishing_marks_the_story_and_puts_it_in_the_library(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
        create_run(repo, workspace)
        app = build_app(workspace, repo, jobs)
        set_published = handler(app, "set_published")
        box = rendered(app)["published"]
        # nothing to read yet
        assert (box.value, box.interactive) == (False, False)
        with pytest.raises(gr.Error, match="once it has a chapter"):
            set_published("run1", True)

        finish_run(repo)
        assert rendered(app)["published"].interactive
        set_published("run1", True)
        view = rendered(app)
        table = view["runs"]
        assert view["published"].value is True
        assert table["data"][0][5] == "📖 run1"
        genre = f"genre/{NOIR.id}"
        assert f'data-nav="{genre}"' in handler(app, "refresh_library")("")
        shelf = f'<div class="reader" data-location="{genre}"></div>'
        assert 'data-nav="story/run1"' in handler(app, "refresh_library")(shelf)

        set_published("run1", False)
        assert rendered(app)["published"].value is False
        assert f'data-nav="{genre}"' not in handler(app, "refresh_library")("")

    def test_the_library_refreshes_where_it_is(
        self, repo: Repository, workspace: Workspace, jobs: JobManager
    ) -> None:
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

    def test_publish_shows_each_step_then_the_url(
        self,
        repo: Repository,
        workspace: Workspace,
        jobs: JobManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        themes: list[str | None] = []

        def fake_publish(
            _repo: Repository, settings: PublishSettings, *, theme: str | None, log: Any
        ) -> Published:
            themes.append(theme)
            log("Building the site")
            log("Deploying")
            return Published(f"https://{settings.project}.pages.dev/", confirmed=True)

        monkeypatch.setattr("longform_writer.ui.publish_library", fake_publish)
        app = build_app(workspace, repo, jobs)

        shown = list(handler(app, "publish_site")())

        assert shown[:2] == ["Building the site…", "Building the site…  \nDeploying…"]
        assert shown[-1] == (
            "Building the site…  \nDeploying…  \n"
            "Published to [https://longform-library.pages.dev/]"
            "(https://longform-library.pages.dev/), behind a password."
        )
        assert themes == [workspace.config.ui.theme]  # the site styled as the app

    def test_publish_says_when_the_password_isnt_confirmed(
        self,
        repo: Repository,
        workspace: Workspace,
        jobs: JobManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_publish(_repo: Repository, settings: PublishSettings, **kw: Any) -> Published:
            kw["log"](
                "Couldn't confirm https://x.pages.dev/ asks for a password: it answered HTTP 403."
            )
            return Published("https://x.pages.dev/", confirmed=False)

        monkeypatch.setattr("longform_writer.ui.publish_library", fake_publish)
        app = build_app(workspace, repo, jobs)

        shown = list(handler(app, "publish_site")())

        assert shown[-1] == (
            "Couldn't confirm https://x.pages.dev/ asks for a password: it answered HTTP 403.  \n"
            "Published to [https://x.pages.dev/](https://x.pages.dev/). Its password isn't "
            "confirmed: check it asks for one in a browser before sharing the URL."
        )
        assert "behind a password" not in shown[-1]

    def test_publish_says_why_it_failed(
        self,
        repo: Repository,
        workspace: Workspace,
        jobs: JobManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fake_publish(*_: Any, **__: Any) -> str:
            raise PublishError("LIBRARY_CREDENTIALS is not set")

        monkeypatch.setattr("longform_writer.ui.publish_library", fake_publish)
        app = build_app(workspace, repo, jobs)

        shown = list(handler(app, "publish_site")())

        assert shown == ["**Not published:** LIBRARY_CREDENTIALS is not set"]


def test_tabs(repo: Repository, workspace: Workspace, jobs: JobManager) -> None:
    app = build_app(workspace, repo, jobs)
    tabs = {b.label: b.id for b in app.blocks.values() if isinstance(b, gr.Tab)}
    assert {name: tabs[name] for name in ("New story", "Workspace", "Library")} == {
        "New story": "new",
        "Workspace": "workspace",
        "Library": "library",
    }


def test_edit_a_chapters_title_by_hand(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    create_run(repo, workspace)
    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    app = build_app(workspace, repo, jobs)
    load, save = handler(app, "load_edit"), handler(app, "save_edit")

    shown = load("run1", 3)
    assert shown[6].visible and shown[6].value == ""
    loaded = shown[-1]
    assert loaded.chapter_title is None
    prose = loaded.text

    saved = save("run1", loaded, prose, "", "", "", "", "The Rain")
    assert saved.chapter_title == "The Rain"
    chapter = repo.get_steps("run1")[2]
    # a version with the same text, so the earlier title is kept in its history
    assert (chapter.chapter_title, chapter.output) == ("The Rain", prose)
    assert [(v.source, v.chapter_title) for v in chapter.versions] == [
        ("writer", None),
        ("manual", "The Rain"),
    ]
    assert ("Chapter One - The Rain", 3) in rendered(app)["edit_step"]["choices"]

    # opening it shows the title; saving it unchanged does nothing
    loaded = load("run1", 3)[-1]
    assert loaded.chapter_title == "The Rain" and load("run1", 3)[6].value == "The Rain"
    assert save("run1", loaded, prose, "", "", "", "", "The Rain") == loaded
    assert len(repo.get_steps("run1")[2].versions) == 2

    # change it, then remove it: versions, but not text changes
    loaded = load("run1", 3)[-1]
    assert save("run1", loaded, prose, "", "", "", "", "A New Title").chapter_title == (
        "A New Title"
    )
    loaded = load("run1", 3)[-1]
    save("run1", loaded, prose, "", "", "", "", "")
    chapter = repo.get_steps("run1")[2]
    assert (chapter.chapter_title, len(chapter.versions)) == (None, 4)
    assert [v.source for v in chapter.text_changes] == ["writer"]

    # a prose edit carries the title field with it (and the title can change with it)
    loaded = load("run1", 3)[-1]
    save("run1", loaded, "My own prose.", "", "", "", "", "Kept Title")
    chapter = repo.get_steps("run1")[2]
    assert (chapter.output, chapter.chapter_title) == ("My own prose.", "Kept Title")
    assert [(v.source, v.chapter_title, v.output) for v in chapter.versions[-1:]] == [
        ("manual", "Kept Title", "My own prose."),
    ]


def test_backfill_titles_button_and_background_action(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    llm = FakeLLM(
        reply=lambda model, prompt: (
            "Title: Backfilled Title"
            if prompt.startswith("Title chapter")
            else f"[{model}] {prompt}"
        )
    )
    background = JobManager(repo, llm, max_concurrent=1)
    try:
        background.submit("run1")
        background.wait("run1", timeout=10)
        app = build_app(workspace, repo, background)
        before = repo.get_steps("run1")
        versions = {r.step.index: len(r.versions) for r in before}
        attempts = {r.step.index: r.attempts for r in before}

        view = rendered(app)
        assert view["fill_titles"].visible and view["fill_titles"].interactive
        repo.set_status("run1", "running")
        assert not rendered(app)["fill_titles"].interactive
        repo.set_status("run1", "completed")
        assert rendered(app)["fill_titles"].interactive

        handler(app, "backfill_titles")("run1")
        background.wait("run1", timeout=10)
        steps = repo.get_steps("run1")
        assert [r.chapter_title for r in steps if r.step.kind == "chapter"] == [
            "Backfilled Title"
        ] * 3
        assert {r.step.index: len(r.versions) for r in steps} == versions
        assert {r.step.index: r.attempts for r in steps} == attempts
        assert "<h1" not in rendered(app)["story"]  # markdown, not HTML
        assert "## Chapter One - Backfilled Title" in rendered(app)["story"]
        assert "Chapter One - Backfilled Title" in rendered(app)["chapter_nav"]
        assert not rendered(app)["fill_titles"].interactive  # all titled now
    finally:
        background.shutdown()


def test_chapter_nav_escapes_a_titles_html(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    create_run(repo, workspace)
    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    repo.set_chapter_title("run1", 3, "Fish <and> Chips")
    nav = rendered(build_app(workspace, repo, jobs))["chapter_nav"]
    assert "Chapter One - Fish &lt;and&gt; Chips" in nav
    assert "<and>" not in nav
    assert "Chapter One - Fish" in rendered(build_app(workspace, repo, jobs))["story"]


def test_saving_an_edit_refuses_when_the_title_changed_meanwhile(
    repo: Repository, workspace: Workspace, jobs: JobManager
) -> None:
    create_run(repo, workspace)
    jobs.submit("run1")
    jobs.wait("run1", timeout=10)
    app = build_app(workspace, repo, jobs)
    loaded = handler(app, "load_edit")("run1", 3)[-1]
    repo.set_chapter_title("run1", 3, "The Storm")
    with pytest.raises(gr.Error, match="has changed since you opened it"):
        handler(app, "save_edit")("run1", loaded, loaded.text + " More.", "", "", "", "", "")
    chapter = repo.get_steps("run1")[2]
    assert (chapter.chapter_title, chapter.output) == ("The Storm", "[run/model] Write chapter 1.")


def test_retry_kind_prefers_the_latest_failed_request(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    steps = repo.get_steps("run1")
    repo.set_status("run1", "completed")
    number = repo.start_round("run1", "chat", "rev/model", request="Fix.")
    repo.finish_round(
        "run1", number, status="failed", error="ModelHTTPError: status_code: 402", retryable=True
    )
    run = repo.get_run("run1")
    assert run is not None
    assert _retry_kind(run, steps, repo.get_rounds("run1"), active=False) == "round"

    # a later version means the failed round isn't the latest activity
    repo.add_version("run1", 3, source="writer", model_id="run/model", output="New.")
    steps = repo.get_steps("run1")
    run = repo.get_run("run1")
    assert run is not None
    assert _retry_kind(run, steps, repo.get_rounds("run1"), active=False) is None

    # a run that failed over HTTP after the old round retries the run instead
    repo.set_status("run1", "failed", error="ModelHTTPError: status_code: 500", retryable=True)
    run = repo.get_run("run1")
    assert run is not None
    assert _retry_kind(run, steps, repo.get_rounds("run1"), active=False) == "run"


def test_retry_kind_ignores_refusals_and_cancelled_runs(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    steps = repo.get_steps("run1")
    repo.set_status("run1", "failed", error="RefusedError: refused by model's safety filter")
    run = repo.get_run("run1")
    assert run is not None
    assert not run.retryable
    assert _retry_kind(run, steps, [], active=False) is None
    repo.set_status("run1", "failed", error="cancelled")
    run = repo.get_run("run1")
    assert run is not None
    assert _retry_kind(run, steps, [], active=False) is None
    repo.set_status("run1", "failed", error="ModelHTTPError: status_code: 402", retryable=True)
    run = repo.get_run("run1")
    assert run is not None and _retry_kind(run, steps, [], active=False) == "run"
    assert _retry_kind(run, steps, [], active=True) is None


def test_retry_uses_the_recorded_failure_kind_not_error_text(
    repo: Repository, workspace: Workspace
) -> None:
    create_run(repo, workspace)
    steps = repo.get_steps("run1")
    repo.set_status("run1", "completed")
    number = repo.start_round("run1", "chat", "rev/model", request="Fix.")
    repo.finish_round(
        "run1",
        number,
        status="failed",
        error="Chapter Four - Safety Net: ModelHTTPError: status_code: 402",
        retryable=True,
    )
    run = repo.get_run("run1")
    assert run is not None
    assert _retry_kind(run, steps, repo.get_rounds("run1"), active=False) == "round"
    number = repo.start_round("run1", "chat", "rev/model", request="Fix.")
    repo.finish_round(
        "run1",
        number,
        status="failed",
        error="Chapter Four - Refuse Heap: refused by model: ModelHTTPError: status_code: 402",
        retryable=False,
    )
    assert _retry_kind(run, steps, repo.get_rounds("run1"), active=False) is None
