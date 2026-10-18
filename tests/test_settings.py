"""Settings: a world's canon, what its stories add to it, and the contradictions they find."""

from typing import TYPE_CHECKING

import gradio as gr
import pytest

from longform_writer.config import load_workspace
from longform_writer.domain import Lore, NewRun, Setting
from longform_writer.jobs import JobManager
from longform_writer.lore import LoreError, contradictions, load_setting
from longform_writer.pipeline import generate_run, plan_steps
from longform_writer.ui import CONTRADICTIONS_REQUEST, SUGGEST_EDITS, build_app

from .conftest import NOIR, TITLE_CONFIG, TITLE_PROMPTS, TITLE_REPLY, FakeLLM, write_workspace
from .test_ui import handler, pick_setting, rendered

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from longform_writer.config import Workspace
    from longform_writer.db import Repository

SETTING_CONFIG = (
    TITLE_CONFIG.replace("  chapters:\n", "  lore_brief:\n    type: lore\n  chapters:\n")
    + "  setting_lore:\n    type: setting_lore\n    label: Setting lore\n"
)
SETTING_PROMPTS = {
    **TITLE_PROMPTS,
    "lore_brief": "Brief the lore.",
    "setting_lore": "Add to the setting.",
}
ADDED = """\
**Places**

- The bell tower at the harbour's mouth (chapter 1).

**Contradictions**

- Chapter 2 calls the sea salt; the canon says it's sweet."""


@pytest.fixture
def jobs(repo: Repository) -> Generator[JobManager]:
    manager = JobManager(repo, FakeLLM(), max_concurrent=1)
    yield manager
    manager.shutdown()


@pytest.fixture
def setting_workspace(tmp_path: Path) -> Workspace:
    return load_workspace(write_workspace(tmp_path, config=SETTING_CONFIG, prompts=SETTING_PROMPTS))


def setting_llm(added: str = ADDED) -> FakeLLM:
    def reply(_model: str, prompt: str) -> str:
        if prompt.startswith("Title it"):
            return TITLE_REPLY
        return added if prompt.startswith("Add to the setting") else prompt

    return FakeLLM(reply=reply)


def new_run(repo: Repository, workspace: Workspace, run_id: str, lore: Lore | None) -> str:
    settings = workspace.config.run_defaults
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="A detective who is also the victim.",
        planner_model="run/model",
        writer_model="run/model",
        settings=settings,
        lore=lore,
    )
    repo.create_run(
        NewRun(
            id=run_id,
            planner_model="run/model",
            writer_model="run/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance=NOIR.guidance,
            story_prompt="A detective who is also the victim.",
            settings=settings,
            genre_id=NOIR.id,
            lore=lore,
        ),
        steps,
    )
    return run_id


def setting_lore(repo: Repository, workspace: Workspace, setting: Setting) -> Lore:
    return load_setting(setting, workspace.config_dir, repo.setting_additions(setting.id))


class TestLoadSetting:
    def test_reads_the_folder_then_the_canon(self, tmp_path: Path):
        (tmp_path / "world").mkdir()
        (tmp_path / "world" / "index.md").write_text("# World")
        setting = Setting("World", folder="world", canon="  Sweet sea.  ")
        lore = load_setting(setting, tmp_path)
        assert lore.files == (("index.md", "# World"), ("canon.md", "Sweet sea."))
        assert (lore.name, lore.setting_id, lore.path) == (
            "World",
            setting.id,
            str(tmp_path / "world"),
        )

    def test_canon_alone_will_do(self, tmp_path: Path):
        lore = load_setting(Setting("World", canon="Sweet sea."), tmp_path)
        assert (lore.path, lore.files) == ("", (("canon.md", "Sweet sea."),))

    def test_needs_some_lore(self, tmp_path: Path):
        with pytest.raises(LoreError, match="has no lore"):
            load_setting(Setting("World"), tmp_path)


class TestContradictions:
    def test_the_section_to_the_next_heading(self):
        text = f"{ADDED}\n\n**Left open**\n\n- Who rang the bell."
        assert contradictions(text) == "- Chapter 2 calls the sea salt; the canon says it's sweet."

    def test_a_markdown_heading_and_the_end_of_the_text(self):
        assert contradictions("## Places\n\n- A.\n\n## Contradictions\n\n- B.\n") == "- B."

    @pytest.mark.parametrize(
        "text", ["**Places**\n\n- A.", "**Contradictions**\n\nNone.", "**Contradictions**"]
    )
    def test_none_found(self, text: str):
        assert contradictions(text) is None


@pytest.mark.anyio
async def test_a_story_adds_to_its_setting_for_the_next(
    repo: Repository, setting_workspace: Workspace
):
    setting = Setting("World", canon="The sea is sweet.")
    repo.save_setting(setting)
    first = new_run(
        repo, setting_workspace, "first", setting_lore(repo, setting_workspace, setting)
    )
    steps = repo.get_steps(first)
    assert [r.step.kind for r in steps][-2:] == ["title", "setting_lore"]
    await generate_run(first, repo, setting_llm())

    (added,) = repo.setting_additions(setting.id)
    assert (added.run_id, added.title, added.text, added.included) == (
        "first",
        "The Last Witness",
        ADDED,
        True,
    )
    # the next story in it reads it, after the canon
    lore = setting_lore(repo, setting_workspace, setting)
    assert [path for path, _ in lore.files] == [
        "canon.md",
        "added-by-stories/01 The Last Witness.md",
    ]
    assert lore.files[1][1] == f"# The Last Witness\n\n{ADDED}"

    # a story's edit to it counts; a copy of the story doesn't add it again until ticked
    record = repo.get_steps(first)[-1]
    repo.edit_step(first, record.step.index, output="The bell is bronze.")
    repo.copy_run(first, "copy")
    assert [(a.run_id, a.text, a.included) for a in repo.setting_additions(setting.id)] == [
        ("first", "The bell is bronze.", True),
        ("copy", "The bell is bronze.", False),
    ]
    repo.set_adds_to_setting("first", False)
    assert setting_lore(repo, setting_workspace, setting).files == (
        ("canon.md", "The sea is sweet."),
    )


def test_only_a_story_in_a_setting_adds_to_one(setting_workspace: Workspace):
    lore = Lore(path="/w", files=(("a.md", "A."),))  # from before settings
    steps = plan_steps(
        setting_workspace,
        genre_name="Noir",
        story_prompt="P.",
        planner_model="m",
        writer_model="m",
        settings=setting_workspace.config.run_defaults,
        lore=lore,
    )
    assert "setting_lore" not in [s.kind for s in steps]


class TestLoreTab:
    @pytest.mark.anyio
    async def test_unticking_a_story_keeps_its_lore_from_new_stories(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ):
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        await generate_run(new_run(repo, setting_workspace, "first", lore), repo, setting_llm())
        app = build_app(setting_workspace, repo, jobs)

        form = pick_setting(app, repo, setting.id)
        added, text = form[6], form[7]
        assert (added.choices, added.value) == ([("The Last Witness", "first")], ["first"])
        assert text.startswith("#### The Last Witness\n\n**Places**")
        assert form[5] == "*its canon, lore added by 1 story: ~1K tokens.*"

        assert handler(app, "include_additions")(setting.id, []) == "*its canon: ~1K tokens.*"
        assert not repo.setting_additions(setting.id)[0].included


class TestFixContradictions:
    @pytest.mark.anyio
    async def test_fills_a_suggest_edits_request_for_the_chapters(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ):
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        await generate_run(new_run(repo, setting_workspace, "first", lore), repo, setting_llm())
        app = build_app(setting_workspace, repo, jobs)
        assert rendered(app, "first")["contradictions"].visible

        kind, _editor, _from_text, action, chosen, box = handler(app, "use_contradictions")("first")
        assert (kind.value, action) == (SUGGEST_EDITS, SUGGEST_EDITS)
        chapters = [r.step.index for r in repo.get_steps("first") if r.step.kind == "chapter"]
        assert chosen == chapters
        assert box.value == (
            f"{CONTRADICTIONS_REQUEST}\n\nFrom Setting lore:\n\n"
            "- Chapter 2 calls the sea salt; the canon says it's sweet."
        )

    @pytest.mark.anyio
    async def test_hidden_with_none_found(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ):
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        llm = setting_llm("**Places**\n\n- A tower.\n\n**Contradictions**\n\nNone.")
        await generate_run(new_run(repo, setting_workspace, "first", lore), repo, llm)
        app = build_app(setting_workspace, repo, jobs)
        assert not rendered(app, "first")["contradictions"].visible
        with pytest.raises(gr.Error, match="found no contradictions"):
            handler(app, "use_contradictions")("first")
