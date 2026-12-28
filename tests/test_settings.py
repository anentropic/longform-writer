"""Settings: a world's canon, what its stories add to it, and the contradictions they find."""

import sqlite3
from typing import TYPE_CHECKING

import gradio as gr
import pytest

from longform_writer.config import load_workspace
from longform_writer.domain import (
    Lore,
    NewRun,
    Setting,
    SettingLoreEdit,
    StepEdit,
    StepRecord,
)
from longform_writer.jobs import JobManager
from longform_writer.lore import LoreError, contradictions, load_setting, without_contradictions
from longform_writer.pipeline import NO_SETTING_LORE_YET, generate_run, plan_steps
from longform_writer.revise import apply_decisions
from longform_writer.setting_review import (
    RESOLUTION_CUSTOM,
    RESOLUTION_EXISTING,
    RESOLUTION_LEAVE,
    RESOLUTION_NEW,
    ConflictDecision,
    EntryDecision,
    SettingLoreEntry,
    decide_review,
    format_lore,
    review_lore,
)
from longform_writer.ui import (
    CONTRADICTIONS_REQUEST,
    NO_SETTING,
    PLAN_CONTRADICTIONS_REQUEST,
    SUGGEST_EDITS,
    _accept_lore_review,
    _lore_review_decisions,
    _setting_review_key,
    _target_replacement,
    build_app,
)

from .conftest import (
    NOIR,
    TITLE_CONFIG,
    TITLE_PROMPTS,
    TITLE_REPLY,
    FakeLLM,
    user_prompts,
    write_workspace,
)
from .test_ui import handler, pick_setting, rendered, select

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
        return added if "Add to the setting." in prompt else prompt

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
    def test_reads_the_folder_then_the_canon(self, tmp_path: Path) -> None:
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

    def test_canon_alone_will_do(self, tmp_path: Path) -> None:
        lore = load_setting(Setting("World", canon="Sweet sea."), tmp_path)
        assert (lore.path, lore.files) == ("", (("canon.md", "Sweet sea."),))

    def test_an_addition_with_only_contradictions_isnt_read(self, tmp_path: Path) -> None:
        from datetime import UTC, datetime

        from longform_writer.domain import SettingAddition

        when = datetime(2026, 10, 18, tzinfo=UTC)
        only = SettingAddition("r1", "Bell", "**Contradictions**\n\n- Ch 2.", True, when)
        lore = load_setting(Setting("World", canon="C."), tmp_path, [only])
        assert lore.files == (("canon.md", "C."),)

    def test_a_folder_canon_clashes_with_the_lore_tabs(self, tmp_path: Path) -> None:
        (tmp_path / "world").mkdir()
        (tmp_path / "world" / "canon.md").write_text("# Canon")
        assert load_setting(Setting("World", folder="world"), tmp_path).files == (
            ("canon.md", "# Canon"),
        )
        with pytest.raises(LoreError, match="has its own canon.md"):
            load_setting(Setting("World", folder="world", canon="Sweet sea."), tmp_path)
        # the Lore tab's note says so too, before a story starts
        from longform_writer.ui import _setting_info

        note = _setting_info(Setting("World", folder="world", canon="Sweet sea."), tmp_path)
        assert "has its own canon.md" in note

    def test_without_contradictions(self) -> None:
        assert without_contradictions(f"{ADDED}\n") == (
            "**Places**\n\n- The bell tower at the harbour's mouth (chapter 1)."
        )
        text = "## Places\n\n- A.\n\n## Contradictions\n\n- B.\n\n## After\n\n- C."
        assert without_contradictions(text) == "## Places\n\n- A.\n\n## After\n\n- C."
        assert without_contradictions(" **Places**\n\n- A. ") == "**Places**\n\n- A."

    def test_a_folder_without_markdown_will_do_with_canon(self, tmp_path: Path) -> None:
        (tmp_path / "world").mkdir()
        (tmp_path / "world" / "notes.txt").write_text("Not lore.")
        with pytest.raises(LoreError, match="No markdown files"):
            load_setting(Setting("World", folder="world"), tmp_path)
        lore = load_setting(Setting("World", folder="world", canon="Sweet sea."), tmp_path)
        assert (lore.path, lore.files) == (str(tmp_path / "world"), (("canon.md", "Sweet sea."),))

    def test_needs_some_lore(self, tmp_path: Path) -> None:
        with pytest.raises(LoreError, match="has no lore"):
            load_setting(Setting("World"), tmp_path)
        # only a setting with no lore at all can be seeded by its first added story
        assert load_setting(Setting("World"), tmp_path, allow_empty=True).files == ()
        (tmp_path / "empty").mkdir()
        with pytest.raises(LoreError, match="No markdown files"):
            load_setting(Setting("World", folder="empty"), tmp_path, allow_empty=True)
        from datetime import UTC, datetime

        from longform_writer.domain import SettingAddition

        unticked = SettingAddition(
            "r1", "Bell", "A tower.", False, datetime(2026, 10, 18, tzinfo=UTC)
        )
        with pytest.raises(LoreError, match="has no lore"):
            load_setting(Setting("World"), tmp_path, [unticked], allow_empty=True)


class TestContradictions:
    def test_in_bold_to_the_end(self) -> None:
        text = f"{ADDED}\n\n**Chapter 3**\n\n- The bell is iron; the canon says bronze."
        assert contradictions(text) == (
            "- Chapter 2 calls the sea salt; the canon says it's sweet.\n\n**Chapter 3**\n\n"
            "- The bell is iron; the canon says bronze."
        )

    @pytest.mark.parametrize(
        "text",
        [
            "- **Contradictions**: Chapter 2 calls the sea salt.",
            "**Contradictions**:\n- Chapter 2 calls the sea salt.",
            "- **Contradictions**:\n  - Chapter 2 calls the sea salt.",
        ],
    )
    def test_as_a_bullet_or_with_text_after_it(self, text: str) -> None:
        assert contradictions(text) is not None
        assert "Chapter 2 calls the sea salt." in (contradictions(text) or "")

    def test_the_last_heading_called_just_that(self) -> None:
        text = (
            "**Beliefs**\n\n- **Contradictions of the Old Faith**: its paradoxes.\n\n"
            "**Contradictions**\n\n- Chapter 2 calls the sea salt.\n"
        )
        assert contradictions(text) == "- Chapter 2 calls the sea salt."
        assert without_contradictions(text) == (
            "**Beliefs**\n\n- **Contradictions of the Old Faith**: its paradoxes."
        )

    def test_a_markdown_heading_to_the_next_as_high(self) -> None:
        text = "## Places\n\n- A.\n\n## Contradictions\n\n### Ch 1\n\n- B.\n\n## After\n\n- C."
        assert contradictions(text) == "### Ch 1\n\n- B."
        assert contradictions("## Places\n\n- A.\n\n## Contradictions\n\n- B.\n") == "- B."

    @pytest.mark.parametrize(
        "text",
        [
            "**Places**\n\n- A.",
            "**Contradictions**\n\nNone.",
            "**Contradictions**",
            "**Contradictions**\n\nThere are none.",
            "**Contradictions**\n\nI found no contradictions.",
            "- **Contradictions**: None.",
            "**Contradictions**\n\nNone found.",
            "**Contradictions**\n\nNone. The chapters keep to the lore.",
            "**Contradictions**\n\nThere are no contradictions with the lore.",
            "**Contradictions**\n\nNone found in the chapters.",
            "**Contradictions**\n\nNone \u2014 the chapters keep to the lore.",
            "**Contradictions**\n\n**None**",
            "**Contradictions**\n\n- None.",
            "**Contradictions**\n\n- No contradictions found.",
            "**Contradictions**\n\nNo contradictions, the chapters keep to the lore.",
        ],
    )
    def test_none_found(self, text: str) -> None:
        assert contradictions(text) is None

    @pytest.mark.parametrize(
        "text",
        [
            "**Contradictions**\n\nNone of the terms are misused, but chapter 4 has a wall.",
            "**Contradictions**\n\nNo contradictions with the lore, but chapter 3 has the river"
            " flow north.",
            "**Contradictions**\n\nNone found, except that chapter 2 calls the sea salt.",
            "**Contradictions**\n\n- None.\n- Chapter 2 calls the sea salt.",
            "**Contradictions**\n\nNo contradictions with the canon; one with the background:"
            " Kael's eyes are grey in chapter 2.",
            "**Contradictions**\n\nNone \u2014 but chapter 3 has the river run north.",
            "**Contradictions**\n\nNone. Only chapter 3 has the river run north.",
            "**Contradictions**\n\nNone.\n\nNote that chapter 3 names the river Ash.",
        ],
    )
    def test_a_none_that_goes_on(self, text: str) -> None:
        assert contradictions(text) is not None

    @pytest.mark.parametrize(
        "heading",
        ["**Contradictions with the lore**", "## Contradictions found", "**Contradictions (2)**"],
    )
    def test_a_heading_worded_a_little_differently(self, heading: str) -> None:
        text = f"**Places**\n\n- A.\n\n{heading}\n\n- Chapter 2 calls the sea salt."
        assert contradictions(text) == "- Chapter 2 calls the sea salt."
        assert without_contradictions(text) == "**Places**\n\n- A."


class TestSettingLoreReview:
    def test_splits_entries_by_topic_and_conflicts(self) -> None:
        text = (
            "## Places\n\n- The tower.\n  Built of stone.\n- The harbour.\n\n"
            "**Contradictions**\n\n- The sea is salt, not sweet.\n- The bell is bronze."
        )
        review = review_lore(text)
        assert review.entries == (
            SettingLoreEntry("Places", "The tower.\n  Built of stone."),
            SettingLoreEntry("Places", "The harbour."),
        )
        assert review.conflicts == (
            "The sea is salt, not sweet.",
            "The bell is bronze.",
        )

    def test_formats_entries_by_topic_and_keeps_unresolved_conflicts(self) -> None:
        entries = [
            SettingLoreEntry("Places", "The tower."),
            SettingLoreEntry("Beliefs", "The sea is sweet.\nIt is prayed to."),
            SettingLoreEntry("Places", "The harbour."),
        ]
        text = format_lore(entries, ["A chapter says otherwise."])
        assert text == (
            "**Places**\n\n- The tower.\n- The harbour.\n\n"
            "**Beliefs**\n\n- The sea is sweet.\n  It is prayed to.\n\n"
            "**Contradictions**\n\n- A chapter says otherwise."
        )
        assert review_lore(text).entries == (
            entries[0],
            entries[2],
            SettingLoreEntry("Beliefs", "The sea is sweet.\n  It is prayed to."),
        )
        assert format_lore(entries, []) == (
            "**Places**\n\n- The tower.\n- The harbour.\n\n"
            "**Beliefs**\n\n- The sea is sweet.\n  It is prayed to."
        )

    def test_numbered_and_nested_lists_stay_one_entry_or_conflict_each(self) -> None:
        text = (
            "**Orders**\n\n1. First order.\n2. Second order.\n   With a continuation.\n\n"
            "- The Order of the Bell:\n  - Founded after the flood (ch. 2)\n"
            "  - Fell (ch. 3)\n\n"
            "**Contradictions**\n\n1. The sea is salt.\n2. The bell is bronze.\n"
            "- Chapter 4 disputes both:\n  - the sea is sweet\n  - the bell is iron"
        )
        review = review_lore(text)
        assert review.entries == (
            SettingLoreEntry("Orders", "First order."),
            SettingLoreEntry("Orders", "Second order.\n   With a continuation."),
            SettingLoreEntry(
                "Orders",
                "The Order of the Bell:\n  - Founded after the flood (ch. 2)\n  - Fell (ch. 3)",
            ),
        )
        assert review.conflicts == (
            "The sea is salt.",
            "The bell is bronze.",
            "Chapter 4 disputes both:\n  - the sea is sweet\n  - the bell is iron",
        )
        # formatting keeps the nested list under its parent, and it parses back the same
        formatted = format_lore(list(review.entries), list(review.conflicts))
        assert "- The Order of the Bell:\n  - Founded after the flood (ch. 2)\n" in formatted
        assert review_lore(formatted) == review

    def test_other_blocks_and_next_line_bold_topics_are_kept(self) -> None:
        text = (
            "**Places**\n\n> Disputed: the sea is sweet.\n\n- The tower.\n\n"
            "**People**\nThe harbour master.\n\n"
            "**Contradictions**\n\nIntro paragraph.\n\n"
            "- The sea is salt.\n- The bell is bronze."
        )
        review = review_lore(text)
        assert review.entries == (
            SettingLoreEntry("Places", "> Disputed: the sea is sweet."),
            SettingLoreEntry("Places", "The tower."),
            SettingLoreEntry("People", "The harbour master."),
        )
        assert review.conflicts == (
            "Intro paragraph.",
            "The sea is salt.",
            "The bell is bronze.",
        )
        formatted = format_lore(list(review.entries), list(review.conflicts))
        assert review_lore(formatted) == review

    def test_contradiction_group_labels_are_skipped(self) -> None:
        text = (
            "**Places**\n\n- The tower.\n\n"
            "**Contradictions**\n\n**Chapter 2**\n\n- The sea is salt vs sweet.\n\n"
            "### Chapter 5\n\n- The bell is bronze vs iron.\n\n"
            "**Chapter 9**\nA note about the label."
        )
        assert review_lore(text).conflicts == (
            "The sea is salt vs sweet.",
            "The bell is bronze vs iron.",
            "A note about the label.",
        )
        only_paragraph = "**Contradictions**\n\nThe sea is both salt and sweet."
        assert review_lore(only_paragraph).conflicts == ("The sea is both salt and sweet.",)

    def test_blockquoted_contradictions_are_listed_once(self) -> None:
        text = (
            "**Places**\n\n- The tower.\n\n"
            "**Contradictions**\n\n> The sea is salt vs sweet.\n>\n> A second line.\n\n"
            "> ### A quoted heading\n>\n> Still quoted."
        )
        review = review_lore(text)
        assert review.conflicts == (
            "> The sea is salt vs sweet.\n>\n> A second line.",
            "> ### A quoted heading\n>\n> Still quoted.",
        )
        formatted = format_lore(list(review.entries), list(review.conflicts))
        round_tripped = review_lore(formatted)
        assert len(round_tripped.conflicts) == 2
        assert "The sea is salt vs sweet." in round_tripped.conflicts[0]
        assert "Still quoted." in round_tripped.conflicts[1]

    def test_decide_review_curates_and_resolves_every_way(self) -> None:
        entries = [
            EntryDecision(SettingLoreEntry("Places", "The tower."), True, " The old tower. "),
            EntryDecision(SettingLoreEntry("Places", "The harbour."), False, "Ignored."),
        ]
        conflicts = [
            ConflictDecision("The sea is salt.", RESOLUTION_LEAVE),
            ConflictDecision("The bell is iron.", RESOLUTION_EXISTING),
            ConflictDecision(
                "The moon is two.",
                RESOLUTION_NEW,
                "The moon is one.",
                "first",
                "The moon is one, as the new story says.",
            ),
            ConflictDecision(
                "The river runs north.",
                RESOLUTION_CUSTOM,
                "The river runs south, by decree.",
            ),
        ]
        decision = decide_review(entries, conflicts, {"first": (7, "The moon is two.")})
        assert decision.output == (
            "**Places**\n\n- The old tower.\n\n"
            "**Setting resolutions**\n\n"
            "- The moon is one.\n- The river runs south, by decree.\n\n"
            "**Contradictions**\n\n- The sea is salt."
        )
        assert decision.edits == (
            SettingLoreEdit(
                "first",
                7,
                "The moon is two.",
                "The moon is one, as the new story says.",
            ),
        )

    def test_decide_review_refuses_an_incomplete_or_duplicate_choice(self) -> None:
        entry = SettingLoreEntry("Places", "The tower.")
        earlier = {"first": (3, "Before.")}
        cases = [
            (
                [EntryDecision(entry, True, " ")],
                [],
                {},
                "Give Entry 1 its wording",
            ),
            ([EntryDecision(entry, False, "The tower.")], [], {}, "Keep at least one"),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_NEW)],
                {},
                "Write the canon entry",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_CUSTOM, "New.", "gone", "After.")],
                earlier,
                "not editable",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_CUSTOM, "New.", "first", " ")],
                earlier,
                "Give the revised text",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_CUSTOM, "New.", "first", "Before.")],
                earlier,
                "Change the earlier addition's text",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [
                    ConflictDecision("One.", RESOLUTION_CUSTOM, "A.", "first", "After."),
                    ConflictDecision("Two.", RESOLUTION_CUSTOM, "B.", "first", "Again."),
                ],
                earlier,
                "Two resolutions revise the same earlier addition",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", "nonsense")],
                {},
                "Choose how to resolve",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_LEAVE, "", "first", "After.")],
                earlier,
                "to revise an earlier addition",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_EXISTING, "", "first", "After.")],
                earlier,
                "to revise an earlier addition",
            ),
            (
                [EntryDecision(entry, True, "The tower.")],
                [ConflictDecision("A clash.", RESOLUTION_LEAVE, "", "", "After.")],
                {},
                "to revise an earlier addition",
            ),
        ]
        for entries, conflicts, earlier_map, message in cases:
            with pytest.raises(ValueError, match=message):
                decide_review(entries, conflicts, earlier_map)


@pytest.mark.anyio
async def test_a_story_adds_to_its_setting_for_the_next(
    repo: Repository, setting_workspace: Workspace
) -> None:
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
    # without its contradictions: they're for the author to settle, not canon
    assert lore.files[1][1] == (
        "# The Last Witness\n\n**Places**\n\n- The bell tower at the harbour's mouth (chapter 1)."
    )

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

    # a fork from before its setting lore writes its own, which adds as the original's does
    chapter = next(r for r in steps if r.step.kind == "chapter")
    repo.fork_run(first, "unticked fork", chapter.step.index)
    repo.set_adds_to_setting("first", True)
    repo.fork_run(first, "fork", chapter.step.index)
    repo.fork_run(first, "late fork", record.step.index)  # the same setting lore, in review
    # so does a copy of a story not finished yet; one of its Setting lore in review is the same
    repo.copy_run("fork", "copy of fork")
    repo.copy_run("late fork", "copy of late fork")
    with sqlite3.connect(repo.path) as conn:
        flags = dict(conn.execute("SELECT run_id, adds_to_setting FROM run_lore").fetchall())
    assert (flags["fork"], flags["unticked fork"], flags["late fork"]) == (1, 0, 0)
    assert (flags["copy of fork"], flags["copy of late fork"]) == (1, 0)
    # one whose Setting lore is in its first review has only a draft, which it'd accept too
    with sqlite3.connect(repo.path) as conn:
        conn.execute(
            "UPDATE steps SET output = NULL, status = 'review' WHERE run_id = 'first' "
            "AND kind = 'setting_lore'"
        )
    repo.copy_run(first, "copy in review")
    with sqlite3.connect(repo.path) as conn:
        (flag,) = conn.execute(
            "SELECT adds_to_setting FROM run_lore WHERE run_id = 'copy in review'"
        ).fetchone()
    assert flag == 0
    # a Setting lore back in review still adds what it said
    assert [
        a.run_id for a in repo.setting_additions(setting.id) if a.run_id.startswith("late")
    ] == ["late fork"]


@pytest.mark.anyio
async def test_the_lore_steps_see_the_setting_in_full(
    repo: Repository, setting_workspace: Workspace
) -> None:
    setting = Setting("World", canon="The sea is sweet.")
    repo.save_setting(setting)
    run_id = new_run(
        repo, setting_workspace, "first", setting_lore(repo, setting_workspace, setting)
    )
    llm = setting_llm()
    await generate_run(run_id, repo, llm)
    chapter_call = next(m for _, m in llm.calls if "Write chapter 1." in user_prompts(m)[-1])
    lore_call = llm.calls[-1][1]
    assert user_prompts(lore_call)[-1].startswith("Add to the setting")
    assert "The sea is sweet." in user_prompts(lore_call)[0]
    assert "The sea is sweet." not in user_prompts(chapter_call)[0]


def test_only_a_story_in_a_setting_adds_to_one(setting_workspace: Workspace) -> None:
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


class TestLoreReviewTab:
    def test_card_values_map_to_entries_and_conflicts_in_order(self) -> None:
        entries = [
            SettingLoreEntry("Places", "The tower."),
            SettingLoreEntry("Places", "The harbour."),
        ]
        conflicts = ["The sea is salt.", "The bell is bronze."]
        values = [
            True,
            " The old tower. ",
            False,
            "Ignored.",
            RESOLUTION_LEAVE,
            "",
            "",
            "",
            RESOLUTION_CUSTOM,
            " The sea is sweet. ",
            "first",
            "The tower stands.",
        ]
        entry_decisions, conflict_decisions = _lore_review_decisions(entries, conflicts, values)
        assert entry_decisions == [
            EntryDecision(entries[0], True, " The old tower. "),
            EntryDecision(entries[1], False, "Ignored."),
        ]
        assert conflict_decisions == [
            ConflictDecision("The sea is salt.", RESOLUTION_LEAVE),
            ConflictDecision(
                "The bell is bronze.",
                RESOLUTION_CUSTOM,
                " The sea is sweet. ",
                "first",
                "The tower stands.",
            ),
        ]
        with pytest.raises(ValueError, match="review form changed"):
            _lore_review_decisions(entries, conflicts, values[:-1])

    def test_target_replacement_starts_from_the_chosen_additions_text(self) -> None:
        old = {"first": "The sea is sweet.", "second": "A tower."}
        assert _target_replacement(old, "second") == "A tower."
        assert _target_replacement(old, "") == ""
        assert _target_replacement(old, None) == ""

    @pytest.mark.anyio
    async def test_accept_maps_values_revises_earlier_and_re_reviews(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(
            new_run(
                repo, setting_workspace, "first", setting_lore(repo, setting_workspace, setting)
            ),
            repo,
            setting_llm(),
        )
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        llm = setting_llm()
        manager = JobManager(repo, llm, max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            assert pending.run_id == "outside"
            review = review_lore(pending.text)
            assert [e.text for e in review.entries] == [
                "The bell tower at the harbour's mouth (chapter 1)."
            ]
            assert len(review.conflicts) == 1
            earlier = {
                a.run_id: (a.step_index, a.text)
                for a in repo.setting_additions(setting.id)
                if a.run_id != pending.run_id and a.included and a.step_status == "done"
            }
            assert list(earlier) == ["first"]
            revised = "**Places**\n\n- The bell tower, rebuilt (chapter 1)."
            accepted = (
                "**Places**\n\n- The bell tower at the harbour's mouth (chapter 1).\n\n"
                "**Setting resolutions**\n\n- The sea is salt, in this story's account."
            )
            before_key = _setting_review_key(repo, setting.id)
            key = _accept_lore_review(
                repo,
                manager,
                setting_id=setting.id,
                pending=pending,
                entries=review.entries,
                conflicts=review.conflicts,
                earlier=earlier,
                values=[
                    True,
                    "The bell tower at the harbour's mouth (chapter 1).",
                    RESOLUTION_CUSTOM,
                    "The sea is salt, in this story's account.",
                    "first",
                    revised,
                ],
            )
            manager.wait("outside", timeout=10)
            assert key != before_key
            assert repo.pending_setting_lore(setting.id) == []
            assert {a.run_id: a.text for a in repo.setting_additions(setting.id)} == {
                "first": revised,
                "outside": accepted,
            }

            # putting an accepted addition back in review shows accepted=True, and can be
            # curated again from the Lore tab without losing the original versions
            repo.review_step("outside", pending.step_index)
            (again,) = repo.pending_setting_lore(setting.id)
            assert again.accepted is True
            review = review_lore(again.text)
            assert review.conflicts == ()
            assert _accept_lore_review(
                repo,
                manager,
                setting_id=setting.id,
                pending=again,
                entries=review.entries,
                conflicts=review.conflicts,
                earlier={},
                values=[True, "Changed wording.", True, "Keep the resolution."],
            )
            manager.wait("outside", timeout=10)
            step = repo.get_steps("outside")[-1]
            assert step.output == (
                "**Places**\n\n- Changed wording.\n\n"
                "**Setting resolutions**\n\n- Keep the resolution."
            )
            assert [v.source for v in step.versions] == ["writer", "manual", "manual"]
        finally:
            manager.shutdown()

    @pytest.mark.anyio
    async def test_accept_refuses_busy_runs_and_bad_status(
        self,
        repo: Repository,
        setting_workspace: Workspace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(
            new_run(
                repo, setting_workspace, "first", setting_lore(repo, setting_workspace, setting)
            ),
            repo,
            setting_llm(),
        )
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            review = review_lore(pending.text)
            entry = review.entries[0]
            first_step = repo.get_steps("first")[-1]
            earlier = {"first": (first_step.step.index, first_step.output or "")}
            values = [
                True,
                entry.text,
                RESOLUTION_CUSTOM,
                "New canon.",
                "first",
                "**Places**\n\n- Revised.",
            ]
            busy: set[str] = set()
            monkeypatch.setattr(manager, "is_active", lambda run_id: run_id in busy)
            busy.add("outside")
            with pytest.raises(gr.Error, match="no longer waiting for review"):
                _accept_lore_review(
                    repo,
                    manager,
                    setting_id=setting.id,
                    pending=pending,
                    entries=review.entries,
                    conflicts=review.conflicts,
                    earlier=earlier,
                    values=values,
                )
            busy.clear()
            busy.add("first")
            with pytest.raises(gr.Error, match="earlier addition is busy"):
                _accept_lore_review(
                    repo,
                    manager,
                    setting_id=setting.id,
                    pending=pending,
                    entries=review.entries,
                    conflicts=review.conflicts,
                    earlier=earlier,
                    values=values,
                )
            busy.clear()
            assert repo.pending_setting_lore(setting.id) == [pending]
            repo.set_status("outside", "failed")
            with pytest.raises(gr.Error, match="no longer waiting for review"):
                _accept_lore_review(
                    repo,
                    manager,
                    setting_id=setting.id,
                    pending=pending,
                    entries=review.entries,
                    conflicts=review.conflicts,
                    earlier=earlier,
                    values=values,
                )
            repo.set_status("outside", "awaiting_review")
            assert repo.pending_setting_lore(setting.id) == [pending]
        finally:
            manager.shutdown()

    @pytest.mark.anyio
    async def test_accepting_setting_lore_refuses_open_rounds_and_pending_work(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(
            new_run(
                repo, setting_workspace, "first", setting_lore(repo, setting_workspace, setting)
            ),
            repo,
            setting_llm(),
        )
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            first_step = repo.get_steps("first")[-1]
            accepted = "**Places**\n\n- Accepted."
            edit = SettingLoreEdit(
                "first", first_step.step.index, first_step.output or "", "**Places**\n\n- Revised."
            )

            number = repo.start_round("outside", "chat", "rev/model", request="Changes")
            with pytest.raises(ValueError, match="Decide on the proposed edits first"):
                repo.accept_setting_lore(
                    "outside", pending.step_index, expected=ADDED, output=accepted
                )
            repo.finish_round("outside", number, status="done")

            repo.add_feedback(
                "outside",
                pending.step_index,
                model_id="run/model",
                feedback="Fix it.",
                prompt="Revise.",
            )
            with pytest.raises(ValueError, match="is being written"):
                repo.accept_setting_lore(
                    "outside", pending.step_index, expected=ADDED, output=accepted
                )
            record = repo.get_steps("outside")[-1]
            assert record.pending is not None
            repo.fill_version("outside", pending.step_index, record.pending.version, output=ADDED)

            repo.regenerate_step(
                "outside",
                pending.step_index,
                model_id="run/model",
                settings=record.step.settings,
            )
            with pytest.raises(ValueError, match="is being written"):
                repo.accept_setting_lore(
                    "outside", pending.step_index, expected=ADDED, output=accepted
                )
            repo.add_version(
                "outside",
                pending.step_index,
                source="writer",
                model_id="run/model",
                output=ADDED,
            )

            number = repo.start_round("first", "chat", "rev/model", request="Earlier")
            with pytest.raises(ValueError, match="earlier addition is busy"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected=ADDED,
                    output=accepted,
                    edits=[edit],
                )
            repo.finish_round("first", number, status="done")

            repo.add_feedback(
                "first",
                first_step.step.index,
                model_id="run/model",
                feedback="Fix.",
                prompt="Revise.",
            )
            with pytest.raises(ValueError, match="earlier addition is busy"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected=ADDED,
                    output=accepted,
                    edits=[edit],
                )
            first_record = repo.get_steps("first")[-1]
            assert first_record.pending is not None
            repo.fill_version(
                "first",
                first_step.step.index,
                first_record.pending.version,
                output=edit.expected,
            )

            repo.set_status("first", "running")
            with pytest.raises(ValueError, match="earlier addition is busy"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected=ADDED,
                    output=accepted,
                    edits=[edit],
                )
            repo.set_status("first", "completed")

            repo.accept_setting_lore(
                "outside",
                pending.step_index,
                expected=ADDED,
                output=accepted,
                edits=[edit],
            )
            assert repo.get_steps("first")[-1].output == "**Places**\n\n- Revised."
            assert {a.run_id: a.text for a in repo.setting_additions(setting.id)} == {
                "first": "**Places**\n\n- Revised.",
                "outside": accepted,
            }
        finally:
            manager.shutdown()

    @pytest.mark.anyio
    async def test_cancelling_review_then_continuing_still_pauses_attached_lore(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            step = repo.get_steps("outside")[-1]
            assert (step.status, step.output, step.review_required) == ("review", None, True)
            repo.cancel_review("outside", step.step.index)
            cancelled = repo.get_steps("outside")[-1]
            assert (cancelled.status, cancelled.rewrite) == ("pending", True)
            manager.submit("outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        run = repo.get_run("outside")
        assert run is not None and run.status == "awaiting_review"
        paused = repo.get_steps("outside")[-1]
        assert (paused.status, paused.output, paused.review_required) == ("review", None, True)
        assert repo.setting_additions(setting.id) == []
        (again,) = repo.pending_setting_lore(setting.id)
        assert (again.run_id, again.text, again.accepted) == ("outside", ADDED, False)
        repo.accept_setting_lore("outside", pending.step_index, expected=pending.text, output=ADDED)
        assert [a.run_id for a in repo.setting_additions(setting.id)] == ["outside"]

    @pytest.mark.anyio
    async def test_deleting_a_setting_clears_review_required_for_its_stories(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            step = repo.get_steps("outside")[-1]
            assert (step.status, step.review_required) == ("review", True)
            assert "**Lore** tab" in rendered(app, "outside")["work_header"]
            handler(app, "delete_setting")(setting.id, setting.id)
            assert repo.get_setting(setting.id) is None
            cleared = repo.get_steps("outside")[-1]
            assert (cleared.status, cleared.review_required) == ("review", False)
            assert "**Lore** tab" not in rendered(app, "outside")["work_header"]
            # the Write tab can now accept it, so the story can finish without a setting
            handler(app, "accept_review")("outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        run = repo.get_run("outside")
        assert run is not None and run.status == "completed"
        done = repo.get_steps("outside")[-1]
        assert (done.status, done.output, done.review_required) == ("done", ADDED, False)

    @pytest.mark.anyio
    async def test_attached_story_lore_steps_review_one_at_a_time(
        self, repo: Repository, setting_workspace: Workspace, tmp_path: Path
    ) -> None:
        full = load_workspace(
            write_workspace(
                tmp_path / "full",
                config=SETTING_CONFIG.replace(
                    "  setting_lore:\n",
                    "  story_lore:\n    type: story_lore\n    label: Story lore\n  setting_lore:\n",
                ),
                prompts={**SETTING_PROMPTS, "story_lore": "Recap the story."},
            )
        )
        setting = Setting("World")
        repo.save_setting(setting)
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        llm = setting_llm()
        manager = JobManager(repo, llm, max_concurrent=1)
        try:
            repo.set_mode("outside", "interactive")
            app = build_app(full, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        steps = repo.get_steps("outside")
        story, lore = steps[-2], steps[-1]
        assert [story.step.kind, lore.step.kind] == ["story_lore", "setting_lore"]
        assert (story.status, story.review_required) == ("review", False)
        assert (lore.status, lore.review_required) == ("pending", True)
        assert NO_SETTING_LORE_YET in lore.step.prompt
        assert NO_SETTING_LORE_YET not in story.step.prompt
        assert repo.pending_setting_lore(setting.id) == []
        run = repo.get_run("outside")
        assert run is not None and run.status == "awaiting_review"


class TestLoreTab:
    @pytest.mark.anyio
    async def test_unticking_a_story_keeps_its_lore_from_new_stories(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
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

        assert form[12] == ["first"]  # the additions shown
        note, text = handler(app, "include_additions")(setting.id, ["first"], [])
        assert note == "*its canon: ~1K tokens.*"
        assert text.startswith("#### The Last Witness *(not read)*")
        assert not repo.setting_additions(setting.id)[0].included
        # one added since the form was shown isn't unticked with the rest
        repo.set_adds_to_setting("first", True)
        handler(app, "include_additions")(setting.id, [], [])
        assert repo.setting_additions(setting.id)[0].included

    @pytest.mark.anyio
    async def test_a_finished_story_can_be_added_to_one(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        await generate_run(new_run(repo, setting_workspace, "inside", lore), repo, setting_llm())
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        new_run(repo, setting_workspace, "unfinished", None)
        llm = setting_llm()
        manager = JobManager(repo, llm, max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            # only the finished story outside a setting can be added
            form = pick_setting(app, repo, setting.id)
            assert form[13].choices == [("The Last Witness", "outside")]
            with pytest.raises(gr.Error, match="Only a finished story"):
                handler(app, "attach_story")(setting.id, "unfinished")
            with pytest.raises(gr.Error, match="set in a setting already"):
                handler(app, "attach_story")(setting.id, "inside")

            form = handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            # the draft waits for review and is not an addition yet
            run = repo.get_run("outside")
            assert run is not None and run.status == "awaiting_review" and run.lore is not None
            assert [(a.run_id, a.included) for a in repo.setting_additions(setting.id)] == [
                ("inside", True)
            ]
            (pending,) = repo.pending_setting_lore(setting.id)
            assert (pending.run_id, pending.text, pending.accepted) == (
                "outside",
                ADDED,
                False,
            )
            with pytest.raises(gr.Error, match="Lore tab"):
                handler(app, "accept_review")("outside")
            assert repo.get_steps("outside")[-1].status == "review"
            repo.accept_setting_lore("outside", pending.step_index, expected=ADDED, output=ADDED)
            manager.submit("outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        run = repo.get_run("outside")
        assert run is not None and run.status == "completed" and run.lore is not None
        assert (run.lore.setting_id, run.lore.attached) == (setting.id, True)
        last = repo.get_steps("outside")[-1]
        assert (last.step.kind, last.status) == ("setting_lore", "done")
        # it wrote its Setting lore from the setting's lore, the earlier story's addition too
        (prompt,) = [
            user_prompts(m)[-1]
            for _, m in llm.calls
            if "Add to the setting." in user_prompts(m)[-1]
        ]
        assert "The sea is sweet." in prompt and "bell tower" in prompt
        assert [(a.run_id, a.included) for a in repo.setting_additions(setting.id)] == [
            ("inside", True),
            ("outside", True),
        ]
        assert form[13].choices == []
        assert "added to the setting once written" in rendered(app, "outside")["summary"]

    @pytest.mark.anyio
    async def test_an_empty_setting_takes_its_first_lore_from_an_added_story(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World")
        repo.save_setting(setting)
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        chapters = {
            r.step.index: (r.output, [v.output for v in r.versions])
            for r in repo.get_steps("outside")
            if r.step.kind == "chapter"
        }
        llm = setting_llm()
        manager = JobManager(repo, llm, max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            with pytest.raises(LoreError, match="has no lore"):
                setting_lore(repo, setting_workspace, setting)
            assert _setting_review_key(repo, setting.id) == _setting_review_key(repo, setting.id)
            before = _setting_review_key(repo, setting.id)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            run = repo.get_run("outside")
            assert run is not None
            assert (run.status, run.lore is not None, run.lore.files if run.lore else None) == (
                "awaiting_review",
                True,
                (),
            )
            assert repo.setting_additions(setting.id) == []
            assert (
                "Review its entries and contradictions" in rendered(app, "outside")["work_header"]
            )
            (pending,) = repo.pending_setting_lore(setting.id)
            assert (pending.run_id, pending.text, pending.accepted) == (
                "outside",
                ADDED,
                False,
            )
            assert _setting_review_key(repo, setting.id) != before
            lore_prompt = next(
                user_prompts(m)[-1]
                for _, m in llm.calls
                if "Add to the setting." in user_prompts(m)[-1]
            )
            assert lore_prompt.startswith(NO_SETTING_LORE_YET)
            assert "The setting's lore, in full" not in lore_prompt

            accepted = "**Places**\n\n- The bell tower at the harbour's mouth (chapter 1)."
            repo.accept_setting_lore("outside", pending.step_index, expected=ADDED, output=accepted)
            manager.submit("outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        run = repo.get_run("outside")
        assert run is not None and run.status == "completed" and run.lore is not None
        assert (run.lore.setting_id, run.lore.attached, run.lore.files) == (setting.id, True, ())
        (added,) = repo.setting_additions(setting.id)
        assert (added.run_id, added.text, added.included) == ("outside", accepted, True)
        # the draft (with the excluded entries and contradictions) stays in version history
        step = repo.get_steps("outside")[-1]
        assert step.step.kind == "setting_lore" and step.status == "done"
        assert [v.output for v in step.versions] == [ADDED, accepted]
        assert {
            r.step.index: (r.output, [v.output for v in r.versions])
            for r in repo.get_steps("outside")
            if r.step.kind == "chapter"
        } == chapters
        # the setting's next story reads the accepted addition
        assert setting_lore(repo, setting_workspace, setting).files == (
            ("added-by-stories/01 The Last Witness.md", f"# The Last Witness\n\n{accepted}"),
        )

    @pytest.mark.anyio
    async def test_resolving_a_contradiction_revises_only_an_earlier_setting_lore(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        await generate_run(
            new_run(
                repo,
                setting_workspace,
                "first",
                setting_lore(repo, setting_workspace, setting),
            ),
            repo,
            setting_llm(),
        )
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        first_before = repo.get_run("first")
        assert first_before is not None and first_before.lore is not None
        chapter_state = {
            r.step.index: (r.output, [v.output for v in r.versions])
            for r in repo.get_steps("first")
            if r.step.kind == "chapter"
        }
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            assert pending.run_id == "outside"
            earlier_step = repo.get_steps("first")[-1]
            revised = (
                "**Places**\n\n- The bell tower at the harbour's mouth (chapter 1).\n\n"
                "**Beliefs**\n\n- The sea is salt, not sweet: see chapter 2."
            )
            accepted = (
                "**Setting resolutions**\n\n- The sea is salt, as chapter 2 says; the tower "
                "stands as before."
            )
            outside_before = repo.get_run("outside")
            assert outside_before is not None and outside_before.lore is not None
            repo.accept_setting_lore(
                "outside",
                pending.step_index,
                expected=ADDED,
                output=accepted,
                edits=[SettingLoreEdit("first", earlier_step.step.index, ADDED, revised)],
            )
            manager.submit("outside")
            manager.wait("outside", timeout=10)
        finally:
            manager.shutdown()
        first_lore = repo.get_steps("first")[-1]
        assert first_lore.output == revised
        assert [v.output for v in first_lore.versions] == [ADDED, revised]
        assert (first_lore.versions[0].source, first_lore.versions[-1].source) == (
            "writer",
            "manual",
        )
        assert {
            r.step.index: (r.output, [v.output for v in r.versions])
            for r in repo.get_steps("first")
            if r.step.kind == "chapter"
        } == chapter_state
        # snapshots on both existing runs stay as they were
        first_after = repo.get_run("first")
        assert first_after is not None and first_after.lore is not None
        assert (
            first_after.lore.files
            == first_before.lore.files
            == (("canon.md", "The sea is sweet."),)
        )
        outside_after = repo.get_run("outside")
        assert outside_after is not None and outside_after.lore is not None
        # it was attached while the first addition was still the original one
        original = (
            "canon.md",
            "The sea is sweet.",
        )
        added = (
            "added-by-stories/01 The Last Witness.md",
            "# The Last Witness\n\n**Places**\n\n- The bell tower at the harbour's mouth "
            "(chapter 1).",
        )
        assert outside_after.lore.files == outside_before.lore.files == (original, added)
        assert [(a.run_id, a.text, a.included) for a in repo.setting_additions(setting.id)] == [
            ("first", revised, True),
            ("outside", accepted, True),
        ]
        # the next story reads both revised additions, and neither contradiction
        files = dict(setting_lore(repo, setting_workspace, setting).files)
        assert files["added-by-stories/01 The Last Witness.md"] == (
            "# The Last Witness\n\n" + revised
        )
        assert files["added-by-stories/02 The Last Witness.md"] == (
            "# The Last Witness\n\n" + accepted
        )

    @pytest.mark.anyio
    async def test_accepting_setting_lore_is_all_or_nothing_when_stale(
        self, repo: Repository, setting_workspace: Workspace
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        for run_id in ("first", "second"):
            await generate_run(
                new_run(
                    repo,
                    setting_workspace,
                    run_id,
                    setting_lore(repo, setting_workspace, setting),
                ),
                repo,
                setting_llm(),
            )
        first_step = repo.get_steps("first")[-1]
        second_step = repo.get_steps("second")[-1]
        repo.edit_step("first", first_step.step.index, output="**Places**\n\n- One.")
        repo.edit_step("second", second_step.step.index, output="**Places**\n\n- Two.")
        await generate_run(new_run(repo, setting_workspace, "outside", None), repo, setting_llm())
        manager = JobManager(repo, setting_llm(), max_concurrent=1)
        try:
            app = build_app(setting_workspace, repo, manager)
            handler(app, "attach_story")(setting.id, "outside")
            manager.wait("outside", timeout=10)
            (pending,) = repo.pending_setting_lore(setting.id)
            assert pending.run_id == "outside"
            first_versions = [v.output for v in repo.get_steps("first")[-1].versions]
            second_versions = [v.output for v in repo.get_steps("second")[-1].versions]
            # one stale edit refuses the whole acceptance, including the valid edit
            with pytest.raises(ValueError, match="earlier addition changed"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected=ADDED,
                    output="**Places**\n\n- Accepted.",
                    edits=[
                        SettingLoreEdit(
                            "first",
                            first_step.step.index,
                            "**Places**\n\n- One.",
                            "**Places**\n\n- One revised.",
                        ),
                        SettingLoreEdit(
                            "second",
                            second_step.step.index,
                            "**Places**\n\n- Stale.",
                            "**Places**\n\n- Two revised.",
                        ),
                    ],
                )
            assert [v.output for v in repo.get_steps("first")[-1].versions] == first_versions
            assert [v.output for v in repo.get_steps("second")[-1].versions] == second_versions
            assert (repo.get_steps("outside")[-1].status, repo.get_steps("outside")[-1].output) == (
                "review",
                None,
            )
            assert [p.run_id for p in repo.pending_setting_lore(setting.id)] == ["outside"]

            # a draft changed since the review card was built is refused too
            with pytest.raises(ValueError, match="draft changed"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected="**Places**\n\n- Another draft.",
                    output="**Places**\n\n- Accepted.",
                )
            # an earlier addition now in review isn't edited underneath its own review
            repo.review_step("first", first_step.step.index)
            assert [(p.run_id, p.accepted) for p in repo.pending_setting_lore(setting.id)] == [
                ("first", True),
                ("outside", False),
            ]
            with pytest.raises(ValueError, match="is not finished"):
                repo.accept_setting_lore(
                    "outside",
                    pending.step_index,
                    expected=ADDED,
                    output="**Places**\n\n- Accepted.",
                    edits=[
                        SettingLoreEdit(
                            "first",
                            first_step.step.index,
                            "**Places**\n\n- One.",
                            "**Places**\n\n- One revised.",
                        )
                    ],
                )
            assert [v.output for v in repo.get_steps("first")[-1].versions] == first_versions
        finally:
            manager.shutdown()

    def test_a_row_is_chosen_by_its_name(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        first, second = Setting("A", canon="A."), Setting("B", canon="B.")
        repo.save_setting(first)
        repo.save_setting(second)
        app = build_app(setting_workspace, repo, jobs)
        # the list sorted by a column header: the first row shown is B
        evt = gr.SelectData(
            target=None,
            data={"index": [0, 0], "value": "B", "row_value": ["B", "–", "–", "1"]},
        )
        assert handler(app, "select_setting")([first.id, second.id], evt)[0] == second.id

    def test_names_and_glossaries_it_refuses(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        save = handler(build_app(setting_workspace, repo, jobs), "save_setting")
        with pytest.raises(gr.Error, match="can't be called None"):
            save(None, None, " none ", "", "", "C.")
        with pytest.raises(gr.Error, match="give it a folder"):
            save(None, None, "World", "", "glossary.md", "C.")


class TestFixContradictions:
    @pytest.mark.anyio
    async def test_fills_a_suggest_edits_request_for_the_chapters(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        await generate_run(new_run(repo, setting_workspace, "first", lore), repo, setting_llm())
        app = build_app(setting_workspace, repo, jobs)
        view = rendered(app, "first")
        assert view["contradictions"].visible
        assert view["contradictions"].label == "Contradictions with the lore (Setting lore: 1)"
        assert view["contradictions_text"].startswith(
            "**Setting lore**\n\n- Chapter 2 calls the sea salt; the canon says it's sweet."
        )
        assert "on the story's writer model" in view["contradictions_text"]

        kind, _editor, _from_text, action, chosen, box = handler(app, "use_contradictions")("first")
        assert (kind.value, action) == (SUGGEST_EDITS, SUGGEST_EDITS)
        chapters = [r.step.index for r in repo.get_steps("first") if r.step.kind == "chapter"]
        assert chosen == chapters
        assert box.value == (
            f"{CONTRADICTIONS_REQUEST}\n\nFrom Setting lore:\n\n"
            "- Chapter 2 calls the sea salt; the canon says it's sweet."
        )

        # once the chapters change, it may be fixed: hidden until Setting lore is written again
        number = repo.start_round("first", "chat", "rev/model", request="Fix it.")
        repo.add_round_edits("first", number, [(chapters[0], StepEdit("Write", "Wrote", "T."))])
        repo.finish_round("first", number, status="ready")
        apply_decisions(repo, "first", number, {1})
        view = rendered(app, "first")
        assert not view["contradictions"].visible
        assert (
            "Chapters have changed since Setting lore: choose it and **Regenerate**"
            in (view["work_header"])
        )
        with pytest.raises(gr.Error, match="No contradictions with the lore were found"):
            handler(app, "use_contradictions")("first")

    @pytest.mark.anyio
    async def test_hidden_with_none_found(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        lore = setting_lore(repo, setting_workspace, setting)
        llm = setting_llm("**Places**\n\n- A tower.\n\n**Contradictions**\n\nNone.")
        await generate_run(new_run(repo, setting_workspace, "first", lore), repo, llm)
        app = build_app(setting_workspace, repo, jobs)
        assert not rendered(app, "first")["contradictions"].visible
        with pytest.raises(gr.Error, match="No contradictions with the lore were found"):
            handler(app, "use_contradictions")("first")

    def test_the_lore_briefs_fill_a_request_for_the_plan(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        before = brief_in_review(repo, setting_workspace, "first")
        app = build_app(setting_workspace, repo, jobs)
        view = rendered(app, "first")
        assert view["contradictions"].label == "Contradictions with the lore (Lore brief: 1)"
        assert view["contradictions_text"].startswith(f"**Lore brief**\n\n{BRIEF_FOUND}")
        assert "Brainstorm, Plan, on the story's planner model" in view["contradictions_text"]

        _kind, _editor, _from_text, _action, chosen, box = handler(app, "use_contradictions")(
            "first"
        )
        assert chosen == [r.step.index for r in before]
        assert box.value == f"{PLAN_CONTRADICTIONS_REQUEST}\n\nFrom Lore brief:\n\n{BRIEF_FOUND}"

        # once the plan changes, the brief is out of date: hidden until it's written again
        repo.add_version(
            "first", before[-1].step.index, source="revision", model_id="m", output="Fixed."
        )
        assert not rendered(app, "first")["contradictions"].visible

    def test_the_lore_briefs_hide_once_a_chapter_is_drafted(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        brief_in_review(repo, setting_workspace, "first")
        steps = repo.get_steps("first")
        brief = next(r for r in steps if r.step.name == "lore_brief")
        repo.promote_step("first", brief.step.index, output=brief.latest_text or "")
        app = build_app(setting_workspace, repo, jobs)
        assert rendered(app, "first")["contradictions"].visible

        # written from the plan as it is, in review or not yet accepted (the run stopped)
        first = next(r for r in steps if r.step.kind == "chapter").step.index
        repo.add_version("first", first, source="writer", model_id="run/model", output="Ch 1.")
        repo.set_step_status("first", first, "review")
        assert not rendered(app, "first")["contradictions"].visible
        repo.set_step_status("first", first, "pending")
        assert not rendered(app, "first")["contradictions"].visible


BRIEF_FOUND = "- The plan calls the sea salt; the canon says it's sweet. Keep it sweet."


def brief_in_review(repo: Repository, workspace: Workspace, run_id: str) -> list[StepRecord]:
    """A story in a setting paused on its lore brief, which found BRIEF_FOUND: the steps before."""
    setting = Setting("World", canon="The sea is sweet.")
    repo.save_setting(setting)
    new_run(repo, workspace, run_id, setting_lore(repo, workspace, setting))
    steps = repo.get_steps(run_id)
    brief = next(r for r in steps if r.step.name == "lore_brief")
    before = [r for r in steps if r.step.index < brief.step.index]
    for record in before:
        repo.promote_step(run_id, record.step.index, output="Done.")
    repo.add_version(
        run_id,
        brief.step.index,
        source="writer",
        model_id="run/model",
        output=f"**Places**\n\n- The harbour.\n\n**Contradictions**\n\n{BRIEF_FOUND}",
    )
    repo.set_step_status(run_id, brief.step.index, "review")
    repo.set_status(run_id, "awaiting_review")
    return before


class TestChoosingStories:
    @pytest.mark.anyio
    async def test_a_new_story_reads_the_stories_chosen(
        self, repo: Repository, setting_workspace: Workspace, jobs: JobManager
    ) -> None:
        setting = Setting("World", canon="The sea is sweet.")
        repo.save_setting(setting)
        for run_id in ("first", "second"):
            lore = setting_lore(repo, setting_workspace, setting)
            await generate_run(new_run(repo, setting_workspace, run_id, lore), repo, setting_llm())
        second = repo.get_run("second")
        assert second is not None and second.lore is not None
        assert (second.lore.additions, second.lore.left_out) == (("first",), ())

        # the form ticks them as the Lore tab does, unless they were ticked for this setting
        repo.set_adds_to_setting("second", False)
        app = build_app(setting_workspace, repo, jobs)
        box, listed, info, chosen_for = handler(app, "setting_stories")(setting.id)
        assert [run_id for _, run_id in box.choices] == listed == ["first", "second"]
        assert (box.value, box.visible, chosen_for) == (["first"], True, setting.id)
        assert "lore added by 1 story" in info
        box, *_ = handler(app, "setting_stories")(setting.id, ["second"], setting.id)
        assert box.value == ["second"]
        assert handler(app, "setting_stories")(setting.id, ["second"], "other")[0].value == [
            "first"
        ]
        assert "lore added by" not in handler(app, "show_lore")(setting.id, [])
        box, listed, info, chosen_for = handler(app, "setting_stories")(NO_SETTING)
        assert (box.visible, listed, info, chosen_for) == (False, [], "", None)

        # Reuse ticks what the story read, and what's been added since as the Lore tab has it
        repo.set_adds_to_setting("first", False)
        repo.set_adds_to_setting("second", True)
        values = handler(app, "select_in_table")(["second", "first"], select(0, 0))
        *form, stories, listed, chosen_for = values[2:]
        assert (stories.value, chosen_for) == (["first", "second"], setting.id)

        # and the story started reads the ones ticked
        form[2], form[16] = form[2].value, form[16].value  # the genre, the setting
        _tabs, run_id, _ = handler(app, "start_run")(*form, ["first"], listed)
        run = repo.get_run(run_id)
        assert run is not None and run.lore is not None
        assert (run.lore.additions, run.lore.left_out) == (("first",), ("second",))
        assert [path for path, _ in run.lore.files] == [
            "canon.md",
            "added-by-stories/01 The Last Witness.md",
        ]
        jobs.wait(run_id, timeout=10)

        # one added since the form listed them is read as the Lore tab ticks it
        _tabs, run_id, _ = handler(app, "start_run")(*form, ["first"], ["first"])
        run = repo.get_run(run_id)
        assert run is not None and run.lore is not None
        assert (run.lore.additions, run.lore.left_out) == (("first", "second"), ())
        jobs.wait(run_id, timeout=10)


def test_additions_with_the_same_title_are_told_apart() -> None:
    from datetime import UTC, datetime

    from longform_writer.domain import SettingAddition
    from longform_writer.ui import _addition_labels

    when = datetime(2026, 10, 18, tzinfo=UTC)
    additions = [
        SettingAddition("aaaaaaaa1", "Bell", "A.", True, when),
        SettingAddition("bbbbbbbb2", "Bell", "B.", True, when),
        SettingAddition("cccccccc3", "Tower", "C.", True, when),
    ]
    assert _addition_labels(additions) == [
        "Bell (2026-10-18, `aaaaaaaa`)",
        "Bell (2026-10-18, `bbbbbbbb`)",
        "Tower",
    ]
