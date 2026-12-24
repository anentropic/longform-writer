"""A setting's lore: reading the folder, who sees it in full, and the editor's glossary."""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from longform_writer import lore as lore_module
from longform_writer.config import load_workspace
from longform_writer.domain import GlossaryTerm, Lore, NewRun
from longform_writer.editor import editor_message
from longform_writer.export import lore_line, metadata, summary_markdown
from longform_writer.lore import LoreError, load_lore, parse_glossary, terms_in
from longform_writer.pipeline import generate_run, plan_completion, plan_steps, revision_history
from longform_writer.prompts import GLOSSARY_HEADING, lore_block, lore_note
from longform_writer.revise import editor_pass

from .conftest import (
    MINIMAL_PROMPTS,
    TITLE_CONFIG,
    TITLE_PROMPTS,
    FakeLLM,
    finish_run,
    last_prompt,
    make_editor,
    title_llm,
    user_prompts,
    write_workspace,
)

if TYPE_CHECKING:
    from longform_writer.config import Workspace
    from longform_writer.db import Repository
    from longform_writer.domain import EditorSettings

GLOSSARY = """\
# Glossary

*Definitions of the corpus's invented terminology.*

## A

### Archon

*Also: Archons; the Keepers.*

A direction along which the world is kept coherent.

### ash-reader

One who reads the future in a burned token.

## C

### ceiling (disambiguation)

Two senses.

### ox

Too short to match.
"""

LORE = Lore(
    path="/lore",
    files=(("cultures/burners.md", "# Burners\n\nThey burn tokens."), ("index.md", "# World")),
    glossary=(
        GlossaryTerm("Archon", ("Archons", "the Keepers"), "A direction of coherence."),
        GlossaryTerm("ash-reader", (), "One who reads ash."),
    ),
)

LORE_CONFIG = TITLE_CONFIG.replace(
    "  chapters:\n", "  lore_brief:\n    type: lore\n    label: Lore brief\n  chapters:\n"
)
LORE_PROMPTS = {**TITLE_PROMPTS, "lore_brief": "Brief the lore.\n\n{genre_guidance}"}


@pytest.fixture
def lore_workspace(tmp_path: Path) -> Workspace:
    """A workspace whose pipeline has a lore brief before the chapters, and Finalise."""
    return load_workspace(write_workspace(tmp_path, config=LORE_CONFIG, prompts=LORE_PROMPTS))


def lore_run(
    repo: Repository,
    workspace: Workspace,
    lore: Lore | None = LORE,
    editor: EditorSettings | None = None,
) -> str:
    settings = workspace.config.run_defaults
    steps = plan_steps(
        workspace,
        genre_name="Noir",
        story_prompt="A burner's daughter.",
        planner_model="planner/model",
        writer_model="writer/model",
        settings=settings,
        background="The primer.",
        lore=lore,
    )
    repo.create_run(
        NewRun(
            id="run1",
            planner_model="planner/model",
            writer_model="writer/model",
            genre_name="Noir",
            genre_context_name="Noir",
            genre_guidance={},
            story_prompt="A burner's daughter.",
            settings=settings,
            background="The primer.",
            lore=lore,
            editor=editor,
        ),
        steps,
    )
    return "run1"


class TestLoadLore:
    def test_reads_every_markdown_file_in_path_order(self, tmp_path: Path) -> None:
        (tmp_path / "world").mkdir()
        (tmp_path / "world" / "dragons.md").write_text("# Dragons")
        (tmp_path / "index.md").write_text("# World")
        (tmp_path / "notes.txt").write_text("not lore")
        (tmp_path / ".cache").mkdir()
        (tmp_path / ".cache" / "old.md").write_text("hidden")
        lore = load_lore(tmp_path)
        assert lore.path == str(tmp_path)
        assert lore.files == (("index.md", "# World"), ("world/dragons.md", "# Dragons"))
        assert lore.glossary == ()

    def test_parses_the_glossary_and_keeps_it_with_the_rest(self, tmp_path: Path) -> None:
        (tmp_path / "appendices").mkdir()
        (tmp_path / "appendices" / "glossary.md").write_text(GLOSSARY)
        lore = load_lore(tmp_path, "appendices/glossary.md")
        assert [path for path, _ in lore.files] == ["appendices/glossary.md"]
        assert [t.name for t in lore.glossary] == [
            "Archon",
            "ash-reader",
            "ceiling (disambiguation)",
            "ox",
        ]

    def test_a_glossary_it_doesnt_have_is_no_glossary(self, tmp_path: Path) -> None:
        (tmp_path / "index.md").write_text("# World")
        assert load_lore(tmp_path, "appendices/glossary.md").glossary == ()

    def test_an_unreadable_folder_is_a_lore_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "index.md").write_text("# World")

        def walk(self: Path, on_error: Any = None) -> Any:
            on_error(PermissionError(13, "Permission denied", str(self / "sealed")))
            yield from ()

        monkeypatch.setattr(Path, "walk", walk)
        with pytest.raises(LoreError, match="Cannot read the lore folder .*Permission denied"):
            load_lore(tmp_path)

    def test_refuses_a_folder_too_big_to_be_lore(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(lore_module, "MAX_FILES", 2)
        for name in ("a", "b", "c"):
            (tmp_path / f"{name}.md").write_text("# Notes")
        with pytest.raises(LoreError, match="More than 2 markdown files"):
            load_lore(tmp_path)

    def test_refuses_a_missing_or_empty_folder(self, tmp_path: Path) -> None:
        with pytest.raises(LoreError, match="not found"):
            load_lore(tmp_path / "nowhere")
        with pytest.raises(LoreError, match="No markdown"):
            load_lore(tmp_path)


def test_a_lore_file_s_path_cant_break_its_wrapper() -> None:
    lore = Lore(path="/lore", files=(('a "b" <c>.md', "Text."),))
    assert '<lore_file path="a &quot;b&quot; &lt;c&gt;.md">' in lore_block(lore)


class TestGlossary:
    def test_entries_have_their_aliases_and_text(self) -> None:
        archon, reader, *_ = parse_glossary(GLOSSARY)
        assert archon == GlossaryTerm(
            "Archon",
            ("Archons", "the Keepers"),
            "A direction along which the world is kept coherent.",
        )
        assert reader == GlossaryTerm(
            "ash-reader", (), "One who reads the future in a burned token."
        )

    def test_aliases_are_split_on_semicolons_only(self) -> None:
        (term,) = parse_glossary("### Grey\n\n*Also: Ash, the Grey; Grey Ash.*\n\nA god.")
        assert term.aliases == ("Ash, the Grey", "Grey Ash")

    def test_a_fenced_block_is_part_of_its_entry(self) -> None:
        (term, other) = parse_glossary(
            "### Ward\n\nA sign.\n\n```\n# drawn so\n### not a term\n```\n\nKept.\n\n### Veil\n\nV."
        )
        assert term.name == "Ward"
        assert term.definition.endswith("### not a term\n```\n\nKept.")
        assert other.name == "Veil"

    def test_a_fence_is_closed_by_one_like_it(self) -> None:
        (term,) = parse_glossary("### Ward\n\n````\n~~~\n```\n### not a term\n````\n\nKept.")
        assert term.definition.endswith("### not a term\n````\n\nKept.")

    def test_a_heading_s_closing_hashes_and_emphasis_arent_the_name(self) -> None:
        assert [t.name for t in parse_glossary("### Votary ###\n\nV.\n\n### *Veil*\n\nW.")] == [
            "Votary",
            "Veil",
        ]

    def test_terms_in_text_by_name_or_alias(self) -> None:
        terms = parse_glossary(GLOSSARY)

        def names(text: str) -> list[str]:
            return [t.name for t in terms_in(text, terms)]

        assert names("The Archons held.") == ["Archon"]  # a plural
        assert names("Ask the Keepers.") == ["Archon"]  # an alias
        assert names("the archon") == []  # a capital in the term: case matters
        assert names("Two Ash-Readers came.") == ["ash-reader"]  # none: it doesn't
        assert names("archonic, unash-reader") == []  # whole words only
        assert names("An ox, a ceiling.") == []  # too short; a disambiguation heading

    def test_a_term_ending_in_y_matches_its_ies_plural(self) -> None:
        terms = parse_glossary("### votary\n\nOne vowed.\n\n### Alloy\n\nMixed.")
        assert [t.name for t in terms_in("Three votaries knelt.", terms)] == ["votary"]
        assert [t.name for t in terms_in("A votary knelt.", terms)] == ["votary"]
        assert [t.name for t in terms_in("Two Alloys.", terms)] == ["Alloy"]
        assert terms_in("votar", terms) == []

    def test_a_term_of_several_words_may_be_split_across_lines(self) -> None:
        terms = parse_glossary("### Silver Gate\n\nA gate.")
        assert terms_in("by the Silver\nGate", terms) == list(terms)
        assert terms_in("by the Silver  Gates", terms) == list(terms)

    def test_the_editor_gets_the_entries_for_the_terms_its_chapter_uses(
        self, repo: Repository, lore_workspace: Workspace
    ) -> None:
        run_id = lore_run(repo, lore_workspace)
        steps = repo.get_steps(run_id)
        chapter = next(r for r in steps if r.step.kind == "chapter")
        editor = make_editor(lore_workspace)
        message = editor_message(
            steps, chapter, "The Archons watched.", editor, glossary=LORE.glossary
        )
        glossary, edit = message.split(f"# {chapter.step.label}: edit this chapter")
        assert f"# {GLOSSARY_HEADING}: the terms this chapter uses" in glossary
        assert "## Archon\n\n*Also: Archons; the Keepers*\n\nA direction of coherence." in glossary
        assert "ash-reader" not in glossary
        assert edit.strip() == "The Archons watched."
        # nothing used, no glossary
        assert GLOSSARY_HEADING not in editor_message(
            steps, chapter, "Rain.", editor, glossary=LORE.glossary
        )


class TestPipeline:
    def test_the_lore_brief_is_only_for_a_run_with_lore(self, lore_workspace: Workspace) -> None:
        def names(lore: Lore | None) -> list[str]:
            steps = plan_steps(
                lore_workspace,
                genre_name="Noir",
                story_prompt="A prompt.",
                planner_model="p",
                writer_model="w",
                settings=lore_workspace.config.run_defaults,
                lore=lore,
            )
            return [s.name for s in steps if s.kind != "chapter"]

        assert names(LORE) == ["brainstorm", "plan", "lore_brief", "title"]
        assert names(None) == ["brainstorm", "plan", "title"]

    @pytest.mark.anyio
    async def test_planning_reads_the_lore_in_full_and_the_rest_get_a_note(
        self, repo: Repository, lore_workspace: Workspace
    ) -> None:
        llm = title_llm()
        run_id = lore_run(repo, lore_workspace)
        await generate_run(run_id, repo, llm)

        full, note = lore_block(LORE), lore_note(LORE)
        brainstorm = repo.get_steps(run_id)[0].step.prompt
        assert "Background context:\n\nThe primer.\n\n" + full in brainstorm
        assert full.startswith("The setting's lore, in full (2 files).")
        assert '<lore_file path="cultures/burners.md">\n# Burners\n\nThey burn tokens.\n' in full
        seen = {last_prompt(m).splitlines()[0]: user_prompts(m)[0] for _, m in llm.calls}
        for prompt in ("Make the plan.", "Brief the lore."):
            assert full in seen[prompt]
        for prompt in ("Write chapter 1.", "Finish with chapter 3.", "Title it."):
            assert note in seen[prompt]
            assert "They burn tokens." not in seen[prompt]
            assert "The primer." in seen[prompt]  # the background, as ever
        # the brief itself is replayed to the chapters
        chapter = next(m for _, m in llm.calls if last_prompt(m).startswith("Write chapter 1."))
        assert "Brief the lore." in "\n".join(user_prompts(chapter))

    @pytest.mark.anyio
    async def test_revising_keeps_each_steps_view(
        self, repo: Repository, lore_workspace: Workspace
    ) -> None:
        run_id = lore_run(repo, lore_workspace)
        await generate_run(run_id, repo, title_llm())
        steps = repo.get_steps(run_id)
        brief = next(r for r in steps if r.step.name == "lore_brief")
        chapter = next(r for r in steps if r.step.kind == "chapter")
        full = lore_block(LORE)
        assert full in user_prompts(revision_history(steps, brief, None, LORE))[0]
        assert full not in user_prompts(revision_history(steps, chapter, None, LORE))[0]

    @pytest.mark.anyio
    async def test_the_editor_gets_the_glossary(
        self, repo: Repository, lore_workspace: Workspace
    ) -> None:
        llm = FakeLLM(
            reply=lambda _m, p: (
                "Title: T\nTeaser: T.\nSynopsis:\nS.\nAuthor's notes:\nN."
                if p.startswith("Title it")
                else "An ash-reader spoke."
            )
        )
        run_id = lore_run(repo, lore_workspace, editor=make_editor(lore_workspace))
        await generate_run(run_id, repo, llm)
        sent = [user_prompts(m)[-1] for _, m in llm.editor_calls]
        assert sent
        assert all("## ash-reader\n\nOne who reads ash." in message for message in sent)

    @pytest.mark.anyio
    async def test_a_write_tab_editor_pass_gets_the_glossary(
        self, repo: Repository, lore_workspace: Workspace
    ) -> None:
        def reply(_m: Any, p: str) -> str:
            if p.startswith("Title it"):
                return "Title: T\nTeaser: T.\nSynopsis:\nS.\nAuthor's notes:\nN."
            return "An ash-reader spoke."

        run_id = lore_run(repo, lore_workspace)  # no editor while it was written
        await generate_run(run_id, repo, FakeLLM(reply=reply))
        number = repo.start_round(run_id, "editor", "ed/model")
        llm = FakeLLM(reply=reply)
        await editor_pass(repo, lore_workspace, run_id, number, llm)
        sent = [user_prompts(m)[-1] for _, m in llm.editor_calls]
        assert sent
        assert all("## ash-reader\n\nOne who reads ash." in message for message in sent)

    def test_completion_keeps_the_lore(self, repo: Repository, lore_workspace: Workspace) -> None:
        run_id = lore_run(repo, lore_workspace)
        finish_run(repo)
        run = repo.get_run(run_id)
        assert run is not None and run.lore == LORE
        _start, added = plan_completion(lore_workspace, run, repo.get_steps(run_id))
        assert [s.name for s in added] == ["title"]  # redone: an old-style Finalise


def test_a_run_without_lore_has_none(repo: Repository, tmp_path: Path) -> None:
    workspace = load_workspace(write_workspace(tmp_path, prompts=MINIMAL_PROMPTS))
    run_id = lore_run(repo, workspace, lore=None)
    run = repo.get_run(run_id)
    assert run is not None and run.lore is None
    assert "lore" not in summary_markdown(run).lower()


def test_exports_say_what_the_lore_was(repo: Repository, lore_workspace: Workspace) -> None:
    run_id = lore_run(repo, lore_workspace)
    run = repo.get_run(run_id)
    assert run is not None
    summary = summary_markdown(run)
    assert "*Lore: 2 files from `/lore` (~1K tokens, with 2 glossary terms)." in summary
    assert "The editor got" not in summary  # it has no editor
    with_editor = replace(run, editor=make_editor(lore_workspace))
    assert "The editor got the glossary entries" in summary_markdown(with_editor)
    data = metadata(run, repo.get_steps(run_id))
    assert data["lore"] == {
        "name": "",
        "path": "/lore",
        "files": ["cultures/burners.md", "index.md"],
        "glossary_terms": 2,
    }


def test_listing_runs_leaves_their_lore_out(repo: Repository, lore_workspace: Workspace) -> None:
    run_id = lore_run(repo, lore_workspace)
    (listed,) = repo.list_runs()
    assert (listed.id, listed.lore) == (run_id, None)
    run = repo.get_run(run_id)
    assert run is not None and run.lore == LORE


def test_a_copy_keeps_the_lore(repo: Repository, lore_workspace: Workspace) -> None:
    run_id = lore_run(repo, lore_workspace)
    repo.copy_run(run_id, "copy")
    copy = repo.get_run("copy")
    assert copy is not None and copy.lore == LORE
    repo.delete_run(run_id)
    assert repo.get_run("copy") is not None


def test_the_lore_line_names_lore_steps_only_when_there_are_some() -> None:
    lore = Lore(path="/lore", files=(("a.md", "A."),))
    assert "lore steps" not in lore_line(lore, editor=False)
    assert "The planning steps and the lore steps after the chapters read it in full" in (
        lore_line(lore, editor=False, lore_steps=True)
    )
