"""Prompt templates: one `<name>.md` file per prompt, filled with `str.format` placeholders."""

import html
import re
from string import Formatter
from typing import TYPE_CHECKING

from longform_writer.chapters import chapter_heading as _chapter_heading

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from longform_writer.domain import GlossaryTerm, Lore, PreviousStory

GUIDANCE_SLOT = "{genre_guidance}"

COMMON_PLACEHOLDERS = frozenset(
    {
        "story_prompt",
        "background_context",
        "genre_name",
        "genre_guidance",
        "n_chapters",
        "words_per_chapter",
    }
)
CHAPTER_PLACEHOLDERS = COMMON_PLACEHOLDERS | {"chapter_number"}
# revise.md, sent with the user's feedback in interactive runs
REVISE_PLACEHOLDERS = frozenset({"feedback"})
# chapter_title.md, sent when backfilling a written chapter's title
CHAPTER_TITLE_PLACEHOLDERS = frozenset({"story_title", "chapter_number", "chapter", "genre_name"})

# the chapter editor's and the Revise chat's instructions (rendered with COMMON_PLACEHOLDERS),
# and the prompt sent with feedback in interactive runs
EDITOR_PROMPT = "editor"
EDITOR_DESLOP_PROMPT = "editor_deslop"  # the deslop editor style's (its guidance: `editor`'s)
REVISE_STORY_PROMPT = "revise_story"
REVISE_PROMPT = "revise"
CHAPTER_TITLE_PROMPT = "chapter_title"

_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def load_prompts(prompts_dir: Path) -> dict[str, str]:
    if not prompts_dir.is_dir():
        raise FileNotFoundError(f"Prompts directory not found: {prompts_dir}")
    return {path.stem: path.read_text() for path in sorted(prompts_dir.glob("*.md"))}


def validate_template(template: str, allowed: frozenset[str]) -> list[str]:
    """Return a list of problems with the template's placeholders (empty if valid)."""
    try:
        fields = _field_names(template)
    except ValueError as e:
        return [f"malformed placeholder ({e}); write literal braces as {{{{ and }}}}"]
    return [
        f"unknown placeholder {{{name}}} (allowed: {', '.join(sorted(allowed))})"
        for name in dict.fromkeys(fields)
        if name not in allowed
    ]


def _field_names(template: str) -> list[str]:
    """All replacement field names, including ones nested in format specs like `{a:{b}}`."""
    names: list[str] = []
    for _, name, spec, _ in Formatter().parse(template):
        if name is not None:
            names.append(name)
        if spec:
            names.extend(_field_names(spec))
    return names


def has_guidance_slot(template: str) -> bool:
    """Whether the template really fills {genre_guidance} (an escaped `{{...}}` doesn't)."""
    try:
        return "genre_guidance" in _field_names(template)
    except ValueError:
        return False  # malformed; validate_template reports it


def guidance_block(genre_name: str, guidance: str | None) -> str:
    if not guidance or not guidance.strip():
        return ""
    return f"Genre guidance ({genre_name}):\n{guidance.strip()}"


def background_block(background: str | None) -> str:
    if not background or not background.strip():
        return ""
    return f"Background context:\n\n{background.strip()}"


def previous_story_block(previous: PreviousStory) -> str:
    """
    A sequel's previous story in full, as the steps before the chapters see it.

    Its planning (e.g. character sketches) comes first, labelled as written before its chapters.
    """
    planning = [
        f"## {label} (from its planning, before the chapters were written)\n\n{text.strip()}"
        for label, text in previous.planning
    ]
    if planning:
        planning.insert(0, f'From the planning of the previous story, "{previous.title}":')
    chapters = (
        f"## {_chapter_heading(n, previous.title_of(n - 1))}\n\n{text.strip()}"
        for n, text in enumerate(previous.chapters, 1)
    )
    text = "\n\n".join(
        [*planning, f'The full text of the previous story, "{previous.title}":', *chapters]
    )
    # as render_prompt leaves it, so a replay can find it in the rendered prompt
    return _EXCESS_BLANK_LINES.sub("\n\n", text).strip()


def previous_story_note(previous: PreviousStory) -> str:
    """What later steps see in place of `previous_story_block`: a note and the last chapter."""
    note = (
        f'(The full text of the previous story, "{previous.title}", was given to the planning '
        "steps; the plan and characters carry what you need from it.)"
    )
    if not previous.chapters:
        return note
    last = previous.title_of(len(previous.chapters) - 1)
    chapter = previous.chapters[-1].strip()
    if last:
        chapter = f"Title: {last}\n\n{chapter}"
    text = f"{note}\n\nIt ended with this chapter, for continuity:\n\n{chapter}"
    return _EXCESS_BLANK_LINES.sub("\n\n", text).strip()


def lore_block(lore: Lore) -> str:
    """A setting's lore in full, as the steps before the chapters see it."""
    files = (
        f'<lore_file path="{html.escape(path)}">\n{text.strip()}\n</lore_file>'
        for path, text in lore.files
    )
    text = "\n\n".join(
        [
            f"The setting's lore, in full ({len(lore.files)} files). It is the canon for the "
            "world of this story:",
            *files,
        ]
    )
    # as render_prompt leaves it, so a replay can find it in the rendered prompt
    return _EXCESS_BLANK_LINES.sub("\n\n", text).strip()


def lore_note(lore: Lore) -> str:
    """What the chapters and later steps see in place of `lore_block`."""
    return (
        f"(The setting's lore in full ({len(lore.files)} files) was given to the planning "
        "steps. The lore brief written from it carries what this story needs.)"
    )


# heads a story's story lore in its sequel's background (keep prompts/story_lore.md in sync)
STORY_LORE_HEADING = "Story lore"

# heads the glossary entries the chapter editor gets (keep prompts/editor.md in sync)
GLOSSARY_HEADING = "The setting's glossary"


def glossary_block(terms: Sequence[GlossaryTerm]) -> str:
    """The glossary entries for the terms a chapter uses, for the chapter editor."""
    if not terms:
        return ""
    entries = (
        f"## {term.name}"
        + (f"\n\n*Also: {'; '.join(term.aliases)}*" if term.aliases else "")
        + f"\n\n{term.definition}"
        for term in terms
    )
    return "\n\n".join([f"# {GLOSSARY_HEADING}: the terms this chapter uses", *entries])


def render_prompt(template: str, **values: object) -> str:
    """Fill placeholders, collapsing blank lines left behind by empty slots."""
    text = template.format(**values)
    return _EXCESS_BLANK_LINES.sub("\n\n", text).strip()
