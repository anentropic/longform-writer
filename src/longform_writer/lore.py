"""A setting's lore: a folder of markdown files, with an optional glossary among them."""

import re
from typing import TYPE_CHECKING

from longform_writer.domain import GlossaryTerm, Lore

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class LoreError(ValueError):
    pass


# a glossary entry is a `### Term` heading, optionally followed by `*Also: alias; alias.*`
_TERM_HEADING = re.compile(r"^###\s+(.+?)\s*$")
_SECTION_HEADING = re.compile(r"^#{1,3}\s")
_ALIASES = re.compile(r"^\*Also:\s*(.+?)\.?\*\s*$", re.IGNORECASE)
# shorter terms and aliases aren't matched in a chapter's text
MIN_TERM_LEN = 3


def load_lore(folder: Path, glossary: str | None = None) -> Lore:
    """
    Read every markdown file under `folder` (but hidden ones), in path order.

    `glossary` is the glossary's path within the folder: its entries are parsed if it's
    there, and it's read with the rest either way.
    """
    paths = lore_paths(folder)
    try:
        files = tuple((path.relative_to(folder).as_posix(), path.read_text()) for path in paths)
    except (OSError, UnicodeDecodeError) as e:
        raise LoreError(f"Cannot read the lore folder {folder}: {e}") from e
    texts = dict(files)
    terms = parse_glossary(texts[glossary]) if glossary and glossary in texts else ()
    return Lore(path=str(folder), files=files, glossary=terms)


def lore_paths(folder: Path) -> list[Path]:
    """The lore's files: every markdown file under `folder` (but hidden ones), in path order."""
    if not folder.is_dir():
        raise LoreError(f"Lore folder not found: {folder}")
    paths = sorted(
        path
        for path in folder.rglob("*.md")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )
    if not paths:
        raise LoreError(f"No markdown files in the lore folder {folder}")
    return paths


def parse_glossary(text: str) -> tuple[GlossaryTerm, ...]:
    """
    A glossary's entries: each `### Term` heading, its `*Also: ...*` aliases, its text.

    An entry runs to the next heading of level 3 or above.
    """
    terms: list[GlossaryTerm] = []
    name: str | None = None
    lines: list[str] = []

    def close() -> None:
        if name is None:
            return
        aliases: list[str] = []
        body: list[str] = []
        for line in lines:
            # the aliases line comes first, before the definition
            if not "".join(body).strip() and (match := _ALIASES.match(line.strip())):
                aliases.extend(a.strip() for a in match.group(1).split(";"))
            else:
                body.append(line)
        terms.append(GlossaryTerm(name, tuple(a for a in aliases if a), "\n".join(body).strip()))

    for line in text.splitlines():
        if _SECTION_HEADING.match(line):
            close()
            heading = _TERM_HEADING.match(line)
            name, lines = (heading.group(1) if heading else None), []
        elif name is not None:
            lines.append(line)
    close()
    return tuple(terms)


def terms_in(text: str, glossary: Sequence[GlossaryTerm]) -> list[GlossaryTerm]:
    """
    The glossary's terms that `text` uses, by name or alias, in glossary order.

    As the glossary's own site links them: case matters for a word with a capital in it,
    and a plural ending is allowed.
    """
    return [
        term
        for term in glossary
        if any(_pattern(word).search(text) for word in (term.name, *term.aliases))
    ]


def _pattern(word: str) -> re.Pattern[str]:
    if len(word) < MIN_TERM_LEN:
        return re.compile(r"(?!)")  # never matches
    flags = 0 if any(c.isupper() for c in word) else re.IGNORECASE
    tail = "(?:e?s)?" if word[-1].isalpha() and not word.endswith("s") else ""
    return re.compile(r"(?<![\w-])" + re.escape(word) + tail + r"(?![\w-])", flags)


def lore_size(lore: Lore) -> int:
    """Roughly how many tokens the lore takes up: about 4 bytes of text each."""
    return sum(len(text.encode()) for _, text in lore.files) // 4


def tokens_label(tokens: int) -> str:
    """A lore's size for notes, e.g. `~220K tokens`."""
    return f"~{max(1, round(tokens / 1000))}K tokens"
