"""A setting's lore: a folder of markdown files, with an optional glossary among them."""

import re
from functools import cache
from pathlib import PurePosixPath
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
    key = glossary_key(glossary)
    terms = parse_glossary(texts[key]) if key in texts else ()
    return Lore(path=str(folder), files=files, glossary=terms)


def glossary_key(glossary: str | None) -> str | None:
    """A glossary's path within the folder as the lore's files are keyed (`./a.md` is `a.md`)."""
    return PurePosixPath(glossary).as_posix() if glossary else None


def has_glossary(folder: Path, paths: Sequence[Path], glossary: str | None) -> bool:
    """Whether the lore files `paths` (in `folder`) include the glossary `load_lore` reads."""
    key = glossary_key(glossary)
    return key is not None and any(p.relative_to(folder).as_posix() == key for p in paths)


def lore_paths(folder: Path) -> list[Path]:
    """The lore's files: every markdown file under `folder` (but hidden ones), in path order."""
    if not folder.is_dir():
        raise LoreError(f"Lore folder not found: {folder}")
    paths: list[Path] = []

    def unreadable(e: OSError) -> None:
        raise e

    try:
        for root, dirs, files in folder.walk(on_error=unreadable):
            dirs[:] = [d for d in dirs if not d.startswith(".")]  # nor walk into `.git`
            paths.extend(
                root / name
                for name in files
                if name.endswith(".md") and not name.startswith(".") and (root / name).is_file()
            )
    except OSError as e:
        raise LoreError(f"Cannot read the lore folder {folder}: {e}") from e
    paths.sort()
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

    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        if not fenced and _SECTION_HEADING.match(line):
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
    and a plural ending is allowed (`-ies` too, for a word ending in a consonant and `y`).
    """
    return [
        term
        for term in glossary
        if any(_pattern(word).search(text) for word in (term.name, *term.aliases))
    ]


@cache  # a run's glossary is the same for every chapter
def _pattern(word: str) -> re.Pattern[str]:
    if len(word) < MIN_TERM_LEN:
        return re.compile(r"(?!)")  # never matches
    flags = 0 if any(c.isupper() for c in word) else re.IGNORECASE
    if re.search(r"[^aeiou\W]y$", word, re.IGNORECASE):  # votary, votaries
        stem, tail = re.escape(word[:-1]), "(?:y|ies)"
    else:
        stem = re.escape(word)
        tail = "(?:e?s)?" if word[-1].isalpha() and not word.endswith("s") else ""
    return re.compile(r"(?<![\w-])" + stem + tail + r"(?![\w-])", flags)


def lore_size(lore: Lore) -> int:
    """Roughly how many tokens the lore takes up: about 4 bytes of text each."""
    return sum(len(text.encode()) for _, text in lore.files) // 4


def tokens_label(tokens: int) -> str:
    """A lore's size for notes, e.g. `~220K tokens`."""
    return f"~{max(1, round(tokens / 1000))}K tokens"
