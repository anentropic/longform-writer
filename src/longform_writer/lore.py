"""A setting's lore: a folder of markdown files, with an optional glossary among them."""

import os
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from longform_writer.domain import GlossaryTerm, Lore

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from longform_writer.domain import Setting, SettingAddition


class LoreError(ValueError):
    pass


class EmptyLoreFolder(LoreError):
    """A lore folder with no markdown files: a setting's canon can still be its lore."""


# a glossary entry is a `### Term` heading, optionally followed by `*Also: alias; alias.*`
_TERM_HEADING = re.compile(r"^###\s+(.+?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_SECTION_HEADING = re.compile(r"^#{1,3}\s")
_ALIASES = re.compile(r"^\*Also:\s*(.+?)\.?\*\s*$", re.IGNORECASE)
# shorter terms and aliases aren't matched in a chapter's text
MIN_TERM_LEN = 3
# more is no setting's lore: a folder like `~` mistyped for one
MAX_FILES = 2000


def load_lore(folder: Path, glossary: str | None = None, name: str = "") -> Lore:
    """
    Read every markdown file under `folder` (but hidden ones), in path order.

    `glossary` is the glossary's path within the folder: its entries are parsed if it's
    there, and it's read with the rest either way.
    """
    paths = lore_paths(folder)
    try:
        files = tuple(
            (path.relative_to(folder).as_posix(), path.read_text(encoding="utf-8-sig"))
            for path in paths
        )
    except (OSError, UnicodeDecodeError) as e:
        raise LoreError(f"Cannot read the lore folder {folder}: {e}") from e
    texts = dict(files)
    key = glossary_key(glossary)
    terms = parse_glossary(texts[key]) if key in texts else ()
    return Lore(path=str(folder), files=files, glossary=terms, name=name)


# the files a setting's lore has besides its folder's: its canon written in the Lore tab,
# and what each of its stories added
CANON_FILE = "canon.md"
ADDED_FOLDER = "added-by-stories"


def setting_folder(setting: Setting, base: Path) -> Path | None:
    """The setting's folder, `~` expanded: a relative one is from `base` (config.yaml's)."""
    if not setting.folder.strip():
        return None
    return Path(os.path.normpath(base / Path(setting.folder.strip()).expanduser()))


def load_setting(
    setting: Setting,
    base: Path,
    additions: Sequence[SettingAddition] = (),
    chosen: Collection[str] | None = None,
    shown: Collection[str] | None = None,
    *,
    allow_empty: bool = False,
) -> Lore:
    """
    A setting's lore as a story in it reads it: its folder's, its canon, and its additions.

    Only the additions `included` are read, each as a file of its own after the canon: those
    of the stories `chosen` (run ids), if given, else as the Lore tab ticks them.
    `allow_empty` is for adding a story to a setting that has no lore at all (no folder, canon
    or stories added): its Setting lore then gathers everything, rather than refusing to
    attach. A folder with no markdown in it still isn't allowed to pass as empty.
    """
    additions = with_chosen(additions, chosen, shown)
    folder = setting_folder(setting, base)
    lore = Lore(path=str(folder or ""), files=(), name=setting.name)
    if folder is not None:
        try:
            lore = load_lore(folder, setting.glossary, setting.name)
        except EmptyLoreFolder:
            if not (setting.canon.strip() or any(a.included for a in additions)):
                raise
    files = list(lore.files)
    read = read_additions(additions)
    if (clash := lore_tab_clash(setting, [path for path, _ in files], read)) is not None:
        raise LoreError(clash)
    if setting.canon.strip():
        files.append((CANON_FILE, setting.canon.strip()))
    files.extend(
        (
            f"{ADDED_FOLDER}/{n:02d} {_file_name(a.title)}.md",
            f"# {a.title}\n\n{without_contradictions(a.text)}",
        )
        for n, a in enumerate(read, 1)
    )
    empty = allow_empty and folder is None and not setting.canon.strip() and not additions
    if not files and not empty:
        raise LoreError(f"The setting {setting.name} has no lore: give it a folder or canon")
    return replace(
        lore,
        files=tuple(files),
        setting_id=setting.id,
        additions=tuple(a.run_id for a in read),
        left_out=tuple(a.run_id for a in additions if not a.included),
    )


def with_chosen(
    additions: Sequence[SettingAddition],
    chosen: Collection[str] | None,
    shown: Collection[str] | None = None,
) -> list[SettingAddition]:
    """
    The additions, included if their story is `chosen` (None: as the Lore tab has them).

    Only those `shown` with the choice, if given: one added since keeps the Lore tab's tick.
    """
    if chosen is None:
        return list(additions)
    return [
        replace(a, included=a.run_id in chosen) if shown is None or a.run_id in shown else a
        for a in additions
    ]


def read_additions(additions: Sequence[SettingAddition]) -> list[SettingAddition]:
    """The included additions with lore left once their contradictions are taken out."""
    return [a for a in additions if a.included and without_contradictions(a.text)]


def lore_tab_clash(
    setting: Setting, paths: Sequence[str], read: Sequence[SettingAddition]
) -> str | None:
    """Why the setting's folder files (`paths`, relative) clash with the Lore tab's, if so."""
    for path in paths:
        if (path == CANON_FILE and setting.canon.strip()) or (
            path.startswith(f"{ADDED_FOLDER}/") and read
        ):
            return (
                f"The setting {setting.name}'s folder has its own {path}, which clashes with "
                "the lore the Lore tab adds: rename it"
            )
    return None


def _file_name(title: str) -> str:
    """A story's title as a file name: no path separators or other awkward characters."""
    return re.sub(r"[^\w ,.'()-]+", "-", title).strip(" .-") or "story"


# the Contradictions section the story lore and setting lore end with (keep
# prompts/story_lore.md and prompts/setting_lore.md in sync): under a markdown heading, or
# a heading in bold, maybe as a bullet with the section's start after it on the same line
_MARKDOWN_HEADING = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_BOLD_HEADING = re.compile(r"^\s*(?:[-*+]\s+)?\*\*(.+?)\*\*:?(.*)$")
CONTRADICTIONS_HEADING = "Contradictions"
# a section saying there are none: its first line says so, as in "None found." or "None:
# the chapters keep to it.", without going on to one ("…, but chapter 3 …"), and nothing
# follows it; a contradiction missed hides the Fix contradictions button (and is shared as
# lore), so when in doubt it's one
_NOTHING = re.compile(
    r"\W*(?:none|nothing|n/?a|there (?:are|were) none|"
    r"(?:i found |there (?:are|were) )?no contradictions)\b(.*)",
    re.IGNORECASE,
)
_GOES_ON = re.compile(
    r"\b(?:but|except|however|though|although|apart|save|yet|whereas|while|one|only|other)\b"
    r"|;|:.*:",
    re.IGNORECASE,
)


# the heading, maybe worded as "Contradictions found" or "Contradictions with the lore",
# but not "Contradictions of the Old Faith", a heading of the lore's own
_HEADING = re.compile(
    rf"{CONTRADICTIONS_HEADING}(?:\s+(?:found|noted|identified|with\b.*)|\s*\(.*\))?",
    re.IGNORECASE,
)


def _is_contradictions(heading: str) -> bool:
    return _HEADING.fullmatch(heading.strip("*_:. ")) is not None


def _contradictions_section(lines: Sequence[str]) -> tuple[int, list[str], int] | None:
    """
    The Contradictions section's heading line, its text's lines, and the line after it.

    Under a markdown heading it runs to the next heading as high as its own; in bold, to
    the end (the prompts ask for it last), since bold lines inside it may be its own.
    """
    # the last: the prompts ask for it at the end
    for i in reversed(range(len(lines))):
        line = lines[i]
        if (md := _MARKDOWN_HEADING.match(line)) and _is_contradictions(md.group(2)):
            level = len(md.group(1))
            end = next(
                (
                    j
                    for j in range(i + 1, len(lines))
                    if (m := _MARKDOWN_HEADING.match(lines[j])) and len(m.group(1)) <= level
                ),
                len(lines),
            )
            return i, list(lines[i + 1 : end]), end
        if (bold := _BOLD_HEADING.match(line)) and _is_contradictions(bold.group(1)):
            return i, [bold.group(2), *lines[i + 1 :]], len(lines)
    return None


def contradictions(text: str) -> str | None:
    """The Contradictions section of a story lore or setting lore, if it lists any."""
    if (section := _contradictions_section(text.splitlines())) is None:
        return None
    found = "\n".join(section[1]).strip()
    first, _, rest = found.partition("\n")
    # the first line may be the bullet saying there are none
    if not found or (
        (nothing := _NOTHING.fullmatch(first))
        and not _GOES_ON.search(nothing.group(1))
        and not rest.strip()
    ):
        return None
    return found


def without_contradictions(text: str) -> str:
    """
    A story lore or setting lore without its Contradictions section, to share as lore.

    They're open questions for the author, not the world's: neither side is canon yet.
    """
    lines = text.splitlines()
    if (section := _contradictions_section(lines)) is None:
        return text.strip()
    start, _, end = section
    return "\n".join([*lines[:start], *lines[end:]]).strip()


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
            if len(paths) > MAX_FILES:
                raise LoreError(
                    f"More than {MAX_FILES} markdown files in {folder}: is it the lore folder?"
                )
    except OSError as e:
        raise LoreError(f"Cannot read the lore folder {folder}: {e}") from e
    paths.sort()
    if not paths:
        raise EmptyLoreFolder(f"No markdown files in the lore folder {folder}")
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

    fence: str | None = None  # the open code fence, closed by one like it
    for line in text.splitlines():
        if match := _FENCE.match(line):
            mark = match.group(1)
            if fence is None:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = None
        if fence is None and _SECTION_HEADING.match(line):
            close()
            heading = _TERM_HEADING.match(line)
            # `### *Term*` is the term
            name, lines = (heading.group(1).strip("*_ ") if heading else None), []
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


@lru_cache(maxsize=4096)  # a run's glossary is the same for every chapter
def _pattern(word: str) -> re.Pattern[str]:
    if len(word) < MIN_TERM_LEN:
        return re.compile(r"(?!)")  # never matches
    flags = 0 if any(c.isupper() for c in word) else re.IGNORECASE
    if re.search(r"[^aeiou\W]y$", word, re.IGNORECASE):  # votary, votaries
        stem, tail = word[:-1], "(?:y|ies)"
    else:
        stem = word
        tail = "(?:e?s)?" if word[-1].isalpha() and not word.endswith("s") else ""
    # a term of several words may be split across lines
    stem = r"\s+".join(re.escape(part) for part in stem.split())
    return re.compile(r"(?<![\w-])" + stem + tail + r"(?![\w-])", flags)


def lore_size(lore: Lore) -> int:
    """Roughly how many tokens the lore takes up: about 4 bytes of text each."""
    return sum(len(text.encode()) for _, text in lore.files) // 4


def tokens_label(tokens: int) -> str:
    """A lore's size for notes, e.g. `~220K tokens`."""
    return f"~{max(1, round(tokens / 1000))}K tokens"
