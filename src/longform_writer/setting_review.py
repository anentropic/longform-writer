"""Review a story's Setting lore by entry, and resolve conflicts between story additions."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from longform_writer.domain import SettingLoreEdit
from longform_writer.lore import contradictions, without_contradictions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from markdown_it.token import Token

RESOLUTION_EXISTING = "existing"
RESOLUTION_NEW = "new"
RESOLUTION_CUSTOM = "custom"
RESOLUTION_LEAVE = "leave"

_MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True})
# a bold topic line, as prompts/setting_lore.md asks for
_BOLD_TOPIC = re.compile(r"^\*\*(.+?)\*\*\s*:?\s*$")
# a top-level list item's marker (bulleted or numbered), leaving its text
_ITEM_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")


@dataclass(frozen=True)
class SettingLoreEntry:
    """One selectable entry of a Setting lore addition, without its bullet marker."""

    topic: str
    text: str


@dataclass(frozen=True)
class SettingLoreReview:
    """The parts of a Setting lore addition a reviewer decides on."""

    entries: tuple[SettingLoreEntry, ...]
    conflicts: tuple[str, ...]


@dataclass(frozen=True)
class EntryDecision:
    """One reviewed entry: its wording, and whether the addition keeps it."""

    entry: SettingLoreEntry
    keep: bool
    text: str


@dataclass(frozen=True)
class ConflictDecision:
    """One reviewed contradiction and the author's chosen resolution."""

    conflict: str
    action: str
    new_lore: str = ""
    target_id: str = ""
    replacement: str = ""


@dataclass(frozen=True)
class ReviewDecision:
    """What accepting a Setting lore review writes, and which earlier additions it revises."""

    output: str
    edits: tuple[SettingLoreEdit, ...]


def decide_review(
    entries: list[EntryDecision],
    conflicts: list[ConflictDecision],
    earlier: dict[str, tuple[int, str]],
) -> ReviewDecision:
    """
    Apply a reviewer's entry and conflict decisions to a Setting lore addition.

    `earlier` maps each editable earlier addition's run id to its (step index, current text).
    A resolved contradiction leaves the addition's unresolved list; revising an earlier
    addition creates a `SettingLoreEdit` carrying the text it was reviewed against, so a
    concurrent change makes the repository refuse the whole acceptance rather than overwrite.
    """
    chosen: list[SettingLoreEntry] = []
    for number, decision in enumerate(entries, 1):
        text = decision.text.strip()
        if not decision.keep:
            continue
        if not text:
            raise ValueError(f"Give Entry {number} its wording, or untick it")
        chosen.append(SettingLoreEntry(decision.entry.topic, text))
    remaining: list[str] = []
    edits: list[SettingLoreEdit] = []
    targeted: set[str] = set()
    for decision in conflicts:
        action = decision.action
        if action in (RESOLUTION_LEAVE, RESOLUTION_EXISTING):
            if decision.target_id or decision.replacement.strip():
                raise ValueError(
                    "Choose 'Use this story's account' or 'Write a custom resolution' to "
                    "revise an earlier addition"
                )
            if action == RESOLUTION_LEAVE:
                remaining.append(decision.conflict)
            continue
        if action not in (RESOLUTION_NEW, RESOLUTION_CUSTOM):
            raise ValueError("Choose how to resolve each contradiction")
        new_lore = decision.new_lore.strip()
        if not new_lore:
            raise ValueError("Write the canon entry for this contradiction's resolution")
        chosen.append(SettingLoreEntry("Setting resolutions", new_lore))
        target_id = decision.target_id
        if not target_id:
            continue
        if target_id not in earlier:
            raise ValueError("An earlier addition this resolution would revise is not editable")
        if target_id in targeted:
            raise ValueError(
                "Two resolutions revise the same earlier addition: resolve them together in one"
            )
        targeted.add(target_id)
        step_index, expected = earlier[target_id]
        replacement = decision.replacement.strip()
        if not replacement:
            raise ValueError("Give the revised text for the earlier addition")
        if replacement == expected.strip():
            raise ValueError(
                "Change the earlier addition's text, or choose 'Keep existing setting lore'"
            )
        edits.append(SettingLoreEdit(target_id, step_index, expected, replacement))
    if not chosen:
        raise ValueError("Keep at least one lore entry in this addition")
    return ReviewDecision(format_lore(chosen, remaining), tuple(edits))


def review_lore(text: str) -> SettingLoreReview:
    """Split a Setting lore addition into topic entries and contradiction bullets."""
    return SettingLoreReview(
        entries=tuple(_entries(without_contradictions(text))),
        conflicts=tuple(_bullets(contradictions(text) or "")),
    )


def format_lore(
    entries: list[SettingLoreEntry],
    conflicts: list[str],
    *,
    contradictions_title: str = "Contradictions",
) -> str:
    """
    Turn reviewed entries and unresolved conflicts back into Setting lore markdown.

    Entries stay grouped by topic, in the order they were reviewed. An empty conflicts list
    omits the Contradictions section: the resolved disputes live only in version history.
    """
    topics: list[str] = []
    grouped: dict[str, list[str]] = {}
    for entry in entries:
        topic = entry.topic.strip()
        body = entry.text.strip()
        if not body:
            continue
        if topic not in grouped:
            topics.append(topic)
            grouped[topic] = []
        grouped[topic].append(body)
    sections: list[str] = []
    for topic in topics:
        rendered = "\n".join(_bullet(body) for body in grouped[topic])
        sections.append(f"**{topic}**\n\n{rendered}" if topic else rendered)
    remaining = [conflict.strip() for conflict in conflicts if conflict.strip()]
    if remaining:
        sections.append(
            f"**{contradictions_title}**\n\n"
            + "\n".join(_bullet(conflict) for conflict in remaining)
        )
    return "\n\n".join(sections)


def _bullet(text: str) -> str:
    lines = text.strip().splitlines()
    if len(lines) == 1:
        return f"- {lines[0]}"
    rest = [line if line[:1] in (" ", "\t") else f"  {line}" for line in lines[1:]]
    return f"- {lines[0]}\n" + "\n".join(rest)


def _entries(body: str) -> list[SettingLoreEntry]:
    entries: list[SettingLoreEntry] = []
    topic = ""
    lines = body.splitlines()
    tokens = _MARKDOWN.parse(body)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.level != 0:
            i += 1
            continue
        if token.type == "heading_open":
            topic = tokens[i + 1].content.strip()
            i += 3  # the heading's inline content and close
            continue
        if token.type == "paragraph_open":
            text = _raw_text(lines, token)
            first, _, rest = text.partition("\n")
            if (bold := _BOLD_TOPIC.match(first.strip())) is not None:
                topic = bold.group(1).strip()
                if rest := rest.strip():
                    entries.append(SettingLoreEntry(topic, rest))
            elif text:
                entries.append(SettingLoreEntry(topic, text))
            i += 3  # the paragraph's inline content and close
            continue
        if token.type in ("bullet_list_open", "ordered_list_open"):
            items, i = _list_items(tokens, i, lines)
            entries.extend(SettingLoreEntry(topic, text) for text in items)
            continue
        if _is_block(token):
            text = _raw_text(lines, token)
            if text:
                entries.append(SettingLoreEntry(topic, text))
        i += 1
    return entries


def _bullets(section: str) -> list[str]:
    if not section.strip():
        return []
    lines = section.splitlines()
    tokens = _MARKDOWN.parse(section)
    bullets: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.level == 0 and token.type in ("bullet_list_open", "ordered_list_open"):
            items, i = _list_items(tokens, i, lines)
            bullets.extend(items)
            continue
        if token.level == 0 and token.type == "heading_open":
            i += 3  # a group heading, not a conflict
            continue
        if token.level == 0 and token.type == "paragraph_open":
            text = _raw_text(lines, token)
            first, _, rest = text.partition("\n")
            if _BOLD_TOPIC.match(first.strip()) is not None:
                text = rest.strip()  # a group label, with its text after it if any
            if text:
                bullets.append(text)
            i += 3
            continue
        if _is_block(token):
            text = _raw_text(lines, token)
            if text:
                bullets.append(text)
        i += 1
    return bullets


def _is_block(token: Token) -> bool:
    """Whether a top-level token is a block not parsed elsewhere (hr is not text)."""
    return token.level == 0 and token.type != "hr" and not token.type.endswith("_close")


def _list_items(tokens: Sequence[Token], start: int, lines: Sequence[str]) -> tuple[list[str], int]:
    """The text of each direct item of the list opened at `start`, and the index after it."""
    items: list[str] = []
    close = tokens[start].type.replace("_open", "_close")
    i = start + 1
    while i < len(tokens):
        token = tokens[i]
        if token.type == close and token.level == 0:
            return items, i + 1
        if token.type == "list_item_open" and token.level == 1:
            text = _item_text(lines, token)
            if text:
                items.append(text)
        i += 1
    return items, i


def _item_text(lines: Sequence[str], item: Token) -> str:
    """A list item's source lines without its own marker, nested items kept intact."""
    if item.map is None:
        return ""
    raw = list(lines[item.map[0] : item.map[1]])
    if not raw:
        return ""
    match = _ITEM_MARKER.match(raw[0])
    raw[0] = match.group(1) if match else raw[0].strip()
    return "\n".join(raw).strip()


def _raw_text(lines: Sequence[str], token: Token) -> str:
    if token.map is None:
        return ""
    return "\n".join(lines[token.map[0] : token.map[1]]).strip()
