"""Review a story's Setting lore by entry, and resolve conflicts between story additions."""

import re
from dataclasses import dataclass

from longform_writer.domain import SettingLoreEdit
from longform_writer.lore import contradictions, without_contradictions

RESOLUTION_EXISTING = "existing"
RESOLUTION_NEW = "new"
RESOLUTION_CUSTOM = "custom"
RESOLUTION_LEAVE = "leave"

# bold or markdown topic headings, as prompts/setting_lore.md asks for
_BOLD_TOPIC = re.compile(r"^\s*\*\*(.+?)\*\*\s*:?\s*$")
_MD_TOPIC = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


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
        if action == RESOLUTION_LEAVE:
            remaining.append(decision.conflict)
            continue
        if action == RESOLUTION_EXISTING:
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
    fenced = False
    current: list[str] | None = None
    current_topic = topic

    def flush() -> None:
        nonlocal current
        if current is not None:
            text = "\n".join(current).strip()
            if text:
                entries.append(SettingLoreEntry(current_topic, text))
            current = None

    for line in body.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        if not fenced:
            if bold := _BOLD_TOPIC.match(line):
                flush()
                topic = bold.group(1).strip()
                continue
            if heading := _MD_TOPIC.match(line):
                flush()
                topic = heading.group(2).strip()
                continue
            if bullet := _BULLET.match(line):
                # a horizontal rule is not a bullet
                if bullet.group(1).strip("*_ -") == "":
                    continue
                flush()
                current = [bullet.group(1)]
                current_topic = topic
                continue
            if not line.strip() and current is None:
                continue
        if current is None:
            current = [line]
            current_topic = topic
        else:
            current.append(line)
    flush()
    return entries


def _bullets(section: str) -> list[str]:
    bullets: list[str] = []
    current: list[str] | None = None
    fenced = False
    for line in section.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        if not fenced:
            if bullet := _BULLET.match(line):
                if bullet.group(1).strip("*_ -") == "":
                    continue
                if current is not None:
                    bullets.append("\n".join(current).strip())
                current = [bullet.group(1)]
                continue
            if section.strip() and not bullets and current is None:
                current = []
        if current is not None and (line.strip() or not bullets):
            current.append(line)
    if current is not None:
        text = "\n".join(current).strip()
        if text:
            bullets.append(text)
    if not bullets and section.strip():
        return [section.strip()]
    return bullets
