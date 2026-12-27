"""Chapter titles: parsing, formatting and presentation helpers."""

import re
from typing import Protocol

from longform_writer.domain import PlannedStep, StepRecord

_CHAPTER_TITLE_LINE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?Title(?:\*\*|__)?\s*:[ \t]*(.*)$", re.I
)
TITLE_DECORATION = " \t\r\n#*_>\"'“”‘’"
_MAX_TITLE = 120

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def normalize_title(text: str) -> str | None:
    """A model's title as one clean line, or None if nothing is left."""
    cleaned = " ".join(text.split()).strip(TITLE_DECORATION)
    if not cleaned:
        return None
    return cleaned[:_MAX_TITLE].rstrip(TITLE_DECORATION) or None


def parse_chapter(text: str) -> tuple[str | None, str]:
    """
    Split an optional leading `Title:` line from a chapter reply.

    Replies without it (custom prompts, older chapters, or a model that ignored the request)
    remain untitled chapters of the whole reply. A `Title:` line needs prose after it, else
    the whole reply is left as prose and fails the usual length check.
    """
    lines = text.splitlines(keepends=True)
    first = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    if first == len(lines):
        return None, text.strip()
    match = _CHAPTER_TITLE_LINE.match(lines[first].rstrip("\r\n"))
    if match is None:
        return None, text.strip()
    title = normalize_title(match.group(1))
    body = "".join(lines[first + 1 :]).strip()
    if title is None or not body:
        return None, text.strip()
    return title, body


def format_chapter(title: str | None, prose: str) -> str:
    """A chapter as replayed in later prompts: its title line, then its clean prose."""
    return f"Title: {title}\n\n{prose}" if title else prose


def parse_title(text: str) -> str | None:
    """A title-only reply, tolerating a `Title:` prefix, Markdown heading or quotes."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    line = lines[0]
    if match := _CHAPTER_TITLE_LINE.match(line):
        line = match.group(1)
    line = re.sub(r"^(?:#{1,6}\s*)?", "", line)
    return normalize_title(line)


def number_words(number: int) -> str:
    """An integer in English words, e.g. 23 -> 'twenty-three' (digits beyond 999 fall back)."""
    if number < 0:
        return f"minus {number_words(-number)}"
    if number < 20:
        return _ONES[number]
    if number < 100:
        tens, ones = divmod(number, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if number < 1000:
        hundreds, rest = divmod(number, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    if number < 1_000_000:
        thousands, rest = divmod(number, 1000)
        return f"{number_words(thousands)} thousand" + (f" {number_words(rest)}" if rest else "")
    return str(number)


def _word_key(text: str) -> str:
    return "-".join(text.casefold().replace("-", " ").split())


_WORD_NUMBERS: dict[str, int] = {_word_key(number_words(n)): n for n in range(1, 1000)}


def word_number_value(text: str) -> int | None:
    """The number an English word number names (e.g. `twenty-three` -> 23), if any."""
    return _WORD_NUMBERS.get(_word_key(text))


def _word_number(number: int) -> str:
    return "-".join(part.capitalize() for part in number_words(number).split(" "))


def chapter_heading(number: int, title: str | None) -> str:
    """`Chapter Three - A Title` when titled, else the existing `Chapter 3`."""
    if title:
        return f"Chapter {_word_number(number)} - {title}"
    return f"Chapter {number}"


class LabeledStep(Protocol):
    @property
    def label(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def chapter_number(self) -> int | None: ...


def chapter_label(step: LabeledStep, title: str | None) -> str:
    """A step's display label, with its chapter number written out when it has a title."""
    if step.kind == "chapter" and isinstance(step.chapter_number, int):
        return chapter_heading(step.chapter_number, title)
    return step.label


def step_of(item: PlannedStep | StepRecord) -> PlannedStep:
    """The planned step behind a step or step record."""
    return item.step if isinstance(item, StepRecord) else item


def record_label(record: PlannedStep | StepRecord) -> str:
    """A step or step record's display label, using a chapter's title when it has one."""
    if isinstance(record, StepRecord):
        return chapter_label(record.step, record.display_title)
    return chapter_label(record, None)
