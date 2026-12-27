"""Tests for chapter title parsing, formatting and presentation."""

from longform_writer.chapters import (
    chapter_heading,
    chapter_label,
    format_chapter,
    normalize_title,
    number_words,
    parse_chapter,
    parse_title,
)
from longform_writer.domain import PlannedStep, StepKind, StepSettings


def test_parse_chapter_splits_a_leading_title_only_with_prose() -> None:
    assert parse_chapter("Title: The Rain\n\nThe street was empty.\n\nShe waited.") == (
        "The Rain",
        "The street was empty.\n\nShe waited.",
    )
    assert parse_chapter("## **Title:** The Rain\n\nProse.") == ("The Rain", "Prose.")
    assert parse_chapter("\n\nTitle: The Rain\n\nProse.") == ("The Rain", "Prose.")


def test_chapter_without_a_title_or_without_prose_stays_untitled() -> None:
    assert parse_chapter("Just prose.") == (None, "Just prose.")
    assert parse_chapter("Title: Only a title") == (None, "Title: Only a title")
    assert parse_chapter("Title:   \n\nProse.") == (None, "Title:   \n\nProse.")
    assert format_chapter(None, "Prose.") == "Prose."
    assert format_chapter("The Rain", "Prose.") == "Title: The Rain\n\nProse."


def test_parse_title_tolerates_prefixes_headings_and_quotes() -> None:
    assert parse_title("The Rain") == "The Rain"
    assert parse_title('Title: "The Rain"') == "The Rain"
    assert parse_title("## Title: The Rain") == "The Rain"
    assert parse_title("\n\n  The   Rain  \n\ncommentary") == "The Rain"
    assert parse_title("Title: ") is None
    assert normalize_title('  "The   Rain"  ') == "The Rain"


def test_chapter_headings_use_words_only_when_titled() -> None:
    assert chapter_heading(3, None) == "Chapter 3"
    assert chapter_heading(3, "The Rain") == "Chapter Three - The Rain"
    assert chapter_heading(21, None) == "Chapter 21"
    assert number_words(23) == "twenty-three"


def _step(
    label: str = "Chapter 3", kind: StepKind = "chapter", number: int | None = 3
) -> PlannedStep:
    return PlannedStep(
        index=1,
        name="chapters",
        kind=kind,
        label=label,
        chapter_number=number,
        prompt_name="chapter",
        prompt="",
        model_id="m",
        settings=StepSettings(None, None, None, 5),
    )


def test_chapter_label_leaves_nonchapters_alone() -> None:
    assert chapter_label(_step(), "The Rain") == "Chapter Three - The Rain"
    assert chapter_label(_step(), None) == "Chapter 3"
    assert chapter_label(_step(label="Plan", kind="prompt", number=None), None) == "Plan"
