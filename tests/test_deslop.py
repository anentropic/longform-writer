"""Tests for deslop's scanner as the deslop editor uses it (`longform_writer.deslop`)."""

import pytest

from longform_writer.deslop import model_family, regressions, report, scan

# deslop's own fiction example (examples/fiction_before.md), as a model writes it
SLOP = (
    "The tavern was a cacophony of laughter and clinking mugs, the air thick with the scent of "
    "ale and woodsmoke. Elara pushed through the crowd, her heart pounding, a mix of fear and "
    "determination coursing through her veins. The camaraderie among the patrons was "
    "palpable, a fleeting tapestry of stories and songs woven amidst the flickering "
    "candlelight.\n\n"
    'She found Kael in the corner, leaning against the wall, his eyes sparkling with mischief. "'
    'You came," he said, his voice barely above a whisper, a testament to the unspoken bond '
    "between them.\n\n"
    "Elara felt a pang of unease. This wasn't just a meeting—it was a reckoning. She "
    "steeled herself, taking a deep breath, knowing that the choices she made tonight would "
    "ripple through the intricate web of her destiny."
)
# and as a person might (examples/fiction_after.md)
PLAIN = (
    "The tavern was loud. Someone near the fire was losing at dice and taking it badly, and the "
    "floor stuck to her boots. Mira kept her elbows in and her hood up until she reached the "
    "back.\n\n"
    "Tomas had the corner table, the one with the short leg. He'd wedged a folded playing card "
    "under it. He didn't stand.\n\n"
    '"You came," he said.\n\n'
    '"You said it was about my brother."'
)


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("anthropic/claude-sonnet-5.5", "claude"),
        ("openai/gpt-6", "gpt"),
        ("google/gemini-4-pro", "gemini"),
        ("some-host/claude-distill", "claude"),
        ("moonshotai/kimi-k3", None),
        ("google/gemma-4-27b-it", None),  # by name: Google's, but not Gemini
    ],
)
def test_model_family(model_id: str, family: str | None) -> None:
    assert model_family(model_id) == family


def test_the_report_quotes_the_sentences_behind_each_flag() -> None:
    scan = report(SLOP, "gpt")
    assert scan.startswith("128 words, 8 sentences. Sentences are numbered s0..s7.")
    assert "FLAG participial_clauses [durable] per_100_sentences=37.5 > 20.0" in scan
    assert "s3: She found Kael in the corner, leaning against the wall" in scan
    assert "patterns.md" not in scan  # deslop's catalog, which the editor doesn't have
    assert "TELLS of gpt models (which wrote this chapter)" in scan
    assert "'a testament to'" in scan


def test_the_report_without_a_family_lists_no_tells() -> None:
    assert "TELLS" not in report(SLOP, None)


def test_plain_prose_flags_little() -> None:
    assert "FLAG participial_clauses" not in report(PLAIN, "claude")


def test_edits_that_add_slop_are_regressions() -> None:
    problems = regressions(scan(PLAIN), SLOP, ["gpt"])
    assert any(p.startswith("newly flagged participial_clauses") for p in problems)
    assert any(p.startswith("gpt tells added: ") and "'a testament to'" in p for p in problems)
    # the sentence behind a flag is quoted
    assert any('"She found Kael in the corner' in p for p in problems)


def test_edits_that_take_slop_out_arent() -> None:
    assert regressions(scan(SLOP), PLAIN, ["claude", None]) == []
