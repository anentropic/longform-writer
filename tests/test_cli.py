"""Basic tests for the CLI."""

from typing import TYPE_CHECKING

from longform_writer.cli import main

if TYPE_CHECKING:
    import pytest


def test_main_runs(capsys: pytest.CaptureFixture[str]):
    main()
    assert "longform-writer" in capsys.readouterr().out
