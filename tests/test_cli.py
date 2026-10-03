"""Tests for the CLI entry point."""

from typing import TYPE_CHECKING, Any

import gradio as gr
import pytest

from longform_writer.cli import main, parse_args

from .conftest import write_workspace

if TYPE_CHECKING:
    from pathlib import Path


def test_parse_args_defaults():
    args = parse_args([])
    assert (str(args.config), args.host, args.port) == ("config.yaml", None, None)


def test_missing_api_key_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = write_workspace(tmp_path)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY is not set"):
        main(["--config", str(config)])


def test_invalid_config_exits(tmp_path: Path):
    config = write_workspace(tmp_path, config="models: {}\n")
    with pytest.raises(SystemExit, match="Invalid config"):
        main(["--config", str(config)])


def test_launches_app_with_api_key_from_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = write_workspace(tmp_path)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-test\n")
    launched: dict[str, Any] = {}

    def fake_launch(self: gr.Blocks, **kwargs: Any) -> None:
        launched.update(kwargs)

    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)
    main(["--config", str(config), "--port", "9999"])

    assert launched["server_name"] == "127.0.0.1"
    assert launched["server_port"] == 9999
    assert launched["allowed_paths"] == [str(tmp_path / "data" / "exports")]
    assert "#story-view" in launched["css"]
    assert (tmp_path / "data" / "longform.db").exists()
