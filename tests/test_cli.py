"""Tests for the CLI entry point."""

from typing import TYPE_CHECKING, Any

import gradio as gr
import gradio.themes as gr_themes
import pytest

from longform_writer.cli import main, parse_args

from .conftest import MINIMAL_CONFIG, write_workspace

if TYPE_CHECKING:
    from pathlib import Path


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert (str(args.config), args.host, args.port, args.db) == ("config.yaml", None, None, None)


def test_missing_api_key_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = write_workspace(tmp_path)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY is not set"):
        main(["--config", str(config)])


def test_invalid_config_exits(tmp_path: Path) -> None:
    config = write_workspace(tmp_path, config="models: {}\n")
    with pytest.raises(SystemExit, match="Invalid config"):
        main(["--config", str(config)])


def test_launches_app_with_api_key_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    assert launched["theme"] is None  # no ui.theme in the test config
    assert (tmp_path / "data" / "longform.db").exists()


def test_db_option_overrides_database_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    config = write_workspace(tmp_path)

    def fake_launch(self: gr.Blocks, **kwargs: Any) -> None:
        pass

    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)
    db = tmp_path / "elsewhere" / "other.db"
    main(["--config", str(config), "--db", str(db)])
    assert db.exists()
    assert not (tmp_path / "data" / "longform.db").exists()


def test_launches_with_configured_theme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    config = write_workspace(tmp_path, config=MINIMAL_CONFIG + "ui:\n  theme: ocean\n")
    launched: dict[str, Any] = {}

    def fake_launch(self: gr.Blocks, **kwargs: Any) -> None:
        launched.update(kwargs)

    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)
    main(["--config", str(config)])
    assert isinstance(launched["theme"], gr_themes.Ocean)


def test_unknown_theme_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    config = write_workspace(tmp_path, config=MINIMAL_CONFIG + "ui:\n  theme: sofft\n")
    with pytest.raises(SystemExit, match="Invalid ui.theme"):
        main(["--config", str(config)])


def test_publish_refuses_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.delenv("LIBRARY_CREDENTIALS", raising=False)
    config = write_workspace(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "longform.db").touch()
    with pytest.raises(SystemExit, match="refusing to publish the Library unprotected"):
        main(["--config", str(config), "--publish"])
