"""Tests for publishing the Library as a static site."""

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from longform_writer.config import PublishSettings
from longform_writer.publish import (
    CREDENTIALS_ENV,
    PublishError,
    build_site,
    check_env,
    deploy,
    publish_library,
    verify_protected,
    write_markdown,
)

from .test_reader import sequel_of, write_story

if TYPE_CHECKING:
    from longform_writer.config import Workspace
    from longform_writer.db import Repository

ENV = {
    "CLOUDFLARE_API_TOKEN": "token",
    "CLOUDFLARE_ACCOUNT_ID": "account",
    CREDENTIALS_ENV: "reader:open sesame",
    "PATH": "/usr/bin",
}


class FakeRunner:
    """Stands in for subprocess.run: records each command, runs MkDocs for real."""

    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.fail = fail

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "mkdocs" in args:
            return subprocess.run(
                args, text=True, capture_output=True, check=False, cwd=kwargs.get("cwd")
            )
        self.calls.append((args, kwargs))
        code = 1 if self.fail and self.fail in args else 0
        return subprocess.CompletedProcess(args, code, "", "boom" if code else "")

    def commands(self) -> list[list[str]]:
        """Each wrangler command, from `pages` on."""
        return [args[args.index("pages") :] for args, _ in self.calls]


@pytest.fixture
def npx(tmp_path: Path) -> dict[str, str]:
    """ENV with a PATH holding an `npx`, so deploy finds one."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "npx").write_text("#!/bin/sh\n")
    (bin_dir / "npx").chmod(0o755)
    return {**ENV, "PATH": str(bin_dir)}


class TestMarkdown:
    def test_writes_published_stories_with_their_chapters(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ):
        write_story(repo, workspace, "first", "The Last Witness", teaser="She *solved* it.")
        write_story(repo, workspace, "draft", "Not Yet", publish=False)
        write_story(repo, workspace, "second", "Salt & Iron", previous=sequel_of("first", "x"))

        docs = tmp_path / "docs"
        nav = write_markdown(repo, docs)

        index = (docs / "index.md").read_text()
        assert "2 stories" in index
        assert "Not Yet" not in index
        assert r"She \*solved\* it." in index
        titles = [next(iter(entry)) for entry in nav]
        assert titles[0] == "Library"
        assert set(titles[1:]) == {"The Last Witness", "Salt & Iron"}
        (sequel_entry,) = [e["Salt & Iron"] for e in nav if "Salt & Iron" in e]
        folder = sequel_entry[0].removesuffix("/index.md")
        cover = (docs / folder / "index.md").read_text()
        assert "A sequel to [The Last Witness](../the-last-witness-first/index.md)" in cover
        assert "[Chapter 1](1.md)" in cover
        assert "Chapter 2 of Salt & Iron." in (docs / folder / "2.md").read_text()

    def test_raw_html_in_a_chapter_is_shown_as_text(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ):
        write_story(repo, workspace, "first", "The Last Witness")
        index = next(r.step.index for r in repo.get_steps("first") if r.step.chapter_number == 1)
        repo.promote_step("first", index, output="She wrote <script>alert(1)</script>.")

        write_markdown(repo, tmp_path / "docs")

        chapter = (tmp_path / "docs" / "the-last-witness-first" / "1.md").read_text()
        assert "She wrote &lt;script>alert(1)&lt;/script>." in chapter


class TestBuild:
    def test_builds_a_site_with_its_middleware(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ):
        write_story(repo, workspace, "first", "The Last Witness")

        site = build_site(repo, tmp_path, "My Library")

        assert "My Library" in (site / "index.html").read_text()
        chapter = next(site.glob("the-last-witness-first/1/index.html")).read_text()
        assert "Chapter 1 of The Last Witness." in chapter
        middleware = (tmp_path / "functions" / "_middleware.js").read_text()
        assert CREDENTIALS_ENV in middleware

    def test_builds_an_empty_library(self, repo: Repository, tmp_path: Path):
        site = build_site(repo, tmp_path, "Library")

        assert "No stories are published yet." in (site / "index.html").read_text()


class TestCheckEnv:
    def test_accepts_credentials(self):
        check_env({**ENV, CREDENTIALS_ENV: "a:b, c:d:e"})

    @pytest.mark.parametrize("name", ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"])
    def test_refuses_without_cloudflare_settings(self, name: str):
        with pytest.raises(PublishError, match=name):
            check_env({**ENV, name: " "})

    @pytest.mark.parametrize("credentials", ["", "  ", "reader", "reader:", ":pass", "a:b,"])
    def test_refuses_an_unprotected_site(self, credentials: str):
        with pytest.raises(PublishError, match=CREDENTIALS_ENV):
            check_env({**ENV, CREDENTIALS_ENV: credentials})


class TestDeploy:
    def test_sets_the_secret_before_deploying_then_checks_the_site(
        self, tmp_path: Path, npx: dict[str, str]
    ):
        runner = FakeRunner()
        lines: list[str] = []

        url = deploy(
            tmp_path, "my-library", npx, log=lines.append, run=runner, status_of=lambda _: 401
        )

        assert url == "https://my-library.pages.dev/"
        assert [c[:3] for c in runner.commands()] == [
            ["pages", "project", "create"],
            ["pages", "secret", "put"],
            ["pages", "deploy", "site"],
        ]
        assert runner.calls[1][1]["input"] == "reader:open sesame"
        assert all(kwargs["cwd"] == tmp_path for _, kwargs in runner.calls)
        assert lines[-1] == "Published to https://my-library.pages.dev/"

    def test_a_failed_step_says_why(self, tmp_path: Path, npx: dict[str, str]):
        with pytest.raises(PublishError, match=r"(?s)Deploying failed \(exit 1\).*boom"):
            deploy(tmp_path, "lib", npx, log=print, run=FakeRunner(fail="deploy"))

    def test_needs_npx(self, tmp_path: Path):
        with pytest.raises(PublishError, match="npx"):
            deploy(tmp_path, "lib", {**ENV, "PATH": str(tmp_path)}, run=FakeRunner())

    def test_an_open_site_fails(self):
        with pytest.raises(PublishError, match="HTTP 200"):
            verify_protected("https://x.pages.dev/", status_of=lambda _: 200, wait=0)

    def test_waits_for_the_site_to_go_live(self):
        statuses = iter([0, 200, 401])
        verify_protected("https://x.pages.dev/", status_of=lambda _: next(statuses), wait=0)


class TestPublishLibrary:
    def test_builds_and_deploys(self, repo: Repository, workspace: Workspace, npx: dict[str, str]):
        write_story(repo, workspace, "first", "The Last Witness")
        runner = FakeRunner()
        lines: list[str] = []

        url = publish_library(
            repo,
            PublishSettings(project="lib"),
            npx,
            log=lines.append,
            run=runner,
            status_of=lambda _: 401,
        )

        assert url == "https://lib.pages.dev/"
        assert lines[0] == "Building the site from 1 published story"
        deployed = Path(runner.calls[-1][1]["cwd"])
        assert not deployed.exists()  # a temporary folder

    def test_refuses_before_building_without_credentials(self, repo: Repository):
        runner = FakeRunner()
        with pytest.raises(PublishError):
            publish_library(repo, PublishSettings(), {}, run=runner)
        assert runner.calls == []
