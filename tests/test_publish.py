"""Tests for publishing the Library as a static site."""

import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from longform_writer import publish
from longform_writer.config import PublishSettings
from longform_writer.domain import Genre
from longform_writer.publish import (
    CREDENTIALS_ENV,
    Published,
    PublishError,
    build_site,
    check_env,
    deploy,
    publish_library,
    site_css,
    verify_protected,
    write_markdown,
)

from .conftest import NOIR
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
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", teaser="She *solved* it.")
        write_story(repo, workspace, "draft", "Not Yet", publish=False)
        write_story(repo, workspace, "second", "Salt & Iron", previous=sequel_of("first", "x"))
        write_story(repo, workspace, "other", "Dragons", genre="Fantasy")

        docs = tmp_path / "docs"
        nav = write_markdown(repo, docs)

        # the index lists the genres, by name; each genre's page its stories
        index = (docs / "index.md").read_text()
        assert "3 stories in 2 genres" in index
        assert "Not Yet" not in index
        assert index.index("[Fantasy](genres/fantasy/index.md)") < index.index(
            "[Noir](genres/noir/index.md)"
        )
        assert r"Salt & Iron · The Last Witness" in index
        genre = (docs / "genres" / "noir" / "index.md").read_text()
        assert "# Noir" in genre and "Dragons" not in genre
        assert r"She \*solved\* it." in genre
        assert genre.index("[Salt & Iron](../../salt-iron-second/index.md)") < genre.index(
            "[The Last Witness](../../the-last-witness-first/index.md)"
        )
        assert [next(iter(entry)) for entry in nav] == ["Library", "Fantasy", "Noir"]
        noir = nav[2]["Noir"]
        assert noir[0] == "genres/noir/index.md"
        assert [next(iter(e)) for e in noir[1:]] == ["Salt & Iron", "The Last Witness"]
        sequel_entry = noir[1]["Salt & Iron"]
        folder = sequel_entry[0].removesuffix("/index.md")
        cover = (docs / folder / "index.md").read_text()
        assert cover.count("[Noir](../genres/noir/index.md)") == 1
        assert "A sequel to [The Last Witness](../the-last-witness-first/index.md)" in cover
        assert "[Chapter 1](1.md)" in cover
        chapter = (docs / folder / "1.md").read_text()
        assert "[Noir](../genres/noir/index.md) · [Salt & Iron](index.md)" in chapter
        assert "Chapter 2 of Salt & Iron." in (docs / folder / "2.md").read_text()

    def test_a_teaser_like_a_list_item_stays_text(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "Year Zero", teaser="2049. The last city falls.")
        write_story(repo, workspace, "second", "Dash", teaser="- and then nothing.")

        write_story(repo, workspace, "third", "1984. Again", genre="- Dystopia")

        site = build_site(repo, tmp_path, "Library")

        genre = (site / "genres" / "noir" / "index.html").read_text()
        assert '<p class="library-blurb">2049. The last city falls.' in genre
        assert '<p class="library-blurb">- and then nothing.' in genre
        index = (site / "index.html").read_text()
        assert '<p class="library-blurb">1984. Again' in index
        assert "- Dystopia</a>" in index

    def test_a_renamed_genre_goes_by_its_new_name(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", genre=NOIR)
        repo.save_genre(Genre("Hardboiled", context_name="Noir", id=NOIR.id))

        write_markdown(repo, tmp_path)

        cover = (tmp_path / "the-last-witness-first" / "index.md").read_text()
        assert "[Hardboiled](../genres/hardboiled/index.md)" in cover
        assert "Noir](" not in cover

    def test_genres_named_alike_get_folders_of_their_own(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", genre=NOIR)
        write_story(repo, workspace, "second", "Salt & Iron", genre="NOIR!")  # not the same

        write_markdown(repo, tmp_path)

        assert {p.name for p in (tmp_path / "genres").iterdir()} == {"noir", "noir-2"}

    @pytest.mark.parametrize(
        ("text", "shown"),
        [
            (
                "She wrote <script>alert(1)</script>.",
                "She wrote &lt;script&gt;alert(1)&lt;/script&gt;.",
            ),
            ("<https:x onmouseover=alert(1)>", "&lt;https:x onmouseover=alert(1)&gt;"),
            ("\\`<img src=x onerror=alert(1)>\\`", "`&lt;img src=x onerror=alert(1)&gt;`"),
            ("```two words\n\n<img src=x>\n\n```", "&lt;img src=x&gt;"),
            ("Type `a<b` here.", "<code>a&lt;b</code>"),
            ("At <https://example.com>.", '<a href="https://example.com">https://example.com</a>'),
            ("```\nx <y\n```", "x &lt;y"),
            ("Night falls.\n{: onmouseover=alert(1) .lead }", '<p class="lead">Night falls.'),
            ("## Night {onclick=alert(1)}", ">Night</h2>"),
            ("[read on](javascript:alert(1))", "<span>read on</span>"),
            ("[read on](java\tscript:alert(1))", "<span>read on</span>"),
            ("![x](JavaScript:alert(1))", "<span>x</span>"),
            ("[read on](&#106;avascript:alert(1))", "<span>read on</span>"),
            ("[read on](java&#x3a;script:alert(1))", "<span>read on</span>"),
            ("![x](&#x6A;avascript:alert(1))", "<span>x</span>"),
            ("Mail <anna@example.com>.", '<a href="&#109;'),
            ("[next](2.md) and [web](https://example.com)", '<a href="https://example.com">'),
        ],
    )
    def test_raw_html_in_a_chapter_is_shown_as_text(
        self, repo: Repository, workspace: Workspace, tmp_path: Path, text: str, shown: str
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness")
        index = next(r.step.index for r in repo.get_steps("first") if r.step.chapter_number == 1)
        repo.promote_step("first", index, output=text)

        site = build_site(repo, tmp_path, "Library")

        chapter = (site / "the-last-witness-first" / "1" / "index.html").read_text()
        article = chapter[chapter.index("<article") : chapter.index("</article>")]
        assert shown in article
        assert "<img src" not in article and "<script" not in article and "<https:x" not in article
        assert not re.search(r"<[^>]*\son\w+=", article)  # an event handler on a tag
        # a script URL, plain or entity encoded (but an automail's mailto:)
        assert not re.search(r"(?i)(href|src)=\"(java|&#(?!109;))", article)


class TestBuild:
    def test_builds_a_site_with_its_middleware(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness")

        site = build_site(repo, tmp_path, "My Library")

        assert "My Library" in (site / "index.html").read_text()
        chapter = next(site.glob("the-last-witness-first/1/index.html")).read_text()
        assert "Chapter 1 of The Last Witness." in chapter
        middleware = (tmp_path / "functions" / "_middleware.js").read_text()
        assert CREDENTIALS_ENV in middleware

    def test_builds_an_empty_library(self, repo: Repository, tmp_path: Path) -> None:
        site = build_site(repo, tmp_path, "Library")

        assert "No stories are published yet." in (site / "index.html").read_text()


class TestStyle:
    def test_styles_the_site_as_the_app_in_its_theme(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness")

        site = build_site(repo, tmp_path, "Library", theme="glass")

        css = (site / "library.css").read_text()
        assert "--name: glass" in css
        # the theme's dark mode, and the app's sizes for it, on Material's dark scheme
        assert ":root.dark, :root .dark {" not in css
        assert (
            '[data-md-color-scheme="slate"] {\n  --body-background-fill: var(--secondary-800);'
            in css
        )
        assert ':root, [data-md-color-scheme="slate"] {\n  --text-xxs: 11px;' in css
        # the app's type scale (shared.css) after the theme's, then the site's own rules
        assert css.index("--text-md: 13px") < css.index("--text-md: 18px")
        assert css.index("--text-md: 18px") < css.index("--md-text-font-family: var(--font)")
        # the fonts the theme serves itself, beside the css
        assert (site / "static" / "fonts" / "IBMPlexMono" / "IBMPlexMono-Regular.woff2").is_file()
        assert "fonts.googleapis.com" not in (site / "index.html").read_text()

    def test_a_chapters_words_are_marked_for_the_reading_style(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", teaser="A city of rain.")

        site = build_site(repo, tmp_path, "Library")

        chapter = (site / "the-last-witness-first" / "1" / "index.html").read_text()
        assert 'class="library-meta library-chapter"' in chapter
        cover = (site / "the-last-witness-first" / "index.html").read_text()
        assert '<p class="library-teaser"><em>A city of rain.</em>' in cover

    def test_no_theme_is_gradios_default(self) -> None:
        style = site_css(None)

        assert "--name: default" in style.css
        assert "static/fonts/SourceSansPro/SourceSansPro-Regular.woff2" in style.fonts

    def test_a_font_outside_gradios_files_is_left_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import gradio.themes as gr_themes

        css = "@font-face { src: url('static/fonts/../../../../../../etc/hostname'); }"

        def theme_css(_self: object) -> str:
            return css

        monkeypatch.setattr(gr_themes.Glass, "_get_theme_css", theme_css)

        assert site_css("glass").fonts == {}

    def test_an_unknown_theme_is_refused(self) -> None:
        with pytest.raises(PublishError, match="Couldn't load the theme 'nope'"):
            site_css("nope")

    def test_the_app_shares_the_sites_type_scale(self) -> None:
        from longform_writer.ui import CSS

        shared = (Path(publish.__file__).parent / "shared.css").read_text()
        assert CSS.startswith(shared)
        dark = shared.replace(":root.dark, :root .dark {", '[data-md-color-scheme="slate"] {')
        assert dark != shared and dark in site_css("glass").css


class TestCheckEnv:
    def test_accepts_credentials(self) -> None:
        check_env({**ENV, CREDENTIALS_ENV: "a:b, c:d:e"})

    @pytest.mark.parametrize("name", ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"])
    def test_refuses_without_cloudflare_settings(self, name: str) -> None:
        with pytest.raises(PublishError, match=name):
            check_env({**ENV, name: " "})

    @pytest.mark.parametrize("credentials", ["", "  ", "reader", "reader:", ":pass", "a:b,"])
    def test_refuses_an_unprotected_site(self, credentials: str) -> None:
        with pytest.raises(PublishError, match=CREDENTIALS_ENV):
            check_env({**ENV, CREDENTIALS_ENV: credentials})


class TestDeploy:
    def test_sets_the_secret_before_deploying_then_checks_the_site(
        self, tmp_path: Path, npx: dict[str, str]
    ) -> None:
        runner = FakeRunner()
        lines: list[str] = []

        published = deploy(
            tmp_path, "my-library", npx, log=lines.append, run=runner, status_of=lambda _: 401
        )

        assert published == Published("https://my-library.pages.dev/", confirmed=True)
        assert [c[:3] for c in runner.commands()] == [
            ["pages", "project", "create"],
            ["pages", "secret", "put"],
            ["pages", "deploy", "site"],
        ]
        assert runner.calls[1][1]["input"] == "reader:open sesame"
        assert all(kwargs["cwd"] == tmp_path for _, kwargs in runner.calls)
        assert lines[-1] == "Checking that https://my-library.pages.dev/ asks for a password"

    def test_a_failed_step_says_why(self, tmp_path: Path, npx: dict[str, str]) -> None:
        with pytest.raises(PublishError, match=r"(?s)Deploying failed \(exit 1\).*boom"):
            deploy(tmp_path, "lib", npx, log=print, run=FakeRunner(fail="deploy"))

    def test_needs_npx(self, tmp_path: Path) -> None:
        with pytest.raises(PublishError, match="npx"):
            deploy(tmp_path, "lib", {**ENV, "PATH": str(tmp_path)}, run=FakeRunner())

    def test_an_open_site_fails(self) -> None:
        with pytest.raises(PublishError, match="HTTP 200 without a password"):
            verify_protected("https://x.pages.dev/", status_of=lambda _: 200, wait=0)

    def test_an_open_answer_fails_whatever_came_before(self) -> None:
        statuses = iter([0, 403, 200, 401])
        with pytest.raises(PublishError, match="HTTP 200"):
            verify_protected("https://x.pages.dev/", status_of=lambda _: next(statuses), wait=0)

    @pytest.mark.parametrize(
        ("status", "answer"), [(0, "couldn't be reached"), (403, "answered HTTP 403")]
    )
    def test_an_unsettled_check_warns(self, status: int, answer: str) -> None:
        warning = verify_protected(
            "https://x.pages.dev/", status_of=lambda _: status, attempts=2, wait=0
        )

        assert warning is not None
        assert f"Couldn't confirm https://x.pages.dev/ asks for a password: it {answer}." in warning

    def test_waits_for_the_site_to_go_live(self) -> None:
        statuses = iter([0, 403, 404, 401])
        assert (
            verify_protected("https://x.pages.dev/", status_of=lambda _: next(statuses), wait=0)
            is None
        )

    def test_a_deploy_it_cant_confirm_still_publishes_with_the_warning(
        self, tmp_path: Path, npx: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_wait(_: float) -> None:
            pass

        monkeypatch.setattr("longform_writer.publish.time.sleep", no_wait)
        lines: list[str] = []

        published = deploy(
            tmp_path, "lib", npx, log=lines.append, run=FakeRunner(), status_of=lambda _: 403
        )

        assert published == Published("https://lib.pages.dev/", confirmed=False)
        assert lines[-1].startswith("Couldn't confirm https://lib.pages.dev/")


class TestPublishLibrary:
    def test_builds_and_deploys(
        self, repo: Repository, workspace: Workspace, npx: dict[str, str]
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness")
        runner = FakeRunner()
        lines: list[str] = []

        published = publish_library(
            repo,
            PublishSettings(project="lib"),
            npx,
            log=lines.append,
            run=runner,
            status_of=lambda _: 401,
        )

        assert published.url == "https://lib.pages.dev/"
        assert lines[0] == "Building the site from 1 published story"
        deployed = Path(runner.calls[-1][1]["cwd"])
        assert not deployed.exists()  # a temporary folder

    def test_refuses_before_building_without_credentials(self, repo: Repository) -> None:
        runner = FakeRunner()
        with pytest.raises(PublishError):
            publish_library(repo, PublishSettings(), {}, run=runner)
        assert runner.calls == []


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize(
    ("login", "status"),
    [("anna:pässwort", 200), ("anna:passwort", 401), ("bob:x:y", 200), ("", 401)],
)
def test_middleware_takes_utf8_logins(tmp_path: Path, login: str, status: int) -> None:
    # the middleware is an ES module in a .js file: copy it beside the script as .mjs
    middleware = Path(publish.__file__).parent / "pages_middleware.js"
    (tmp_path / "middleware.mjs").write_text(middleware.read_text())
    script = tmp_path / "check.mjs"
    script.write_text(
        "import { onRequest } from './middleware.mjs';\n"
        "const login = process.argv[2];\n"
        "const encoded = btoa(String.fromCharCode(...new TextEncoder().encode(login)));\n"
        "const headers = new Headers(login ? { Authorization: `Basic ${encoded}` } : {});\n"
        "const response = await onRequest({\n"
        "  request: new Request('https://x.pages.dev/', { headers }),\n"
        "  env: { LIBRARY_CREDENTIALS: 'anna:pässwort, bob:x:y' },\n"
        "  next: () => new Response('ok'),\n"
        "});\n"
        "console.log(response.status);\n"
    )

    result = subprocess.run(
        ["node", str(script), login], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == str(status)


class TestChapterTitles:
    def test_titled_chapters_are_named_in_the_nav_toc_and_pages(
        self, repo: Repository, workspace: Workspace, tmp_path: Path
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness")
        index = next(r.step.index for r in repo.get_steps("first") if r.step.chapter_number == 1)
        repo.set_chapter_title("first", index, "The Rain")

        docs = tmp_path / "docs"
        nav = write_markdown(repo, docs)

        noir = nav[-1]["Noir"]
        assert [next(iter(item)) for item in noir[1]["The Last Witness"][1:]] == [
            "Chapter One - The Rain",
            "Chapter 2",
            "Chapter 3",
        ]
        cover = (docs / "the-last-witness-first" / "index.md").read_text()
        assert "[Chapter One - The Rain](1.md)" in cover
        chapter = (docs / "the-last-witness-first" / "1.md").read_text()
        assert "title: Chapter One - The Rain" in chapter
        assert "# Chapter One - The Rain" in chapter
        assert "Chapter 1 of The Last Witness." in chapter  # the prose itself stays clean
