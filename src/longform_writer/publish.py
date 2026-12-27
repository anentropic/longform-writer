"""
Publishing the Library: the published stories as a password protected Cloudflare Pages site.

Each story is written out as markdown (`write_markdown`) in a temporary folder, MkDocs builds a
site from it (`build_site`), and wrangler deploys that with `pages_middleware.js`, which asks
for one of the `LIBRARY_CREDENTIALS` (`deploy`). The deploy then checks that the live site
refuses a reader without them. `--publish` and the Library's Publish button both run
`publish_library`.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml

from longform_writer.chapters import record_label
from longform_writer.export import file_stem, slug, story_title
from longform_writer.reader import (
    chapter_params,
    date_label,
    latest_titles,
    library_count,
    prequel,
    published,
    sequels,
    shelves,
    story_count,
    story_params,
    updated,
    word_count,
    written,
    written_chapters,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from longform_writer.config import PublishSettings
    from longform_writer.db import Repository
    from longform_writer.domain import RunRecord, StepRecord
    from longform_writer.reader import Shelf

    type Log = Callable[[str], None]
    type Runner = Callable[..., subprocess.CompletedProcess[str]]
    type StatusOf = Callable[[str], int]

TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
# the Pages secret pages_middleware.js reads, set from the environment variable of that name
CREDENTIALS_ENV = "LIBRARY_CREDENTIALS"
WRANGLER = "wrangler@4"
_USER_AGENT = "Mozilla/5.0 (compatible; longform-writer publish check)"
_MIDDLEWARE = Path(__file__).parent / "pages_middleware.js"
# the site's look: the app's theme (`site_css`), then what it shares with the app, then the site's
_SHARED_CSS = Path(__file__).parent / "shared.css"
_SITE_CSS = Path(__file__).parent / "site.css"
# Gradio themes' dark mode selector, and Material's for its dark (slate) scheme
_GRADIO_DARK = ":root.dark, :root .dark {"
_MATERIAL_DARK = '[data-md-color-scheme="slate"] {'
# a font file a Gradio theme's @font-face serves itself, relative to Gradio's frontend
_LOCAL_URL = re.compile(r"""url\((['"]?)(?![a-z]+:|/)([^'")]+)\1\)""")
# markdown's own characters, escaped in plain text so it reads as written
_MARKDOWN_CHARS = re.compile(r"([\\`*_\[\]#|])")
# what would start a list or quote at the start of a paragraph, e.g. a teaser "2049. The city…"
_BLOCK_START = re.compile(r"^(\d+)([.)])|^([-+>])")
_publishing = threading.Lock()


@dataclass(frozen=True)
class Published:
    url: str
    confirmed: bool
    """Whether the live site was seen to ask for a password (else a warning was logged)."""


class PublishError(RuntimeError):
    """Publishing failed, or can't start: the message says why."""


@dataclass(frozen=True)
class SiteStyle:
    """The published site's stylesheet, and what it needs beside it."""

    css: str
    fonts: Mapping[str, Path]
    """Font files the css loads, by their path relative to it."""
    stylesheets: Sequence[str]
    """Other stylesheets to load first (e.g. a theme's Google Fonts), as URLs."""


def publish_library(
    repo: Repository,
    settings: PublishSettings,
    env: Mapping[str, str] | None = None,
    *,
    theme: str | None = None,
    log: Log = print,
    run: Runner = subprocess.run,
    status_of: StatusOf | None = None,
) -> Published:
    """
    Build the Library's published stories into a site and deploy it.

    `theme` is the app's (`config.ui.theme`), which the site is styled after (`site_css`).
    """
    env = dict(os.environ if env is None else env)
    check_env(env)
    if not _publishing.acquire(blocking=False):
        raise PublishError("The Library is already being published.")
    try:
        with tempfile.TemporaryDirectory(prefix="longform-library-") as tmp:
            root = Path(tmp)
            count = len(published(repo.list_runs()))
            log(f"Building the site from {count} published {'story' if count == 1 else 'stories'}")
            build_site(repo, root, settings.site_name, theme=theme, run=run)
            return deploy(root, settings.project, env, log=log, run=run, status_of=status_of)
    finally:
        _publishing.release()


def check_env(env: Mapping[str, str]) -> None:
    """Refuse to publish without Cloudflare's credentials, or the readers' (an open site)."""
    if missing := [name for name in (TOKEN_ENV, ACCOUNT_ENV) if not env.get(name, "").strip()]:
        verb = "is" if len(missing) == 1 else "are"
        raise PublishError(
            f"{' and '.join(missing)} {verb} not set (add to .env or the environment)"
        )
    credentials = env.get(CREDENTIALS_ENV, "").strip()
    if not credentials:
        raise PublishError(
            f"{CREDENTIALS_ENV} is not set: refusing to publish the Library unprotected "
            "(set it to user:password pairs, comma separated)"
        )
    for pair in credentials.split(","):
        user, sep, password = pair.strip().partition(":")
        if not (user and sep and password):
            raise PublishError(f"{CREDENTIALS_ENV} must be user:password pairs, comma separated")


def write_markdown(repo: Repository, docs: Path) -> list[dict[str, Any]]:
    """
    Write the published stories to `docs` as markdown; returns the site's nav for MkDocs.

    As the Library does, `index.md` lists the genres with published stories, and each genre's
    page (`genres/<slug>/index.md`) its stories, the latest written first. Each story has a
    folder (`file_stem`) with its cover (`index.md`) and a page per chapter; the nav puts the
    stories in their genre's section.
    """
    runs = repo.list_runs()
    found = shelves(runs, repo.list_genres())
    folders = {r.id: file_stem(r) for genre in found for r in genre.stories}
    genre_folders = _genre_folders(found)
    docs.mkdir(parents=True, exist_ok=True)
    nav: list[dict[str, Any]] = [{"Library": "index.md"}]
    for genre in found:
        genre_folder = docs / "genres" / genre_folders[genre.key]
        genre_folder.mkdir(parents=True)
        (genre_folder / "index.md").write_text(_genre(genre, folders), encoding="utf-8")
        section: list[Any] = [f"genres/{genre_folders[genre.key]}/index.md"]
        for run in genre.stories:
            folder = docs / folders[run.id]
            folder.mkdir()
            steps = repo.get_steps(run.id)
            chapters = written_chapters(steps)
            home = f"[{_text(genre.name)}](../genres/{genre_folders[genre.key]}/index.md)"
            cover = _cover(run, steps, runs, folders, genre_link=home)
            (folder / "index.md").write_text(cover, encoding="utf-8")
            for record in chapters:
                page = _chapter(run, record, genre_link=home)
                (folder / f"{record.step.chapter_number}.md").write_text(page, encoding="utf-8")
            section.append(
                {
                    story_title(run): [
                        f"{folders[run.id]}/index.md",
                        *(
                            {record_label(r): f"{folders[run.id]}/{r.step.chapter_number}.md"}
                            for r in chapters
                        ),
                    ]
                }
            )
        nav.append({genre.name: section})
    (docs / "index.md").write_text(_index(found, genre_folders), encoding="utf-8")
    return nav


def _genre_folders(found: Sequence[Shelf]) -> dict[str, str]:
    """Each genre's folder name under `genres/`: its name as a slug, made unique."""
    folders: dict[str, str] = {}
    for genre in found:
        name = slug(genre.name) or "genre"
        unique, n = name, 2
        while unique in folders.values():
            unique, n = f"{name}-{n}", n + 1
        folders[genre.key] = unique
    return folders


def site_css(theme: str | None) -> SiteStyle:
    """
    The published site's stylesheet: MkDocs Material styled as the app is, in `theme`.

    `theme` is `config.ui.theme`, as the app takes it (`ui.resolve_theme`; None is Gradio's
    default). The theme's own variables come first, with its dark mode's on Material's dark
    scheme, then `shared.css` (as the app has it, after the theme, its dark mode's the same
    way), then `site.css`, which
    sets Material's colours, fonts and sizes from them.
    """
    import gradio
    import gradio.themes as gr_themes

    from longform_writer.ui import resolve_theme

    try:
        resolved = resolve_theme(theme)
        found = (
            gr_themes.Default()
            if resolved is None
            else gr_themes.Base.from_hub(resolved)
            if isinstance(resolved, str)
            else resolved
        )
    except Exception as e:  # an unknown name, or a Hub theme that couldn't be fetched
        raise PublishError(f"Couldn't load the theme {theme!r} to style the site: {e}") from e
    # Gradio has no public way to get a theme's css, as it puts it in its own pages
    css = str(found._get_theme_css())
    frontend = Path(gradio.__file__).parent / "templates" / "frontend"
    # only Gradio's own files: a Hub theme's font name could climb out with `..`
    fonts = {
        m[2]: source
        for m in _LOCAL_URL.finditer(css)
        if (source := (frontend / m[2]).resolve()).is_file()
        and source.is_relative_to(frontend.resolve())
    }
    sheets = cast("list[object]", found._stylesheets)
    stylesheets = [sheet for sheet in sheets if isinstance(sheet, str)]
    # dark mode on Material's scheme, in shared.css too: the theme sets its sizes again there
    app = f"{css}\n{_SHARED_CSS.read_text(encoding='utf-8')}".replace(_GRADIO_DARK, _MATERIAL_DARK)
    return SiteStyle(
        css=f"{app}\n{_SITE_CSS.read_text(encoding='utf-8')}",
        fonts=fonts,
        stylesheets=stylesheets,
    )


def build_site(
    repo: Repository,
    root: Path,
    site_name: str,
    *,
    theme: str | None = None,
    run: Runner = subprocess.run,
) -> Path:
    """
    Write the markdown, build it with MkDocs and add the middleware; returns the site folder.

    `root` is what wrangler deploys from: the site in `site/`, its middleware in `functions/`.
    The site is styled as the app is in `theme` (`site_css`).
    """
    docs, site = root / "docs", root / "site"
    nav = write_markdown(repo, docs)
    style = site_css(theme)
    (docs / "library.css").write_text(style.css, encoding="utf-8")
    for path, source in style.fonts.items():
        target = (docs / path).resolve()
        if not target.is_relative_to(docs.resolve()):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    config = {
        "site_name": site_name,
        "docs_dir": str(docs),
        "site_dir": str(site),
        "theme": {
            "name": "material",
            # the theme's fonts, from library.css, not Material's Roboto from Google
            "font": False,
            "features": [
                "navigation.indexes",
                "navigation.footer",
                "navigation.top",
                "search.suggest",
            ],
            "palette": [
                {
                    "media": "(prefers-color-scheme: light)",
                    "scheme": "default",
                    "primary": "custom",
                    "accent": "custom",
                    "toggle": {"icon": "material/weather-night", "name": "Switch to dark mode"},
                },
                {
                    "media": "(prefers-color-scheme: dark)",
                    "scheme": "slate",
                    "primary": "custom",
                    "accent": "custom",
                    "toggle": {"icon": "material/weather-sunny", "name": "Switch to light mode"},
                },
            ],
        },
        # models often separate paragraphs with single newlines, as the Library allows
        "markdown_extensions": [
            "admonition",
            "attr_list",
            "def_list",
            "nl2br",
            "longform_writer.no_raw_html",
            "pymdownx.details",
        ],
        "extra_css": [*style.stylesheets, "library.css"],
        "nav": nav,
    }
    config_path = root / "mkdocs.yml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    _run(
        run,
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--quiet", "-f", str(config_path)],
        "Building the site",
        cwd=root,
    )
    functions = root / "functions"
    functions.mkdir()
    shutil.copyfile(_MIDDLEWARE, functions / "_middleware.js")
    return site


def deploy(
    root: Path,
    project: str,
    env: Mapping[str, str],
    *,
    log: Log = print,
    run: Runner = subprocess.run,
    status_of: StatusOf | None = None,
) -> Published:
    """
    Deploy `root`'s site and middleware to the Pages project.

    As aporopia's docs deploy does: create the project if it's new, set the readers'
    credentials as its secret before deploying (a deploy binds the secrets it finds), deploy,
    then make sure the live site asks for them.
    """
    npx = shutil.which("npx", path=env.get("PATH"))
    if npx is None:
        raise PublishError("npx not found: install Node.js to publish (it runs wrangler)")
    wrangler = [npx, "--yes", WRANGLER, "pages"]
    env = dict(env)
    log(f"Making sure the Cloudflare Pages project {project} exists")
    # fails once the project exists, which is fine: the next steps fail if it doesn't
    run(
        [*wrangler, "project", "create", project, "--production-branch", "main"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    log("Setting the readers' credentials")
    _run(
        run,
        [*wrangler, "secret", "put", CREDENTIALS_ENV, "--project-name", project],
        "Setting the readers' credentials",
        cwd=root,
        env=env,
        input=env[CREDENTIALS_ENV].strip(),
    )
    log("Deploying")
    _run(
        run,
        [
            *wrangler,
            "deploy",
            "site",
            "--project-name",
            project,
            "--branch",
            "main",
            "--commit-dirty=true",
        ],
        "Deploying",
        cwd=root,
        env=env,
    )
    url = f"https://{project}.pages.dev/"
    log(f"Checking that {url} asks for a password")
    if warning := verify_protected(url, status_of=status_of):
        log(warning)
    return Published(url, confirmed=warning is None)


def verify_protected(
    url: str,
    *,
    status_of: StatusOf | None = None,
    attempts: int = 12,
    wait: float = 10,
) -> str | None:
    """
    Make sure `url` refuses a reader without credentials (401), allowing time to go live.

    A page served without them (2xx) fails the publish: the site may be open. Any other
    answer serves nothing either (a new project's address can take a few minutes to resolve,
    and Cloudflare may turn away the check itself), so it gives a warning to check by hand.
    """
    status_of = status_of or _status
    status = 0
    for attempt in range(attempts):
        status = status_of(url)
        if status == 401:
            return None
        if 200 <= status < 300:
            raise PublishError(
                f"{url} answered HTTP {status} without a password: the site may be open. "
                "Check it before sharing the URL."
            )
        if attempt < attempts - 1:
            time.sleep(wait)
    answer = f"answered HTTP {status}" if status else "couldn't be reached"
    return (
        f"Couldn't confirm {url} asks for a password: it {answer}. Open it in a browser to "
        "make sure before sharing the URL."
    )


def _status(url: str) -> int:
    # Cloudflare refuses Python's own user agent (error 1010, a 403) before the site answers
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return 0


def _run(run: Runner, args: Sequence[str], step: str, **kwargs: Any) -> None:
    result = run(list(args), capture_output=True, text=True, check=False, **kwargs)
    if result.returncode != 0:
        output = "\n".join(
            part.strip() for part in (result.stdout, result.stderr) if part and part.strip()
        )
        tail = "\n".join(output.splitlines()[-20:])
        raise PublishError(
            f"{step} failed (exit {result.returncode})" + (f":\n{tail}" if tail else "")
        )


def _index(found: Sequence[Shelf], genre_folders: Mapping[str, str]) -> str:
    parts = ["# Library", _meta(library_count(found))]
    if not found:
        parts.append("No stories are published yet.")
    for genre in found:
        parts.append(f"## [{_text(genre.name)}](genres/{genre_folders[genre.key]}/index.md)")
        parts.append(_meta(story_count(len(genre.stories))))
        parts.append(f"{_text(latest_titles(genre))}\n{{: .library-blurb }}")
    return "\n\n".join(parts) + "\n"


def _genre(genre: Shelf, folders: Mapping[str, str]) -> str:
    parts = [
        _front_matter(genre.name),
        "[Library](../../index.md)\n{: .library-meta }",
        f"# {_text(genre.name)}",
        _meta(story_count(len(genre.stories))),
    ]
    for run in genre.stories:
        started, changed = written(run), updated(run)
        dates = f"Written {date_label(started)}"
        if date_label(changed) != date_label(started):
            dates += f" · updated {date_label(changed)}"
        parts.append(f"## [{_text(story_title(run))}](../../{folders[run.id]}/index.md)")
        parts.append(_meta(dates))
        if run.teaser:
            parts.append(f"{_text(run.teaser)}\n{{: .library-blurb }}")
    return "\n\n".join(parts) + "\n"


def _cover(
    run: RunRecord,
    steps: Sequence[StepRecord],
    runs: Sequence[RunRecord],
    folders: Mapping[str, str],
    *,
    genre_link: str | None = None,
) -> str:
    """A story's cover; `genre_link` is a markdown link to its genre's page."""
    genre = genre_link or _text(run.genre_name)
    parts = [
        _front_matter(story_title(run)),
        f"{genre}\n{{: .library-meta }}",
        f"# {_text(story_title(run))}",
    ]
    if run.teaser:
        parts.append(f"*{_text(run.teaser)}*\n{{: .library-teaser }}")
    if run.previous_story is not None:
        before = prequel(run, runs)
        title = (
            f"[{_text(story_title(before))}](../{folders[before.id]}/index.md)"
            if before and before.id in folders
            else f"*{_text(run.previous_story.title)}*"
        )
        parts.append(f"A sequel to {title}")
    parts.append(_params(story_params(run, steps)))
    prompt = "\n".join(f"    {line}" for line in run.story_prompt.strip().splitlines())
    parts.append(f'??? note "Story prompt"\n\n{prompt}')
    chapters = written_chapters(steps)
    if chapters:
        toc = "\n".join(
            f"{i}. [{_text(record_label(r))}]({r.step.chapter_number}.md) "
            f"· {word_count(r.output):,} words"
            for i, r in enumerate(chapters, 1)
        )
        parts.append(f"## Chapters\n\n{toc}")
    else:
        parts.append("No chapters written yet.")
    if found := [r for r in sequels(run, runs) if r.id in folders]:
        items = "\n".join(
            f"- [{_text(story_title(r))}](../{folders[r.id]}/index.md)"
            + (f" · {_text(r.teaser)}" if r.teaser else "")
            for r in found
        )
        parts.append(f"## Sequels\n\n{items}")
    return "\n\n".join(parts) + "\n"


def _chapter(run: RunRecord, record: StepRecord, *, genre_link: str | None = None) -> str:
    """A chapter's page; `genre_link` is a markdown link to its story's genre's page."""
    back = f"[{_text(story_title(run))}](index.md)"
    label = record_label(record)
    parts = [
        _front_matter(label),
        # .library-chapter: site.css sets what follows as the chapter's own words
        f"{genre_link + ' · ' if genre_link else ''}{back}\n{{: .library-meta .library-chapter }}",
        f"# {_text(label)}",
        _params(chapter_params(run, record)),
        (record.output or "").strip(),
    ]
    return "\n\n".join(parts) + "\n"


def _front_matter(title: str) -> str:
    """The page's title, for its tab and the previous and next links (its heading isn't first)."""
    return f"---\n{yaml.safe_dump({'title': title}, allow_unicode=True)}---"


def _params(params: Sequence[tuple[str, str]]) -> str:
    return "\n\n".join(f"{_text(name)}\n:   {_text(value)}" for name, value in params)


def _meta(text: str) -> str:
    """A line of details (dates, genre), in small print."""
    return f"{_text(text)}\n{{: .library-meta }}"


def _text(text: str) -> str:
    """Plain text in markdown: shown as written."""
    escaped = _MARKDOWN_CHARS.sub(r"\\\1", " ".join(text.split()))
    return _BLOCK_START.sub(lambda m: f"{m[1]}\\{m[2]}" if m[1] else f"\\{m[3]}", escaped)
