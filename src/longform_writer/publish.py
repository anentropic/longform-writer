"""
Publishing the Library: the published stories as a password protected Cloudflare Pages site.

Each story is written out as markdown (`write_markdown`) in a temporary folder, MkDocs builds a
site from it (`build_site`), and wrangler deploys that with `pages_middleware.js`, which asks
for one of the `LIBRARY_CREDENTIALS` (`deploy`). The deploy then checks that the live site
refuses a reader without them. `--publish` and the Library's Publish button both run
`publish_library`.
"""

import html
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
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from longform_writer.export import file_stem, story_title
from longform_writer.reader import (
    chapter_params,
    date_label,
    prequel,
    published,
    sequels,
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

    type Log = Callable[[str], None]
    type Runner = Callable[..., subprocess.CompletedProcess[str]]
    type StatusOf = Callable[[str], int]

TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
# the Pages secret pages_middleware.js reads, set from the environment variable of that name
CREDENTIALS_ENV = "LIBRARY_CREDENTIALS"
WRANGLER = "wrangler@4"
_MIDDLEWARE = Path(__file__).parent / "pages_middleware.js"
_CSS = """\
.md-typeset .library-prose { font-family: Georgia, "Iowan Old Style", serif; font-size: 1.05rem;
  line-height: 1.7; }
.md-typeset dl.library-params { display: grid; grid-template-columns: max-content 1fr;
  gap: 0.2rem 1rem; font-size: 0.75rem; }
.md-typeset dl.library-params dt { font-weight: 600; margin: 0; }
.md-typeset dl.library-params dd { margin: 0; }
.md-typeset .library-meta { color: var(--md-default-fg-color--light); font-size: 0.75rem; }
"""
# markdown's own characters, escaped in plain text so it reads as written
_MARKDOWN_CHARS = re.compile(r"([\\`*_\[\]#|])")
# what would start a list or quote at the start of a paragraph, e.g. a teaser "2049. The city…"
_BLOCK_START = re.compile(r"^(\d+)([.)])|^([-+>])")
# code, where the text stands as written, and a raw HTML tag's `<` (not an autolink's) outside it
_CODE = re.compile(r"(?ms)^(```|~~~).*?^\1|`[^`\n]+`")
_TAG = re.compile(r"<(?!(?:https?|mailto):)")
_publishing = threading.Lock()


class PublishError(RuntimeError):
    """Publishing failed, or can't start: the message says why."""


def publish_library(
    repo: Repository,
    settings: PublishSettings,
    env: Mapping[str, str] | None = None,
    *,
    log: Log = print,
    run: Runner = subprocess.run,
    status_of: StatusOf | None = None,
) -> str:
    """Build the Library's published stories into a site and deploy it; returns its URL."""
    env = dict(os.environ if env is None else env)
    check_env(env)
    if not _publishing.acquire(blocking=False):
        raise PublishError("The Library is already being published.")
    try:
        with tempfile.TemporaryDirectory(prefix="longform-library-") as tmp:
            root = Path(tmp)
            count = len(published(repo.list_runs()))
            log(f"Building the site from {count} published {'story' if count == 1 else 'stories'}")
            build_site(repo, root, settings.site_name, run=run)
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

    `index.md` lists the stories, the latest written first, as the Library does; each story
    has a folder (`file_stem`) with its cover (`index.md`) and a page per chapter.
    """
    runs = repo.list_runs()
    shelf = sorted(published(runs), key=written, reverse=True)
    folders = {r.id: file_stem(r) for r in shelf}
    docs.mkdir(parents=True, exist_ok=True)
    nav: list[dict[str, Any]] = [{"Library": "index.md"}]
    for run in shelf:
        folder = docs / folders[run.id]
        folder.mkdir()
        steps = repo.get_steps(run.id)
        chapters = written_chapters(steps)
        (folder / "index.md").write_text(_cover(run, steps, runs, folders), encoding="utf-8")
        for record in chapters:
            page = _chapter(run, record)
            (folder / f"{record.step.chapter_number}.md").write_text(page, encoding="utf-8")
        nav.append(
            {
                story_title(run): [
                    f"{folders[run.id]}/index.md",
                    *(
                        {r.step.label: f"{folders[run.id]}/{r.step.chapter_number}.md"}
                        for r in chapters
                    ),
                ]
            }
        )
    (docs / "index.md").write_text(_index(shelf, folders), encoding="utf-8")
    return nav


def build_site(
    repo: Repository, root: Path, site_name: str, *, run: Runner = subprocess.run
) -> Path:
    """
    Write the markdown, build it with MkDocs and add the middleware; returns the site folder.

    `root` is what wrangler deploys from: the site in `site/`, its middleware in `functions/`.
    """
    docs, site = root / "docs", root / "site"
    nav = write_markdown(repo, docs)
    (docs / "library.css").write_text(_CSS, encoding="utf-8")
    config = {
        "site_name": site_name,
        "docs_dir": str(docs),
        "site_dir": str(site),
        "theme": {
            "name": "material",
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
                    "toggle": {"icon": "material/weather-night", "name": "Switch to dark mode"},
                },
                {
                    "media": "(prefers-color-scheme: dark)",
                    "scheme": "slate",
                    "toggle": {"icon": "material/weather-sunny", "name": "Switch to light mode"},
                },
            ],
        },
        # models often separate paragraphs with single newlines, as the Library allows
        "markdown_extensions": [
            "admonition",
            "attr_list",
            "def_list",
            "md_in_html",
            "nl2br",
            "pymdownx.details",
        ],
        "extra_css": ["library.css"],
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
) -> str:
    """
    Deploy `root`'s site and middleware to the Pages project; returns its URL.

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
    verify_protected(url, status_of=status_of)
    log(f"Published to {url}")
    return url


def verify_protected(
    url: str,
    *,
    status_of: StatusOf | None = None,
    attempts: int = 12,
    wait: float = 10,
) -> None:
    """
    Make sure `url` refuses a reader without credentials (401), allowing time to go live.

    A new project's address can take a few minutes to resolve: not reaching it isn't taken
    for an open site.
    """
    status_of = status_of or _status
    status = 0
    for attempt in range(attempts):
        status = status_of(url)
        if status == 401:
            return
        if attempt < attempts - 1:
            time.sleep(wait)
    if status == 0:
        raise PublishError(
            f"Deployed, but {url} couldn't be reached to check it asks for a password (a new "
            "project's address can take a few minutes). Check it before sharing the URL."
        )
    raise PublishError(
        f"{url} answered HTTP {status}, not 401, without a password: the site may be open. "
        "Check it before sharing the URL."
    )


def _status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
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


def _index(shelf: Sequence[RunRecord], folders: Mapping[str, str]) -> str:
    count = f"{len(shelf)} {'story' if len(shelf) == 1 else 'stories'}"
    parts = ["# Library", f'<p class="library-meta">{count}</p>']
    if not shelf:
        parts.append("No stories are published yet.")
    for run in shelf:
        started, changed = written(run), updated(run)
        dates = f"Written {date_label(started)}"
        if date_label(changed) != date_label(started):
            dates += f" · updated {date_label(changed)}"
        parts.append(f"## [{_text(story_title(run))}]({folders[run.id]}/index.md)")
        parts.append(f'<p class="library-meta">{_e(dates)} · {_e(run.genre_name)}</p>')
        if run.teaser:
            parts.append(_text(run.teaser))
    return "\n\n".join(parts) + "\n"


def _cover(
    run: RunRecord,
    steps: Sequence[StepRecord],
    runs: Sequence[RunRecord],
    folders: Mapping[str, str],
) -> str:
    parts = [
        _front_matter(story_title(run)),
        f'<p class="library-meta">{_e(run.genre_name)}</p>',
        f"# {_text(story_title(run))}",
    ]
    if run.teaser:
        parts.append(f"*{_text(run.teaser)}*")
    if run.previous_story is not None:
        before = prequel(run, runs)
        title = (
            f"[{_text(story_title(before))}](../{folders[before.id]}/index.md)"
            if before and before.id in folders
            else f"*{_text(run.previous_story.title)}*"
        )
        parts.append(f"A sequel to {title}")
    parts.append(_params(story_params(run, steps)))
    prompt = "\n".join(f"    {line}" for line in _prose(run.story_prompt).splitlines())
    parts.append(f'??? note "Story prompt"\n\n{prompt}')
    chapters = written_chapters(steps)
    if chapters:
        toc = "\n".join(
            f"{i}. [{_text(r.step.label)}]({r.step.chapter_number}.md) "
            f'<span class="library-meta">{word_count(r.output):,} words</span>'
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


def _chapter(run: RunRecord, record: StepRecord) -> str:
    parts = [
        _front_matter(record.step.label),
        f'<p class="library-meta"><a href="../">{_e(story_title(run))}</a></p>',
        f"# {_text(record.step.label)}",
        _params(chapter_params(run, record)),
        f'<div class="library-prose" markdown="1">\n\n{_prose(record.output or "")}\n\n</div>',
    ]
    return "\n\n".join(parts) + "\n"


def _front_matter(title: str) -> str:
    """The page's title, for its tab and the previous and next links (its heading isn't first)."""
    return f"---\n{yaml.safe_dump({'title': title}, allow_unicode=True)}---"


def _params(params: Sequence[tuple[str, str]]) -> str:
    rows = "".join(f"<dt>{_e(name)}</dt><dd>{_e(value)}</dd>" for name, value in params)
    return f'<dl class="library-params">{rows}</dl>'


def _prose(text: str) -> str:
    """A model's or the user's markdown, with raw HTML shown as text (as in the Library)."""
    text = text.strip()
    parts: list[str] = []
    at = 0
    for code in _CODE.finditer(text):
        parts += [_TAG.sub("&lt;", text[at : code.start()]), code.group()]
        at = code.end()
    return "".join([*parts, _TAG.sub("&lt;", text[at:])])


def _text(text: str) -> str:
    """Plain text in markdown: shown as written."""
    escaped = _MARKDOWN_CHARS.sub(r"\\\1", _e(" ".join(text.split())))
    return _BLOCK_START.sub(lambda m: f"{m[1]}\\{m[2]}" if m[1] else f"\\{m[3]}", escaped)


def _e(text: str) -> str:
    return html.escape(text, quote=False)
