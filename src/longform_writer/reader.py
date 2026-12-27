"""
The Library tab's reader: published stories as linked HTML pages.

A page is named by its location: `library` (the index: the genres with published stories),
`genre/<key>` (a genre's stories, `Shelf.key`), `story/<run id>` (a story's cover) or
`story/<run id>/<chapter number>`. Links carry the location they lead to in `data-nav`, and
reader.js asks the server for that page when one is clicked. Each page records its own
location on its root element (`data-location`), so the tab can be refreshed in place.
"""

import html
import re
import urllib.parse
from dataclasses import dataclass
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from longform_writer.chapters import record_label
from longform_writer.domain import sampling_label
from longform_writer.export import story_title

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from longform_writer.db import Repository
    from longform_writer.domain import Genre, RunRecord, StepRecord, StepVersion

LIBRARY = "library"

# raw HTML in a chapter is shown as text; models often separate paragraphs with single newlines
_MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True})
_LOCATION = re.compile(r'data-location="([^"]*)"')
# what the chapter's versions say about how it was written, beyond its writer's draft
_REWORKED = {
    "feedback": "revised on feedback",
    "revision": "revised with suggested edits",
    "manual": "edited by hand",
}


@dataclass(frozen=True)
class Shelf:
    """A genre with published stories: one of the Library's index entries."""

    key: str
    """Its genre's id; for stories from before genre ids, `name:` and their genre's name."""
    name: str
    stories: list[RunRecord]
    """The latest written first."""

    @property
    def location(self) -> str:
        return f"genre/{self.key}"


def shelves(runs: Sequence[RunRecord], genres: Sequence[Genre]) -> list[Shelf]:
    """
    The published stories by genre, the genres by name; only genres with stories.

    A genre is named as the catalogue now names it, else (a deleted genre) as its latest
    written story does. A story whose genre isn't in the catalogue (from before genre ids, or
    a deleted genre) goes with the catalogue's genre of its genre's name, else with the other
    such stories of that name, so the same name isn't listed twice.
    """
    names = {g.id: g.name for g in genres}
    by_name = {g.name.casefold(): g.id for g in genres}
    grouped: dict[str, list[RunRecord]] = {}
    for run in sorted(published(runs), key=written, reverse=True):
        grouped.setdefault(_genre_key(run, names, by_name), []).append(run)
    found = [
        Shelf(key, names.get(key, stories[0].genre_name), stories)
        for key, stories in grouped.items()
    ]
    return sorted(found, key=lambda s: (s.name.casefold(), s.key))


def shelf_of(run: RunRecord, found: Sequence[Shelf]) -> Shelf | None:
    return next((s for s in found if any(r.id == run.id for r in s.stories)), None)


def _genre_key(run: RunRecord, names: Mapping[str, str], by_name: Mapping[str, str]) -> str:
    if run.genre_id is not None and run.genre_id in names:
        return run.genre_id
    name = run.genre_name.casefold()
    return by_name.get(name) or f"name:{urllib.parse.quote(name, safe='')}"


def page_html(repo: Repository, location: str | None) -> str:
    """The page at `location`; the index for anything that isn't a genre's or a story's."""
    kind, _, rest = (location or "").partition("/")
    runs = repo.list_runs()
    found = shelves(runs, repo.list_genres())
    if kind == "genre" and rest:
        shelf = next((s for s in found if s.key == rest), None)
        if shelf is None:
            return _missing(location or "", "No stories in this genre are in the Library now.")
        return _genre(shelf)
    if kind != "story" or not rest:
        return _index(found)
    run_id, _, chapter = rest.partition("/")
    run = next((r for r in runs if r.id == run_id and r.published_at), None)
    if run is None:
        return _missing(location or "", "This story isn't in the Library any more.")
    steps = repo.get_steps(run.id)
    shelf = shelf_of(run, found)
    if not chapter:
        return _cover(run, steps, runs, shelf)
    if chapter.isdecimal():
        return _chapter(run, steps, int(chapter), shelf)
    return _missing(location or "", "There's no such chapter.")


def location_of(page: str | None) -> str:
    """The location a page shows (from `page_html`), else the index's."""
    match = _LOCATION.search(page or "")
    return html.unescape(match.group(1)) if match else LIBRARY


def published(runs: Sequence[RunRecord]) -> list[RunRecord]:
    """The published runs, latest published first."""
    shelf = [r for r in runs if r.published_at is not None]
    return sorted(shelf, key=lambda r: r.published_at or r.created_at, reverse=True)


def sequels(run: RunRecord, runs: Sequence[RunRecord]) -> list[RunRecord]:
    """
    The published sequels of a story, in the order they were published.

    A sequel of a run that this one was copied from counts too: the copy is the same story.
    """
    lineage = _lineage(run, {r.id: r for r in runs})
    found = [
        r
        for r in published(runs)
        if r.previous_story is not None and r.previous_story.run_id in lineage
    ]
    return found[::-1]


def prequel(run: RunRecord, runs: Sequence[RunRecord]) -> RunRecord | None:
    """The published story `run` is a sequel to (or the latest published copy of it)."""
    previous = run.previous_story.run_id if run.previous_story else None
    if previous is None:
        return None
    by_id = {r.id: r for r in runs}
    return next((r for r in published(runs) if previous in _lineage(r, by_id)), None)


def written(run: RunRecord) -> datetime:
    """When the story was first started (a copy's, when its original was)."""
    return run.written_at or run.created_at


def updated(run: RunRecord) -> datetime:
    """When the story's text last changed."""
    return run.edited_at or run.finished_at or run.created_at


def _lineage(run: RunRecord, by_id: Mapping[str, RunRecord]) -> set[str]:
    """The run's id and those of the runs it was copied from, back to the first."""
    ids = {run.id}
    current = run.copied_from
    while current is not None and current not in ids:
        ids.add(current)
        source = by_id.get(current)
        current = source.copied_from if source else None
    return ids


def story_count(n: int) -> str:
    return f"{n} {'story' if n == 1 else 'stories'}"


def library_count(found: Sequence[Shelf]) -> str:
    """How many stories the Library has, in how many genres."""
    stories = sum(len(s.stories) for s in found)
    genres = f"{len(found)} {'genre' if len(found) == 1 else 'genres'}"
    return f"{story_count(stories)} in {genres}" if found else story_count(0)


def latest_titles(shelf: Shelf, most: int = 3) -> str:
    """The titles of a genre's latest written stories, for its index entry."""
    titles = [story_title(r) for r in shelf.stories[:most]]
    more = " · …" if len(shelf.stories) > most else ""
    return " · ".join(titles) + more


def _index(found: Sequence[Shelf]) -> str:
    """The genres with published stories, by name."""
    head = f'<header class="reader-masthead"><h1>Library</h1><p>{library_count(found)}</p></header>'
    if not found:
        return _page(
            LIBRARY,
            head + '<p class="reader-empty">No stories are published yet. Tick '
            "<strong>Published</strong> on a story in the Workspace tab to add it here.</p>",
        )
    cards = "".join(
        "<li>"
        + _link(
            s.location,
            f'<span class="reader-card-meta">{story_count(len(s.stories))}</span>'
            f'<span class="reader-card-title">{_e(s.name)}</span>'
            f'<span class="reader-card-teaser">{_e(latest_titles(s))}</span>',
            "reader-card",
        )
        + "</li>"
        for s in found
    )
    return _page(LIBRARY, f'{head}<ul class="reader-shelf">{cards}</ul>')


def _genre(shelf: Shelf) -> str:
    """A genre's published stories, the latest written first."""
    head = (
        f'<header class="reader-masthead"><h1>{_e(shelf.name)}</h1>'
        f"<p>{story_count(len(shelf.stories))}</p></header>"
    )
    cards = "".join(
        f"<li>{_link(f'story/{r.id}', _card(r), 'reader-card')}</li>" for r in shelf.stories
    )
    return _page(
        shelf.location,
        _nav(_link(LIBRARY, "← Library")) + f'{head}<ul class="reader-shelf">{cards}</ul>',
    )


def _card(run: RunRecord) -> str:
    started, changed = written(run), updated(run)
    dates = f"Written {_time(started)}"
    if date_label(changed) != date_label(started):
        dates += f" · updated {_time(changed)}"
    teaser = f'<span class="reader-card-teaser">{_e(run.teaser)}</span>' if run.teaser else ""
    return (
        f'<span class="reader-card-meta">{dates}</span>'
        f'<span class="reader-card-title">{_e(story_title(run))}</span>{teaser}'
    )


def _back(shelf: Shelf | None) -> list[str]:
    """The links back up: to the Library, and the story's genre."""
    up = [_link(LIBRARY, "← Library")]
    if shelf is not None:
        up.append(_link(shelf.location, _e(shelf.name)))
    return up


def _cover(
    run: RunRecord,
    steps: Sequence[StepRecord],
    runs: Sequence[RunRecord],
    shelf: Shelf | None = None,
) -> str:
    location = f"story/{run.id}"
    chapters = written_chapters(steps)
    kicker = _link(shelf.location, _e(shelf.name)) if shelf else _e(run.genre_name)
    parts = [
        _nav(*_back(shelf)),
        '<article class="reader-cover">',
        f'<p class="reader-kicker">{kicker}</p>',
        f'<h1 class="reader-title">{_e(story_title(run))}</h1>',
    ]
    if run.teaser:
        parts.append(f'<p class="reader-teaser">{_e(run.teaser)}</p>')
    if run.previous_story is not None:
        before = prequel(run, runs)
        title = (
            _link(f"story/{before.id}", _e(story_title(before)))
            if before
            else f"<em>{_e(run.previous_story.title)}</em>"
        )
        parts.append(f'<p class="reader-series">A sequel to {title}</p>')
    parts.append(_params(story_params(run, steps)))
    parts.append(
        '<details class="reader-prompt"><summary>Story prompt</summary>'
        f"{_markdown(run.story_prompt)}</details>"
    )
    toc = "".join(
        f"<li>{_link(f'{location}/{r.step.chapter_number}', _e(record_label(r)))}"
        f'<span class="reader-toc-note">{word_count(r.output)} words</span></li>'
        for r in chapters
    )
    parts.append(
        f'<section><h2>Chapters</h2><ol class="reader-toc">{toc}</ol></section>'
        if toc
        else '<p class="reader-empty">No chapters written yet.</p>'
    )
    if found := sequels(run, runs):
        items = "".join(
            f"<li>{_link(f'story/{r.id}', _e(story_title(r)))}"
            + (f'<span class="reader-toc-note">{_e(r.teaser)}</span>' if r.teaser else "")
            + "</li>"
            for r in found
        )
        parts.append(
            f'<section><h2>Sequels</h2><ul class="reader-toc reader-sequels">{items}</ul></section>'
        )
    parts.append("</article>")
    return _page(location, "".join(parts))


def _chapter(
    run: RunRecord, steps: Sequence[StepRecord], number: int, shelf: Shelf | None = None
) -> str:
    location = f"story/{run.id}/{number}"
    chapters = written_chapters(steps)
    at = next((i for i, r in enumerate(chapters) if r.step.chapter_number == number), None)
    if at is None:
        return _missing(location, "There's no such chapter.")
    record = chapters[at]
    cover = f"story/{run.id}"
    title = _e(story_title(run))

    def neighbour(i: int, cls: str) -> str:
        """A link to the chapter before or after, or a space keeping the pager's layout."""
        if not 0 <= i < len(chapters):
            return f'<span class="{cls}"></span>'
        label = _e(record_label(chapters[i]))
        text = f"← {label}" if i < at else f"{label} →"
        return _link(f"{cover}/{chapters[i].step.chapter_number}", text, cls)

    pager = (
        f'<nav class="reader-pager">{neighbour(at - 1, "reader-prev")}'
        f"{_link(cover, 'Contents', 'reader-contents')}{neighbour(at + 1, 'reader-next')}</nav>"
    )
    body = (
        _nav(*_back(shelf), _link(cover, title))
        + '<article class="reader-chapter">'
        + f'<h1 class="reader-title">{_link(cover, title)}</h1>'
        + f'<h2 class="reader-chapter-title">{_e(record_label(record))}</h2>'
        + _params(chapter_params(run, record))
        + f'<div class="reader-prose">{_markdown(record.output or "")}</div>'
        + "</article>"
        + pager
    )
    return _page(location, body)


def story_params(run: RunRecord, steps: Sequence[StepRecord]) -> list[tuple[str, str]]:
    s = run.settings
    chapters = written_chapters(steps)
    words = sum(word_count(r.output) for r in chapters)
    models = (
        [("Model", run.writer_model)]
        if run.planner_model == run.writer_model
        else [("Planner", run.planner_model), ("Writer", run.writer_model)]
    )
    params = [
        ("Genre", run.genre_name),
        *models,
        *([("Editor", run.editor.model_id)] if run.editor else []),
        (
            "Length",
            f"{len(chapters)} chapters · {words:,} words "
            f"(~{s.words_per_chapter:,} per chapter asked)",
        ),
        ("Sampling", sampling_label(s.temperature, s.min_p)),
        ("Mode", run.mode),
        ("Written", date_label(written(run))),
        ("Updated", date_label(updated(run))),
    ]
    if run.published_at:
        params.append(("Published", date_label(run.published_at)))
    return params


def chapter_params(run: RunRecord, record: StepRecord) -> list[tuple[str, str]]:
    s = record.step.settings
    asked = s.words_per_chapter or run.settings.words_per_chapter
    params = [
        ("Model", record.text_model),
        ("Length", f"{word_count(record.output):,} words (~{asked:,} asked)"),
    ]
    # the step's sampling is for its next write: not the text's, on another model since
    if record.text_model == record.step.model_id:
        params.append(("Sampling", s.sampling))
    made_by = _made_by(record.versions)
    editors = list(dict.fromkeys(v.model_id for v in made_by if v.source == "editor"))
    if editors:
        params.append(("Editor", ", ".join(editors)))
    reworked = [
        label for source, label in _REWORKED.items() if any(v.source == source for v in made_by)
    ]
    if reworked:
        params.append(("Revised", ", ".join(reworked)))
    return params


def _made_by(versions: Sequence[StepVersion]) -> list[StepVersion]:
    """
    The versions that made a step's latest text: back to its latest writer's draft.

    Versions from before a regeneration don't count. A restore takes the history of the
    latest earlier version with its text (none, if that's not kept).
    """
    histories: list[list[StepVersion]] = []
    for i, version in enumerate(versions):
        previous = histories[-1] if histories else []
        if version.output is None:  # feedback waiting for its revision: no text yet
            history = previous
        elif version.source == "writer":
            history = []
        elif version.source == "restore":
            # the version it brought back (Restore in review), else the latest with its text
            match = next(
                (
                    j
                    for j in range(i - 1, -1, -1)
                    if versions[j].version == version.restored_from
                    or (version.restored_from is None and versions[j].output == version.output)
                ),
                None,
            )
            history = histories[match] if match is not None else []
        else:
            history = [*previous, version]
        histories.append(history)
    return histories[-1] if histories else []


def _missing(location: str, message: str) -> str:
    return _page(
        location,
        _nav(_link(LIBRARY, "← Library")) + f'<p class="reader-empty">{_e(message)}</p>',
    )


def written_chapters(steps: Sequence[StepRecord]) -> list[StepRecord]:
    return [r for r in steps if r.step.kind == "chapter" and r.output]


def _page(location: str, body: str) -> str:
    return f'<div class="reader" data-location="{_attr(location)}">{body}</div>'


def _nav(*links: str) -> str:
    return f'<nav class="reader-nav">{"".join(links)}</nav>'


def _link(location: str, content: str, cls: str = "") -> str:
    """A link to a reader page; `content` is HTML."""
    attr = f' class="{cls}"' if cls else ""
    return f'<a href="#" data-nav="{_attr(location)}"{attr}>{content}</a>'


def _params(params: Sequence[tuple[str, str]]) -> str:
    rows = "".join(f"<div><dt>{_e(name)}</dt><dd>{_e(value)}</dd></div>" for name, value in params)
    return f'<dl class="reader-params">{rows}</dl>'


def _markdown(text: str) -> str:
    return _MARKDOWN.render(text)


def word_count(text: str | None) -> int:
    return len((text or "").split())


def date_label(value: datetime) -> str:
    local = value.astimezone()
    return f"{local.day} {local:%B %Y}"


def _time(value: datetime) -> str:
    return f'<time datetime="{value.astimezone().date().isoformat()}">{date_label(value)}</time>'


def _e(text: str) -> str:
    """Text as HTML, outside attributes."""
    return html.escape(text, quote=False)


def _attr(text: str) -> str:
    return html.escape(text)
