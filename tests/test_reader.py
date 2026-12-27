"""Tests for the Library tab's reader pages."""

import sqlite3
from datetime import datetime
from typing import TYPE_CHECKING

from longform_writer.domain import Finalise, Genre, NewRun, PreviousStory
from longform_writer.reader import LIBRARY, location_of, page_html

from .conftest import NOIR, PLAIN, make_steps

if TYPE_CHECKING:
    from longform_writer.config import Workspace
    from longform_writer.db import Repository


def write_story(
    repo: Repository,
    workspace: Workspace,
    run_id: str,
    title: str,
    *,
    teaser: str = "A teaser.",
    previous: PreviousStory | None = None,
    publish: bool = True,
    genre: Genre | str = "Noir",
) -> None:
    """
    A finished story with three chapters (the minimal pipeline's), titled.

    Its genre is a catalogue genre, or a name: a story from before genre ids.
    """
    genre_id, genre_name = (genre.id, genre.name) if isinstance(genre, Genre) else (None, genre)
    repo.create_run(
        NewRun(
            id=run_id,
            planner_model="plan/model",
            writer_model="write/model",
            genre_name=genre_name,
            genre_context_name=genre_name,
            genre_guidance={},
            story_prompt="A detective who is also the victim.",
            settings=workspace.config.run_defaults,
            previous_story=previous,
            genre_id=genre_id,
        ),
        make_steps(workspace),
    )
    for record in repo.get_steps(run_id):
        number = record.step.chapter_number
        output = f"Chapter {number} of {title}." if number else "Plan."
        repo.add_version(
            run_id, record.step.index, source="writer", model_id=record.step.model_id, output=output
        )
        repo.promote_step(run_id, record.step.index, output=output)
    repo.set_finalise(run_id, Finalise(title, teaser, "Synopsis.", "Notes."))
    repo.set_status(run_id, "completed")
    if publish:
        repo.set_published(run_id, True)


def sequel_of(run_id: str, title: str) -> PreviousStory:
    return PreviousStory(title, ("Its chapter.",), run_id=run_id)


def _noon(month: int, day: int) -> str:
    """A stored timestamp at local noon, so its date doesn't depend on the time zone."""
    return datetime(2026, month, day, 12).astimezone().isoformat()


class TestIndex:
    def test_lists_the_genres_with_published_stories_by_name(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", genre=NOIR)
        write_story(repo, workspace, "draft", "Not Yet", genre=PLAIN, publish=False)
        write_story(repo, workspace, "second", "Salt & Iron", genre="Noir")  # from before ids
        write_story(repo, workspace, "third", "Dragons", genre="Fantasy")  # a deleted genre

        page = page_html(repo, LIBRARY)
        assert page.startswith('<div class="reader" data-location="library">')
        assert "3 stories in 2 genres" in page
        assert "Plain" not in page and "Not Yet" not in page  # no published stories
        # by name, each card a link to its genre's page, naming its latest stories
        assert page.index("Fantasy") < page.index("Noir")
        assert f'<a href="#" data-nav="genre/{NOIR.id}" class="reader-card">' in page
        assert 'data-nav="genre/name:fantasy"' in page
        assert "2 stories" in page
        assert "Salt &amp; Iron · The Last Witness" in page

    def test_names_a_genre_as_the_catalogue_does(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "first", "The Last Witness", genre=NOIR)
        repo.save_genre(Genre("Hardboiled", context_name="Noir", id=NOIR.id))

        page = page_html(repo, LIBRARY)
        assert '<span class="reader-card-title">Hardboiled</span>' in page
        cover = page_html(repo, "story/first")
        assert (
            f'<p class="reader-kicker"><a href="#" data-nav="genre/{NOIR.id}">Hardboiled' in cover
        )
        assert ">Noir<" not in cover.split("<dl", 1)[0]

    def test_a_deleted_genre_shares_a_shelf_with_others_of_its_name(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        gone = Genre("Fantasy", context_name="Fantasy")
        write_story(repo, workspace, "first", "Dragons", genre=gone)  # never in the catalogue
        write_story(repo, workspace, "second", "Wyverns", genre="Fantasy")  # from before ids

        page = page_html(repo, LIBRARY)
        assert "2 stories in 1 genre" in page
        assert page.count('class="reader-card"') == 1

    def test_says_how_to_publish_when_empty(self, repo: Repository, workspace: Workspace) -> None:
        write_story(repo, workspace, "draft", "Not Yet", publish=False)
        assert "No stories are published yet" in page_html(repo, LIBRARY)

    def test_anything_else_is_the_index(self, repo: Repository, workspace: Workspace) -> None:
        for location in (None, "", "nonsense", "story/", "story"):
            assert location_of(page_html(repo, location)) == LIBRARY


class TestGenre:
    def test_lists_its_published_stories_latest_written_first(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(
            repo,
            workspace,
            "first",
            "The Last Witness",
            teaser="She solved every case.",
            publish=False,
        )
        write_story(repo, workspace, "draft", "Not Yet", publish=False)
        write_story(repo, workspace, "second", "Salt & Iron")
        write_story(repo, workspace, "other", "Dragons", genre="Fantasy")
        repo.set_published("first", True)  # published last, but written first

        page = page_html(repo, f"genre/{NOIR.id}")
        assert location_of(page) == f"genre/{NOIR.id}"
        assert '<a href="#" data-nav="library">← Library</a>' in page
        assert "<h1>Noir</h1>" in page and "2 stories" in page
        assert "Not Yet" not in page and "Dragons" not in page
        # escaped, newest first, each card a link to its cover
        assert page.index("Salt &amp; Iron") < page.index("The Last Witness")
        assert '<a href="#" data-nav="story/first" class="reader-card">' in page
        assert "She solved every case." in page

    def test_cards_date_the_story_from_its_original_to_its_latest_text(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness", publish=False)
        with sqlite3.connect(repo.path) as conn:
            conn.execute("UPDATE runs SET created_at = ? WHERE id = 'run1'", (_noon(1, 2),))
        repo.copy_run("run1", "copy")
        repo.delete_run("run1")  # the copy keeps its date
        repo.set_published("copy", True)
        with sqlite3.connect(repo.path) as conn:
            conn.execute("UPDATE step_versions SET text_at = ?", (_noon(3, 4),))

        page = page_html(repo, f"genre/{NOIR.id}")
        assert '<time datetime="2026-01-02">2 January 2026</time>' in page  # the original's
        assert 'updated <time datetime="2026-03-04">4 March 2026</time></span>' in page
        cover = page_html(repo, "story/copy")
        assert "<dt>Written</dt><dd>2 January 2026</dd>" in cover
        assert "<dt>Updated</dt><dd>4 March 2026</dd>" in cover

    def test_cards_leave_out_an_update_on_the_day_it_was_written(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        page = page_html(repo, f"genre/{NOIR.id}")
        assert "Written <time" in page and "updated" not in page

    def test_a_genre_known_only_by_its_name(self, repo: Repository, workspace: Workspace) -> None:
        write_story(repo, workspace, "first", "Dragons", genre="Science / Fiction")

        index = page_html(repo, LIBRARY)
        location = index.split('data-nav="', 2)[1].split('"', 1)[0]
        assert location == "genre/name:science%20%2F%20fiction"
        page = page_html(repo, location)
        assert location_of(page) == location
        assert "<h1>Science / Fiction</h1>" in page
        assert 'data-nav="story/first"' in page

    def test_a_genre_without_published_stories(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness", publish=False)
        for location in (f"genre/{NOIR.id}", "genre/gone"):
            page = page_html(repo, location)
            assert "No stories in this genre" in page
            assert 'data-nav="library"' in page


class TestCover:
    def test_shows_the_story_its_settings_and_chapters(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness", teaser="She solved every case.")

        page = page_html(repo, "story/run1")
        assert location_of(page) == "story/run1"
        assert '<a href="#" data-nav="library">← Library</a>' in page
        assert f'<p class="reader-kicker"><a href="#" data-nav="genre/{NOIR.id}">Noir</a>' in page
        assert '<h1 class="reader-title">The Last Witness</h1>' in page
        assert "She solved every case." in page
        for name, value in (
            ("Planner", "plan/model"),
            ("Writer", "write/model"),
            ("Length", "3 chapters · 18 words (~1,000 per chapter asked)"),
            ("Sampling", "temperature 0.7 · min_p 0.1"),
            ("Mode", "one-shot"),
        ):
            assert f"<dt>{name}</dt><dd>{value}</dd>" in page
        assert "A detective who is also the victim." in page  # the prompt, folded away
        links = [f'data-nav="story/run1/{n}">Chapter {n}</a>' for n in (1, 2, 3)]
        assert all(link in page for link in links)
        assert page.index(links[0]) < page.index(links[1]) < page.index(links[2])
        assert "Sequels" not in page and "A sequel to" not in page

    def test_links_published_sequels_and_the_story_before(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        write_story(repo, workspace, "run2", "The Second Witness", previous=sequel_of("run1", "x"))
        write_story(
            repo, workspace, "run3", "Draft Sequel", previous=sequel_of("run1", "x"), publish=False
        )
        write_story(repo, workspace, "run4", "The Third Witness", previous=sequel_of("run1", "x"))

        cover = page_html(repo, "story/run1")
        sequels = cover[cover.index("<h2>Sequels</h2>") :]
        assert 'data-nav="story/run2">The Second Witness</a>' in sequels
        assert 'data-nav="story/run4">The Third Witness</a>' in sequels
        assert sequels.index("story/run2") < sequels.index("story/run4")  # published order
        assert "Draft Sequel" not in sequels
        sequel = page_html(repo, "story/run2")
        assert 'A sequel to <a href="#" data-nav="story/run1">The Last Witness</a>' in sequel

        # the story before, unpublished: named but not linked
        repo.set_published("run1", False)
        assert "A sequel to <em>x</em>" in page_html(repo, "story/run2")

    def test_a_published_copy_stands_in_for_the_story_it_copies(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness", publish=False)
        write_story(repo, workspace, "run2", "The Second Witness", previous=sequel_of("run1", "x"))
        repo.copy_run("run1", "copy")
        repo.set_published("copy", True)

        assert 'A sequel to <a href="#" data-nav="story/copy">' in page_html(repo, "story/run2")
        assert 'data-nav="story/run2">The Second Witness</a>' in page_html(repo, "story/copy")

    def test_an_unpublished_story_is_not_shown(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness", publish=False)
        for location in ("story/run1", "story/run1/1", "story/gone"):
            page = page_html(repo, location)
            assert "The Last Witness" not in page
            assert "isn't in the Library" in page
            assert 'data-nav="library"' in page


class TestChapter:
    def test_shows_the_chapter_its_settings_and_links(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")

        page = page_html(repo, "story/run1/2")
        assert location_of(page) == "story/run1/2"
        assert '<a href="#" data-nav="library">← Library</a>' in page
        assert f'<a href="#" data-nav="genre/{NOIR.id}">Noir</a>' in page
        # the story's title heads the page, the chapter's under it
        assert (
            '<h1 class="reader-title"><a href="#" data-nav="story/run1">The Last Witness</a>'
            in page
        )
        assert '<h2 class="reader-chapter-title">Chapter 2</h2>' in page
        assert "<dt>Model</dt><dd>run/model</dd>" in page  # the step's own
        assert "<dt>Length</dt><dd>6 words (~1,000 asked)</dd>" in page
        assert "<p>Chapter 2 of The Last Witness.</p>" in page
        pager = page[page.index('<nav class="reader-pager">') :]
        assert 'data-nav="story/run1/1" class="reader-prev">← Chapter 1</a>' in pager
        assert 'data-nav="story/run1" class="reader-contents">Contents</a>' in pager
        assert 'data-nav="story/run1/3" class="reader-next">Chapter 3 →</a>' in pager

    def test_names_the_model_that_wrote_the_chapter_not_the_steps_next(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        chapter2 = next(r for r in repo.get_steps("run1") if r.step.chapter_number == 2)
        # Step settings (or a cancelled Regenerate) gave it another model since
        repo.set_step_settings("run1", [(chapter2.step.index, "b/other", chapter2.step.settings)])

        page = page_html(repo, "story/run1/2")
        assert f"<dt>Model</dt><dd>{chapter2.step.model_id}</dd>" in page
        assert "b/other" not in page
        assert "<dt>Sampling</dt>" not in page  # the step's is b/other's, for its next write

    def test_first_and_last_chapters_link_one_way(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        first, last = page_html(repo, "story/run1/1"), page_html(repo, "story/run1/3")
        assert '<span class="reader-prev"></span>' in first and "reader-next" in first
        assert '<span class="reader-next"></span>' in last and "← Chapter 2" in last

    def test_renders_markdown_and_escapes_html(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        chapter = repo.get_steps("run1")[3]
        text = "She *knew*.\nThe end.\n\n<script>alert(1)</script>"
        repo.edit_step("run1", chapter.step.index, output=text)

        page = page_html(repo, f"story/run1/{chapter.step.chapter_number}")
        assert "<p>She <em>knew</em>.<br />\nThe end.</p>" in page
        assert "<script>" not in page and "&lt;script&gt;" in page
        assert "<dt>Revised</dt><dd>edited by hand</dd>" in page

    def test_names_the_editor(self, repo: Repository, workspace: Workspace) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        chapter = repo.get_steps("run1")[2]
        assert chapter.step.chapter_number == 1
        repo.add_version(
            "run1", chapter.step.index, source="editor", model_id="ed/model", output="Edited."
        )
        repo.promote_step("run1", chapter.step.index, output="Edited.")
        assert "<dt>Editor</dt><dd>ed/model</dd>" in page_html(repo, "story/run1/1")

    def test_a_missing_chapter(self, repo: Repository, workspace: Workspace) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        for location in ("story/run1/9", "story/run1/two"):
            page = page_html(repo, location)
            assert "There's no such chapter." in page
            assert location_of(page) == location


class TestMadeBy:
    def test_a_regenerated_chapter_drops_the_edits_to_its_old_draft(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        index = repo.get_steps("run1")[2].step.index  # chapter 1
        repo.add_version("run1", index, source="editor", model_id="ed/model", output="Edited.")
        repo.edit_step("run1", index, output="Mine.")
        repo.add_version("run1", index, source="writer", model_id="new/model", output="Anew.")
        repo.promote_step("run1", index, output="Anew.")

        page = page_html(repo, "story/run1/1")
        assert "<dt>Editor</dt>" not in page and "<dt>Revised</dt>" not in page

    def test_a_restore_takes_the_history_of_the_text_it_restores(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        index = repo.get_steps("run1")[2].step.index
        repo.add_version("run1", index, source="editor", model_id="ed/model", output="Edited.")
        repo.edit_step("run1", index, output="Mine.")
        repo.restore_steps("run1", 1, [(index, "Edited.")])

        page = page_html(repo, "story/run1/1")
        assert "<dt>Editor</dt><dd>ed/model</dd>" in page
        assert "<dt>Revised</dt>" not in page  # the hand edit came after the restored text

        repo.restore_steps("run1", 1, [(index, "Chapter 1 of The Last Witness.")])
        page = page_html(repo, "story/run1/1")
        assert "<dt>Editor</dt>" not in page


class TestChapterTitles:
    def test_titled_chapters_display_in_the_cover_toc_and_pager(
        self, repo: Repository, workspace: Workspace
    ) -> None:
        write_story(repo, workspace, "run1", "The Last Witness")
        index = next(r.step.index for r in repo.get_steps("run1") if r.step.chapter_number == 2)
        repo.set_chapter_title("run1", index, "The Rain")

        cover = page_html(repo, "story/run1")
        assert 'data-nav="story/run1/2">Chapter Two - The Rain</a>' in cover
        assert 'data-nav="story/run1/1">Chapter 1</a>' in cover

        chapter = page_html(repo, "story/run1/2")
        assert '<h2 class="reader-chapter-title">Chapter Two - The Rain</h2>' in chapter
        pager = chapter[chapter.index('<nav class="reader-pager">') :]
        assert 'data-nav="story/run1/3" class="reader-next">Chapter 3 →</a>' in pager
        previous = page_html(repo, "story/run1/1")
        assert (
            'data-nav="story/run1/2" class="reader-next">Chapter Two - The Rain →</a>' in previous
        )
