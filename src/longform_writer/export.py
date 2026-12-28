"""Downloadable artefacts: story markdown, planning markdown and a ZIP bundle."""

import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from longform_writer.chapters import record_label, step_of
from longform_writer.lore import ADDED_FOLDER, CANON_FILE, lore_size, tokens_label

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from longform_writer.domain import (
        Lore,
        PlannedStep,
        PreviousStory,
        RevisionRound,
        RunRecord,
        StepEdit,
        StepRecord,
        StepVersion,
        VersionSource,
    )

_TITLE_MAX = 80


@dataclass(frozen=True)
class ExportPaths:
    story: Path
    planning: Path
    bundle: Path


# added to the title of a story made from another: by Apply ticked to a copy, Fork, Sequel
COPY_MARK = "(copy)"
FORK_MARK = "(fork)"
SEQUEL_MARK = "(sequel)"


def marked_title(title: str | None, mark: str) -> str | None:
    """E.g. 'The Last Witness (copy)', for a story made from one titled `title`; None if none."""
    return f"{title} {mark}" if title else None


def story_title(run: RunRecord) -> str:
    """The user's own title, else Finalise's, else a stand-in from the prompt."""
    return title_of(run.custom_title, run.title, run.story_prompt, run.genre_name)


def title_of(
    custom_title: str | None, title: str | None, story_prompt: str, genre_name: str
) -> str:
    """`story_title` from a run's fields, for when the whole run isn't read."""
    if found := custom_title or title:
        return found
    first_line = story_prompt.strip().splitlines()[0] if story_prompt.strip() else ""
    if len(first_line) > _TITLE_MAX:
        first_line = first_line[: _TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
    return first_line or f"Untitled {genre_name} story"


def models_used(steps: Sequence[StepRecord]) -> list[str]:
    """The models that wrote the steps' text (`shown_model`)."""
    return list(dict.fromkeys(shown_model(record) for record in steps))


def shown_model(record: StepRecord) -> str:
    """
    The model that wrote a step's text, else (not written yet) the one that will.

    A step not written yet may still have drafts (e.g. after Cancel review): they're to be
    written again, on the step's own model.
    """
    return record.text_model if record.output is not None else record.step.model_id


def story_markdown(run: RunRecord, steps: Sequence[StepRecord], *, with_prompt: bool = True) -> str:
    chapters = [r for r in steps if r.step.kind == "chapter" and r.output]
    header = [
        f"# {story_title(run)}",
        *([f"**{run.teaser}**"] if run.teaser else []),
        f"*{run.genre_name} · {', '.join(models_used(steps))} · {run.created_at:%Y-%m-%d}*",
        *([_quote(run.story_prompt)] if with_prompt else []),
    ]
    body = "\n\n---\n\n".join(f"## {record_label(r)}\n\n{r.output}" for r in chapters)
    return "\n\n".join(header) + "\n\n" + body + "\n"


def previous_story_line(previous: PreviousStory, steps: Sequence[StepRecord] = ()) -> str:
    """
    What a sequel's steps saw of its previous story.

    If Writer sees the full previous story was changed mid-story, each chapter saw what it
    was set to when the chapter was written (`chapter_saw_all`).
    """
    chapters = [r for r in steps if r.step.kind == "chapter"]
    saw = [r.step for r in chapters if chapter_saw_all(previous, r)]
    sees_all = len(saw) == len(chapters) if previous.changes and chapters else None
    if sees_all is None:  # never changed: every chapter saw what it's set to
        sees_all = previous.writer_sees_all
    if saw and not sees_all:
        full, last = f"the planning steps and {parts_label(saw)}", "the other chapters and Finalise"
    elif sees_all:
        full, last = "the planning steps and the chapters", "Finalise"
    else:
        full, last = "the planning steps", "the chapters and Finalise"
    planning = "".join(f" and {label}" for label, _ in previous.planning)
    return (
        f'*Sequel to "{previous.title}": its full text ({len(previous.chapters)} chapters)'
        f"{planning} went to {full}; {last} saw only its last chapter.*"
    )


def lore_line(lore: Lore, *, editor: bool, lore_steps: bool = False) -> str:
    """
    What the steps saw of a setting's lore.

    `editor`: the story's chapters are edited; `lore_steps`: it has Story or Setting lore steps.
    """
    terms = f", with {len(lore.glossary)} glossary terms" if lore.glossary else ""
    name = f"{lore.name}, " if lore.name else ""
    size = f"({tokens_label(lore_size(lore))}{terms})"
    if lore.attached:
        return (
            f"*Lore: {name}{_lore_sources(lore)} {size}. The story was added to the setting "
            "once written: only the lore steps run then read it, in full.*"
        )
    glossary = (
        " The editor got the glossary entries for the terms each chapter uses."
        if editor and lore.glossary
        else ""
    )
    after = " and the lore steps after the chapters" if lore_steps else ""
    return (
        f"*Lore: {name}{_lore_sources(lore)} {size}. The planning steps{after} read it in "
        f"full; the chapters and Finalise saw the Lore brief written from it instead.{glossary}*"
    )


def _lore_sources(lore: Lore) -> str:
    """Where the lore's files came from: the folder, and a setting's canon and additions."""
    paths = [path for path, _ in lore.files]
    canon = lore.setting_id is not None and CANON_FILE in paths
    added = sum(path.startswith(f"{ADDED_FOLDER}/") for path in paths) if lore.setting_id else 0
    folder = len(paths) - canon - added
    parts = [f"{folder} files" + (f" from `{lore.path}`" if lore.path else "")] if folder else []
    if canon:
        parts.append("its canon")
    if added:
        parts.append("1 story's addition" if added == 1 else f"{added} stories' additions")
    if len(parts) < 2:
        return parts[0] if parts else "0 files"
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def chapter_saw_all(previous: PreviousStory, record: StepRecord) -> bool:
    """
    Whether a sequel's chapter saw its previous story in full when its text was written.

    That's when its writer, or a feedback revision, wrote its text (`StepRecord.text_origin`:
    an edit doesn't change what it was written from); a chapter not written yet will see what
    it's set to now.
    """
    origin = record.text_origin
    return previous.sees_all_at(origin.created_at) if origin else previous.writer_sees_all


def parts_label(steps: Sequence[PlannedStep | StepRecord]) -> str:
    """E.g. 'Final plan, Characters, Chapters 1–3, 5': chapters by number, in runs."""
    names = [
        record_label(s)
        for s in steps
        if step_of(s).kind != "chapter" or step_of(s).chapter_number is None
    ]
    chapters = sorted(
        (
            s
            for s in steps
            if step_of(s).kind == "chapter" and step_of(s).chapter_number is not None
        ),
        key=lambda s: step_of(s).chapter_number or 0,
    )
    numbers = [step_of(s).chapter_number for s in chapters]
    if numbers:
        if any(getattr(s, "display_title", None) for s in chapters):
            names.extend(record_label(s) for s in chapters)
        else:
            spans: list[list[int]] = []
            for number in numbers:
                assert number is not None
                if spans and number == spans[-1][-1] + 1:
                    spans[-1].append(number)
                else:
                    spans.append([number])
            listed = ", ".join(str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}" for s in spans)
            names.append(f"{'Chapter' if len(numbers) == 1 else 'Chapters'} {listed}")
    return ", ".join(names)


def summary_markdown(run: RunRecord, steps: Sequence[StepRecord] = ()) -> str:
    """What went into the story (background, prompt) and what Finalise made of it."""
    not_yet = "*Not generated yet: use **Continue** to run the Finalise step.*"
    parts = [
        "## Background context",
        _quote(run.background) if run.background else "*None*",
        *(
            [
                lore_line(
                    run.lore,
                    editor=run.editor is not None,
                    lore_steps=any(r.step.kind in ("story_lore", "setting_lore") for r in steps),
                )
            ]
            if run.lore
            else []
        ),
        *([previous_story_line(run.previous_story, steps)] if run.previous_story else []),
        "## Story prompt",
        _quote(run.story_prompt),
        "## Author's notes",
        run.author_notes or not_yet,
        "## Synopsis",
        run.synopsis or not_yet,
    ]
    return "\n\n".join(parts) + "\n"


def planning_markdown(run: RunRecord, steps: Sequence[StepRecord]) -> str:
    """The story's inputs, then each planning step's text (every step but the chapters)."""
    parts = [f"# Planning: {story_title(run)}", planning_overview_markdown(run)]
    parts.extend(f"## {r.step.label}\n\n{planning_step_markdown(r)}" for r in planning_steps(steps))
    return "\n\n".join(parts) + "\n"


def planning_overview_markdown(run: RunRecord) -> str:
    """What the story was planned from: genre, background, prompt and genre guidance."""
    parts = [
        f"**Genre:** {_genre(run)}",
        *([f"**Background context:**\n\n{_quote(run.background)}"] if run.background else []),
        f"**Story prompt:**\n\n{_quote(run.story_prompt)}",
    ]
    if run.genre_guidance:
        guidance = "\n\n".join(
            f"**{name}:**\n\n{_quote(text)}" for name, text in run.genre_guidance.items()
        )
        parts.append(f"## Genre guidance\n\n{guidance}")
    return "\n\n".join(parts)


def _genre(run: RunRecord) -> str:
    """The run's genre, with the name its prompts gave it if that's another."""
    if run.genre_context_name == run.genre_name:
        return run.genre_name
    return f"{run.genre_name} (to the model: {run.genre_context_name})"


def planning_steps(steps: Sequence[StepRecord]) -> list[StepRecord]:
    """The planning steps: every step but the chapters, in order."""
    return [r for r in steps if r.step.kind != "chapter"]


def planning_step_markdown(record: StepRecord) -> str:
    """A planning step's model and text."""
    output = record.output if record.output is not None else "*(not generated yet)*"
    return f"*Model: {shown_model(record)}*\n\n{output}"


_SOURCE_LABELS: dict[VersionSource, str] = {
    "writer": "Writer",
    "editor": "Editor",
    "feedback": "Revision on feedback",
    "revision": "Suggested edits",
    "restore": "Restored",
    "manual": "Edited by you",
}


def revisions_markdown(steps: Sequence[StepRecord]) -> str:
    """Each step that went through more than one version: drafts, edits and feedback."""
    sections: list[str] = []
    for record in steps:
        if len(record.versions) < 2:
            continue
        parts = [f"## {record_label(record)}"]
        for v in record.versions:
            tokens = f" · {v.input_tokens} in / {v.output_tokens} out" if v.input_tokens else ""
            via = f" via {v.provider}" if v.provider else ""
            origin = f" version {v.restored_from}" if v.restored_from else ""
            parts.append(
                f"### {v.version}. {_SOURCE_LABELS[v.source]}{origin}\n\n"
                f"*{v.model_id}{via}{tokens}*"
            )
            if v.feedback:
                parts.append(f"**Feedback:**\n\n{_quote(v.feedback)}")
            declined = [p for p in v.proposals or [] if p.status != "applied"]
            if v.proposals and v.output is not None:
                parts.append(
                    f"*Proposed {len(v.proposals)}, applied {len(v.proposals) - len(declined)}*"
                )
            if v.source in ("editor", "revision") and v.output is not None:
                parts.append(edits_markdown(v.edits) if v.edits else "*No edits.*")
            if v.output is not None and declined:
                parts.append("**Not applied:**\n\n" + edits_markdown([p.edit for p in declined]))
            parts.append(
                f"<details><summary>Output</summary>\n\n{v.output}\n\n</details>"
                if v.output is not None
                else _pending_text(v)
            )
        sections.append("\n\n".join(parts))
    if not sections:
        return (
            "*No revisions: a step gets more than one version when the editor or your "
            "feedback changes it.*\n"
        )
    return "\n\n".join(sections) + "\n"


def _pending_text(version: StepVersion) -> str:
    if version.source != "editor":
        return "*Revising…*"
    if version.proposals is None:
        return "*Editing…*"
    return "*Its edits await your decision.*\n\n" + edits_markdown(
        [p.edit for p in version.proposals]
    )


def edits_markdown(edits: Sequence[StepEdit]) -> str:
    return "\n".join(_edit_markdown(number, edit) for number, edit in enumerate(edits, 1))


def _edit_markdown(number: int, edit: StepEdit) -> str:
    """An edit as a numbered item: its reason, then the text (or title) before and after."""
    if edit.title:
        before = f"~~{_flat(edit.find)}~~" if edit.find else "*(untitled)*"
        return f"{number}. New title: {edit.reason}\n   - {before}\n   - {_flat(edit.replace)}"
    return (
        f"{number}. {edit.reason}\n"
        f"   - ~~{_flat(edit.find)}~~\n"
        f"   - {_flat(edit.replace) or '*(cut)*'}"
    )


def _flat(text: str) -> str:
    return " ".join(text.split())


def metadata(
    run: RunRecord, steps: Sequence[StepRecord], rounds: Sequence[RevisionRound] = ()
) -> dict[str, Any]:
    return {
        "run_id": run.id,
        "title": story_title(run),
        "teaser": run.teaser,
        "synopsis": run.synopsis,
        "author_notes": run.author_notes,
        "status": run.status,
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "published_at": run.published_at.isoformat() if run.published_at else None,
        "planner_model": run.planner_model,
        "writer_model": run.writer_model,
        "genre": run.genre_name,
        "genre_context_name": run.genre_context_name,
        "genre_guidance": run.genre_guidance,
        "background": run.background,
        "genre_id": run.genre_id,
        "previous_story": {
            "title": run.previous_story.title,
            "run_id": run.previous_story.run_id,
            "chapters": len(run.previous_story.chapters),
            "planning": [label for label, _ in run.previous_story.planning],
            "writer_sees_all": run.previous_story.writer_sees_all,
            # changed mid-story: when, and to what; and the chapters that saw it in full
            "changes": [
                {"at": at.isoformat(), "writer_sees_all": sees_all}
                for at, sees_all in run.previous_story.changes
            ],
            "chapters_saw_all": [
                r.step.chapter_number
                for r in steps
                if r.step.kind == "chapter"
                and r.versions
                and chapter_saw_all(run.previous_story, r)
            ],
            **(
                {"chapter_titles": list(run.previous_story.chapter_titles)}
                if any(run.previous_story.chapter_titles)
                else {}
            ),
        }
        if run.previous_story
        else None,
        "lore": {
            "name": run.lore.name,
            "path": run.lore.path,
            "files": [path for path, _ in run.lore.files],
            "glossary_terms": len(run.lore.glossary),
        }
        if run.lore
        else None,
        "story_prompt": run.story_prompt,
        "settings": run.settings.model_dump(),
        "mode": run.mode,
        "editor": {
            "model": run.editor.model_id,
            "context_steps": run.editor.context_steps,
            "recent_chapters": run.editor.recent_chapters,
            "settings": asdict(run.editor.settings),
        }
        if run.editor
        else None,
        "steps": [
            {
                "index": r.step.index,
                "name": r.step.name,
                "label": record_label(r),
                "chapter_title": r.chapter_title,
                "kind": r.step.kind,
                "prompt_name": r.step.prompt_name,
                "model": r.text_model,  # the one that wrote its text
                "next_model": r.step.model_id,  # the one it's written with next, as `settings`
                "settings": asdict(r.step.settings),
                "status": r.status,
                "attempts": r.attempts,
                "retry_reasons": r.notes,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cache_read_tokens": r.cache_read_tokens,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "versions": [
                    {
                        "version": v.version,
                        "source": v.source,
                        "model": v.model_id,
                        "provider": v.provider,
                        "chapter_title": v.chapter_title,
                        "feedback": v.feedback,
                        "edits": [asdict(edit) for edit in v.edits],
                        # an editor pass in review: everything it proposed, and the outcome
                        "restored_from": v.restored_from,
                        "proposals": None
                        if v.proposals is None
                        else [
                            {**asdict(p.edit), "status": p.status, "comment": p.comment}
                            for p in v.proposals
                        ],
                        "input_tokens": v.input_tokens,
                        "output_tokens": v.output_tokens,
                        "cache_read_tokens": v.cache_read_tokens,
                        "created_at": v.created_at.isoformat(),
                        "output": v.output,
                    }
                    for v in r.versions
                ],
            }
            for r in steps
        ],
        "revision_rounds": [
            {
                "round": r.round,
                "kind": r.kind,
                "model": r.model_id,
                "reasoning": r.reasoning,
                "max_tokens": r.max_tokens,
                "temperature": r.temperature,
                "min_p": r.min_p,
                "provider": r.provider,
                "status": r.status,
                "request": r.request,
                "reply": r.reply,
                "error": r.error,
                "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens,
                "cache_read_tokens": r.usage.cache_read_tokens,
                "created_at": r.created_at.isoformat(),
                "applied_at": r.applied_at.isoformat() if r.applied_at else None,
                "reopened_from": r.reopened_from,
                "redo_of": r.redo_of,
                "targets": r.targets,
                "edits": [
                    {
                        "number": e.number,
                        "step_index": e.step_index,
                        "status": e.status,
                        "comment": e.comment,
                    }
                    | asdict(e.edit)
                    for e in r.edits
                ],
            }
            for r in rounds
        ],
    }


def slug(text: str) -> str:
    """`text` for a file or folder name: lower case letters and digits, dashed, at most 40."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40].strip("-")


def file_stem(run: RunRecord) -> str:
    return f"{slug(story_title(run)) or 'story'}-{run.id[:8]}"


def delete_exports(run_id: str, exports_dir: Path) -> None:
    shutil.rmtree(exports_dir / run_id, ignore_errors=True)


def write_exports(
    run: RunRecord,
    steps: Sequence[StepRecord],
    exports_dir: Path,
    rounds: Sequence[RevisionRound] = (),
) -> ExportPaths:
    """Write story, planning and bundle files for a run; returns their paths."""
    out_dir = exports_dir / run.id
    # file names follow the title, so clear out any written under an earlier one
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    stem = file_stem(run)
    story = story_markdown(run, steps)
    planning = planning_markdown(run, steps)
    meta = json.dumps(metadata(run, steps, rounds), indent=2)

    story_path = out_dir / f"{stem}-story.md"
    planning_path = out_dir / f"{stem}-planning.md"
    bundle_path = out_dir / f"{stem}.zip"
    story_path.write_text(story)
    planning_path.write_text(planning)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr(f"{stem}/story.md", story)
        bundle.writestr(f"{stem}/planning.md", planning)
        bundle.writestr(f"{stem}/metadata.json", meta)
    return ExportPaths(story=story_path, planning=planning_path, bundle=bundle_path)


def _quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.strip().splitlines())
