"""Downloadable artefacts: story markdown, planning markdown and a ZIP bundle."""

import json
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from longform_writer.domain import (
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
    if title := run.custom_title or run.title:
        return title
    first_line = run.story_prompt.strip().splitlines()[0] if run.story_prompt.strip() else ""
    if len(first_line) > _TITLE_MAX:
        first_line = first_line[: _TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
    return first_line or f"Untitled {run.genre_name} story"


def models_used(steps: Sequence[StepRecord]) -> list[str]:
    return list(dict.fromkeys(record.step.model_id for record in steps))


def story_markdown(run: RunRecord, steps: Sequence[StepRecord], *, with_prompt: bool = True) -> str:
    chapters = [r for r in steps if r.step.kind == "chapter" and r.output]
    header = [
        f"# {story_title(run)}",
        *([f"**{run.teaser}**"] if run.teaser else []),
        f"*{run.genre_name} · {', '.join(models_used(steps))} · {run.created_at:%Y-%m-%d}*",
        *([_quote(run.story_prompt)] if with_prompt else []),
    ]
    body = "\n\n---\n\n".join(f"## Chapter {r.step.chapter_number}\n\n{r.output}" for r in chapters)
    return "\n\n".join(header) + "\n\n" + body + "\n"


def previous_story_line(previous: PreviousStory) -> str:
    """What a sequel's steps saw of its previous story."""
    full, last = (
        ("the planning steps and the chapters", "Finalise")
        if previous.writer_sees_all
        else ("the planning steps", "the chapters and Finalise")
    )
    planning = "".join(f" and {label}" for label, _ in previous.planning)
    return (
        f'*Sequel to "{previous.title}": its full text ({len(previous.chapters)} chapters)'
        f"{planning} went to {full}; {last} saw only its last chapter.*"
    )


def summary_markdown(run: RunRecord) -> str:
    """What went into the story (background, prompt) and what Finalise made of it."""
    not_yet = "*Not generated yet: use **Continue** to run the Finalise step.*"
    parts = [
        "## Background context",
        _quote(run.background) if run.background else "*None*",
        *([previous_story_line(run.previous_story)] if run.previous_story else []),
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
    return f"*Model: {record.step.model_id}*\n\n{output}"


_SOURCE_LABELS: dict[VersionSource, str] = {
    "writer": "Writer",
    "editor": "Editor",
    "feedback": "Revision on feedback",
    "revision": "Edits from the Revise chat",
    "restore": "Restored",
    "manual": "Edited by you",
}


def revisions_markdown(steps: Sequence[StepRecord]) -> str:
    """Each step that went through more than one version: drafts, edits and feedback."""
    sections: list[str] = []
    for record in steps:
        if len(record.versions) < 2:
            continue
        parts = [f"## {record.step.label}"]
        for v in record.versions:
            tokens = f" · {v.input_tokens} in / {v.output_tokens} out" if v.input_tokens else ""
            origin = f" version {v.restored_from}" if v.restored_from else ""
            parts.append(
                f"### {v.version}. {_SOURCE_LABELS[v.source]}{origin}\n\n*{v.model_id}{tokens}*"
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
    return "\n".join(
        f"{number}. {edit.reason}\n"
        f"   - ~~{_flat(edit.find)}~~\n"
        f"   - {_flat(edit.replace) or '*(cut)*'}"
        for number, edit in enumerate(edits, 1)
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
        }
        if run.previous_story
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
                "label": r.step.label,
                "kind": r.step.kind,
                "prompt_name": r.step.prompt_name,
                "model": r.step.model_id,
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


def file_stem(run: RunRecord) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", story_title(run).lower()).strip("-")[:40].strip("-")
    return f"{slug or 'story'}-{run.id[:8]}"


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
