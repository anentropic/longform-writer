# Guidance for AI Agents

Private Python application (not a published library). Docs live in README.md only.

## Project Structure

- **Source**: `src/longform_writer/` (entry point: `cli.py`, script `longform-writer`)
- **Tests**: `tests/`, fixtures in `conftest.py`
- **Build**: uv + pyproject.toml, uv_build backend
- **Python**: 3.14, type-checked with ty

## How It Works

- A run is one replayed conversation: each pipeline step (`config.yaml`) sends
  `prompts/<name>.md` as the next user turn after all earlier turns. Steps and their rendered
  prompts are snapshotted per run at creation (`pipeline.plan_steps`), so config edits don't
  change existing runs; `pipeline.plan_completion` can only append trailing steps
- Reasoning: a model's own setting comes from `config.models` (`settings.extras`); a step's
  `StepSettings.reasoning` effort (from a pipeline step's own `reasoning`, else the run's
  `planner_reasoning`/`writer_reasoning`; the editor's; or Step settings) replaces its level in
  `llm.make_model_settings` and survives a model switch (`with_model`). Every request from the
  Write tab carries its own model and settings (`RequestSettings`, from the boxes, which
  `work_defaults` fills from what the action starts from, `default_request`): a Rewrite or
  Regenerate's become the step's (`pipeline.requested_settings`); a round's are its own
  (`revision_rounds.reasoning`/`max_tokens`/`temperature`/`min_p`: None the default, max_tokens 0
  no limit), on each chapter's editor for an editor pass (`pipeline.requested_editor`). A
  model's `efforts` in `config.models` are taken out into `AppConfig.model_efforts` (not sent);
  the UI refuses an effort a model doesn't list (`effort_problem`) when a run starts, on Step
  settings, and on every request
- Sampling: `StepSettings.temperature`/`min_p` None sends neither, so a model's own from
  `config.models` (`temperature`, `min_p`, in `extras`; `llm.make_model_settings` moves
  `min_p` into `extra_body`) or else the provider's default applies; `generation` leaves both
  unset. `StepSettings.sampling` labels what is sent
- Config (`config.AppConfig`) mirrors `config.yaml`: `planner`/`writer` (`RoleConfig`:
  model, reasoning), `editor` (its `max_tokens` is the editor's own, not the story's),
  `generation` (story defaults), `retries`. A run's settings
  are a `GenerationSettings` snapshot, assembled by `AppConfig.run_defaults` and stored as
  is, so its shape doesn't follow the config's. Moved keys fail with where they went
  (`_moved_keys`)
- OpenRouter: each request sends a `session_id` (`llm.session_id`: run, conversation and
  model) in `extra_body`, so routing sticks to the provider holding its cache; the provider
  that served it (`llm.provider_of`) is saved on its version (`step_versions.provider`) or
  round (`revision_rounds.provider`, those of its requests, joined)
- Telemetry: `llm.LoggedModel` records every request it sends (ok, error or cancelled) as a
  `telemetry.RequestTelemetry`, through the recorder `OpenRouterModels` is given
  (`Repository.record_request`, a `model_requests` row: `RequestTelemetry.row` names its
  columns). What it was for is a `RequestTag` set with `telemetry.tagged` around the call
  (`pipeline._attempts`; Revise's chat and editor pass): a new kind of model call should tag
  its requests too. A chapter's tag carries its target word count (`RequestTag.words`, the
  `words` column), which `--timings` (`timings.format_timings`) groups by; `request_timings`
  reads only the story conversation's. `model_requests` isn't in `_RUN_TABLES` and has no foreign key, so it
  outlives a deleted run and isn't copied. `make_model_settings` asks for OpenRouter's usage
  accounting, so replies carry their cost
- Prompt placeholders are whitelisted in `prompts.COMMON_PLACEHOLDERS` and validated at startup
- Genres (`domain.Genre`: a uuid `id`, name, context name, background, guidance per prompt)
  are in the
  `genres` and `genre_guidance` tables (`repo.list_genres`/`get_genre`/`save_genre`, which saves
  over the genre with its id, `delete_genre`), edited in the Genres tab; they start empty. Names
  are unique in any case (`COLLATE NOCASE`), but only as a nicety: nothing finds a genre by name.
  Guidance is keyed by prompt name (a step's `prompt_name`; also `editor`, `revise_story`), not
  by step: the middle chapters share one, and Complete adds steps later. The name is the app's
  (UI, exports, Library); the context name is what prompts get as `{genre_name}` and in
  `guidance_block`'s heading: pipeline functions' `genre_name` parameter is it, so pass
  `run.genre_context_name`. A run never reads `genres`: it keeps its own copies,
  `runs.genre_id` (None for runs from before; no foreign key), `genre_name`,
  `genre_context_name` (older runs: their `genre_name`), and `background` and `run_guidance`
  (`genre_guidance`) as edited on the New story form. Genre dropdowns' values are ids (`ui._genre_choices`). ↩ Reuse and ➕ Sequel carry
  the run's copies over as a `ui.StoryGenre` (the `STORY_GENRE` choice), so a story made from
  another gets its genre id and names whatever has become of the genre. The tab has a guidance
  box per `ui._guidance_slots` and keeps guidance for other prompts (`_unused_guidance_note`)
- Refusals aren't retried: `pipeline._attempts` raises `RefusedError` (a `StepFailedError`) on a
  `content_filter` finish (pydantic-ai's `ContentFilterError` when there's no text; a cut-off
  reply is never accepted), or an OpenRouter error that says so (`is_refusal_error`, also fatal
  in `call_with_http_retries`). Notes give the provider's own finish reason
  (`native_finish_reason`, OpenRouter's `native_finish_reason` in `provider_details`)
- The `type: title` (Finalise) step's reply is parsed by `pipeline.parse_finalise` (and written
  by `format_finalise`, for the Edit tab's fields); keep both in sync with `prompts/title.md`
- A story's title (`export.story_title`) is the user's own (`runs.custom_title`, set any time:
  `repo.set_custom_title`), else Finalise's (`runs.title`), else a stand-in from the prompt.
  Finalise never writes `custom_title`; a copy, fork or sequel gets the original's title
  with a mark (`export.marked_title`: `COPY_MARK`, `FORK_MARK`, `SEQUEL_MARK`) as its own
- Each step's outputs are saved as versions (`step_versions`: writer, editor, feedback);
  `pipeline._process_step` writes, edits (chapters, if the run has an editor, one-shot only),
  revises on pending feedback, then promotes the latest version to `steps.output` or, in an
  interactive run, pauses the run as `awaiting_review` with the step in `review`.
  `repo.review_step` puts a done step back in review in place (Review here, and the Write tab's
  `into_review` before a Rewrite, Regenerate or Restore of a done step), keeping its versions
  and the steps after it: a step in `review` pauses the run whatever its mode, and once it's
  accepted the run carries on from where it was. One step is in review at a time.
  `repo.cancel_review` (Cancel review) takes a step out of review, pausing the run: one never
  accepted goes back to `pending` with `rewrite` (`_process_step` would otherwise resume from
  its drafts), one put back in review stays `done`, its text saved again as a `restore` version
  if any came since it was put back (`steps.review_from`, set by `_review`), so the cancelled
  drafts and feedback aren't its latest. Rewrite is `repo.add_feedback` (with the request's
  settings); `repo.regenerate_step` sets a step in review's `rewrite` flag so it's written
  again (Regenerate), switching its model and settings. Step settings
  (`repo.set_step_settings`) sets the model and settings of steps not written yet, or the one
  in review, without writing them (and the run's own, for every step ahead); a new word count
  re-renders a chapter's prompt (`pipeline.reword_prompt`, only while its prompt file still
  renders its snapshot). `repo.fork_run` copies a run, puts a done step in review and clears the
  steps after it (and their versions, the revision rounds, and a Finalise to be redone).
  In a one-shot run, the editor reruns on a chapter whose latest writer version it hasn't
  edited (`_needs_editor`). In review it only proposes, in a round (below): Accept, for a
  chapter of a story with an editor, unless the latest version is the editor's, sets
  `steps.accepting` and starts an editor round on it with the chapter's editor
  (`pipeline.chapter_editor`: `steps.editor_json`, set by Step settings, else the run's, else
  config.yaml's); `revise.accept_if_decided` promotes it once its rounds are decided (after a
  decision, and from the round job's `then`, which carries the run on). An editor round leaves
  each chapter in review it went over an `editor` version, even unchanged, so Accept doesn't
  run it again. A failed round clears `accepting`, unless it failed with an HTTP error the
  Write tab's Retry can repeat as a new round (`revise.retry_round`), keeping it so Retry
  resumes the Accept (other requests and review actions clear it). `StepRecord.pending` is a
  feedback version
  without text yet: the review actions wait while there is one, or a round is open. Editor
  versions with `proposals`/`editor_json` are from before schema 22 (migrated: undecided ones
  became rounds), kept for history.
  Restore (`repo.restore_version`) adds a `restore` version recording the version it
  copies (`restored_from`), and puts the step back on the model that wrote it; so does Cancel
  review for a step that keeps its text over drafts since (unless the step's reasoning
  effort doesn't fit that model: it stays, with a warning). Code that asks
  what led to a step's text (feedback rounds, `_base_version`, the draft time, the editor's
  version) reads `StepRecord.lineage`, where such a restore stands for its origin's lineage. Code that
  asks who wrote its text (the editor's writer family, Restore's model, an export's saw-all)
  reads `StepRecord.text_origin`, which also follows a restore with no origin (Cancel review's)
  back to the version whose text it put back. `StepRecord.text_model` is that version's model
  (else the step's): the Reader's and exports' Model, not `step.model_id`, which is the model
  it's written with next. A `pending` step's saved draft (e.g. a stopped run's) is written again if
  an earlier step changed since it was drafted (`_stale_draft`), rather than resumed
- The Edit tab saves the user's text as a `manual` version (`repo.edit_step`): a done step's
  output (and a title step's finalise) changes at once, a step in review's on Accept.
  Feedback counts only since a step's latest non-feedback version (`_base_version`): a
  revision builds on it (`revision_history`), and `build_history` recalls only the feedback
  since, so a manual edit drops the feedback it replaced
- `build_history` replays a revised step as its accepted output plus a feedback note
  (`FEEDBACK_NOTE`/`FEEDBACK_ACK`), not its drafts
- A sequel's `previous_story` (`PreviousStory`, snapshotted on the run) is appended to
  `{background_context}` as `prompts.previous_story_block`. `build_history` swaps it for
  `previous_story_note` (a note and its last chapter) in the prompts it replays, as
  `step_prompt` does in a step's own prompt, except for steps before the chapters, and the
  chapters with `writer_sees_all` (`sees_full_previous_story`; changeable mid-story,
  `repo.set_writer_sees_all`, for the chapters written after, recorded in
  `PreviousStory.changes`: exports give each chapter's from when it was written,
  `export.chapter_saw_all`); keep the block deterministic
  so the swap finds it, and unchanged for a `PreviousStory` with no `planning` (the outputs of
  `sequel.context_steps`, e.g. the character sketches, put before its chapters).
  `prompts/title.md` has the author's notes give the characters' arcs, not their sketches
- A run's `lore` (`Lore`: a setting's, chosen by id, read by `lore.load_setting` when the run
  starts: its folder's markdown (`load_lore`, relative to `Workspace.config_dir`, with its
  glossary parsed if it names one), its `canon` (`CANON_FILE`), then each included
  `SettingAddition` (`ADDED_FOLDER`): as the Lore tab ticks them, or the New story form's
  `lore_stories` chose (`with_chosen`), recorded as `Lore.additions` and `left_out` for
  Reuse (`reused_stories`); stored in `run_lore`, with `setting_id` and
  `adds_to_setting`, which `get_run` reads and `list_runs` doesn't) follows the background in
  `{background_context}` as `prompts.lore_block`, swapped for `lore_note` like a previous
  story (`pipeline._swaps`) for every step from the first chapter on (`sees_full_lore`), but
  the `LORE_KINDS` steps after the chapters, which judge what the story added to it. The
  `type: lore` step (the lore brief) is planned only for a run with lore. `editor_message` puts
  the glossary entries for the terms a chapter uses (`lore.terms_in`, matching as aporopia's
  glossary hook does) before the chapter; keep `prompts/editor.md`'s mention of them in sync
- Settings (`domain.Setting`, the `lore_settings` table, the Lore tab) replace config.yaml's
  old `lore` list (refused, saying so). A setting's additions (`repo.setting_additions`) are
  read live from its runs' done `setting_lore` steps (`type: setting_lore`, after the chapters,
  planned only for a run whose lore has a `setting_id`), so edits to one count; `_copy_run`
  sets a copy's `adds_to_setting` off. The Lore tab's Add story (`attach_story`) sets a
  finished run without lore in one (`repo.attach_to_setting`, its `Lore.attached` set, so
  the Summary says only the lore steps read it) and plans and runs its `setting_lore` step
  through `plan_completion`. `load_setting(..., allow_empty=True)` admits only a setting
  with no folder, canon or additions; `with_attached_lore` puts the full lore on the first
  lore step, or `NO_SETTING_LORE_YET` on `setting_lore` alone. The appended `setting_lore` is
  marked `steps.review_required` (`repo.set_review_required`), so `_process_step` pauses it
  in review whatever the run's mode (even after Cancel review + Continue). The Lore tab's
  review (`repo.pending_setting_lore`, `setting_review.review_lore`/`decide_review`,
  `ui._accept_lore_review`) curates entries, resolves contradictions, and may revise earlier
  additions; `repo.accept_setting_lore` is the atomic guard (open rounds, pending revisions,
  stale drafts/additions, idle runs) and saves new manual versions. The Write tab refuses to
  accept a `review_required` `setting_lore` directly; deleting its setting
  (`repo.delete_setting`) clears the mark for its stories. Both lore steps' prompts, and
  `prompts/lore_brief.md` (the plan's, before any chapter: `ui._contradictions`), end with a
  bold **Contradictions** section that `lore.contradictions` parses for the Write tab's
  Contradictions with the lore accordion and its button (`use_contradictions`), and
  `setting_review` parses for the Lore tab's review: keep them in sync
- The `type: story_lore` step (after the chapters; kind `story_lore`, `pipeline.story_lore`)
  records what the chapters established about the world. `ui._sequel_background` puts it in a
  sequel's background under `prompts.STORY_LORE_HEADING`, and `prompts/story_lore.md` has the
  sequel's own carry it forward (keep the two in sync), so it's cumulative across a series.
  `revise.stale_after_chapters` flags it, like Finalise, when chapters change after it
- The editor (`editor.py`) replies with find/replace edits; its output validator rejects edits
  that don't match exactly once or overlap. Keep `prompts/editor.md`'s instructions on edits, and
  its mention of the author's note (`NOTE_HEADING`, an editor round's `request`), in sync with it
- Editor styles (`EditorSettings.style`, `config.EDITOR_STYLES`): `standard` is
  `prompts/editor.md`; `deslop` is `prompts/editor_deslop.md` (`pipeline.editor_prompt`; both
  take the `editor` genre guidance), run by `editor.run_editor` as `deslop_editor_agent`:
  `editor_message` puts deslop's scan (`deslop.report`, under `SCAN_HEADING`, not for a redo)
  after the chapter, and its validator sends the edits' `deslop.regressions` back once
  (`DeslopCheck.rechecked`; the chapter scanned once, `DeslopCheck.scanned`). The scans are
  CPU-bound: async callers run `editor_message` and the regressions with `asyncio.to_thread`.
  The writer's family is the text's author's (`StepRecord.text_model`), not the step's model. Keep `prompts/editor_deslop.md`'s mentions of the report, its
  metric names and the edits rules in sync with them. `deslop_vendor/` is deslop's scanner
  copied as upstream has it (excluded from ruff and ty; `slop_scan.pyi` types what
  `deslop.py` uses; its README has the commit): use it only through `deslop.py`. An editor
  round's `editor_style` (None: each chapter's editor's own) restyles its editors
  (`pipeline.editor_in_style`); a redo or reopened round keeps it
- Reworking a story with edits (`revise.py`) works in rounds (`revision_rounds`/`revision_edits`),
  the one store for proposed edits, on a run finished or paused (`REVISABLE_STATUSES`: also
  `awaiting_review`, `cancelled`, `interrupted`, `failed`), while no job runs for it: a Suggest
  edits (chat) reply or an editor pass proposes edits, and `apply_decisions` applies the ticked
  ones as step versions. A round stores the steps it may edit (`targets`: an editor pass's
  chapters; None, from older rounds, means every chapter), which may include the step in review
  (`_editable`): its edits apply to its latest version (`StepRecord.latest_text`), which
  `apply_round`/`restore_steps` don't make its output (`_set_done_output`): Accept does. Chat
  edits name their step by label (`PartEdit.part`), and each user turn starts with
  `targets_note`; a chat reply's `titles` (`TitleEdit`) propose chapter titles, stored as
  title edits (`StepEdit.title`: `find` the title replaced, '' if untitled), checked and
  applied with prose edits by `check_step_edits`/`apply_step_edits` (and `apply_round`'s
  `titles`). Every title change is a version (backfill's `set_chapter_title` fills in the
  untitled ones), so `restore_before_round` restores titles by `title_as_of`. A retitle (a
  round's, or the Edit tab's title-only save) is a version with the same text: staleness
  checks (`changed_since_draft`, `stale_after_chapters`) read `StepRecord.text_changes`,
  which leaves those out. `chat_history` labels replayed turns with chapters' titles as
  they were then (`record_as_of`). `story_context` shows the step in review only to a
  round that may edit it.
  Mid-run, edits to the plan shape the chapters still to come; review (and Continue) waits
  while a round is open, and `changed_since_draft` flags a step (in review, or done in the
  Steps tab) drafted before an earlier step's accepted text changed. Rounds run via
  `JobManager.submit_revision`, which leaves the run's status alone (its `then` runs after,
  with the job gone; `JobManager.wait` follows a job it starts). Keep `prompts/revise_story.md`
  in sync with `revise_agent`'s validator. Edits sent back to redo (Ask again; status `redo`,
  with the author's `comment`) are asked for again by `start_redo`, of whoever proposed them,
  with the round's settings: a chat round whose request (`redo_request`) quotes them, limited
  to their parts, or an editor round (`redo_of`) asking each chapter's editor for its own.
  `reopen_round` offers a decided round's unapplied edits as a new round (with its targets);
  `restore_before_round` puts steps finished by a round's `applied_at` back to their text from
  before it (as `restore` versions), or refuses if `text_as_of` finds any step's text from then
  lost. `applied_at` is set only when a round applied something.
  `apply_round`/`restore_steps` first save a step's output as a version if it has none, so
  pre-version text is never lost. `revise.copy_story` copies the run (`repo.copy_run`, every table
  in `db._RUN_TABLES`: add a new per-run table there) and marks its title (Copy);
  `apply_to_copy` applies the ticked edits to such a copy
- The Write tab's edit cards come from `@gr.render` on `proposal_key`; `render` only changes
  that key when a different round awaits a decision, so the timer doesn't reset the ticks.
  Likewise `work_focus` ("run:step in review"): its change chooses the steps (`reset_work`)
  and fills the request's boxes afresh, so the timer doesn't reset the user's choices
- Schema changes: bump `db.SCHEMA_VERSION`, add a `_MIGRATIONS` entry, and update `_SCHEMA`
  to match (a test compares migrated vs fresh). An existing database is backed up beside it before an
  upgrade (`db.backup_path`). A new table goes in its migration too
  (`CREATE TABLE IF NOT EXISTS`, as first added): `_SCHEMA` runs after the migrations
- UI (`ui.py`, Gradio): `render` returns values positionally for `view_outputs`, and tests
  call handlers by function name via `handler(app, name)` and read renders by name (`VIEW` in
  tests/test_ui.py); keep all three in step when editing. Tabs: New story, Workspace (every
  run: `render`; its Write tab is the one place to review and rework steps: `send_work` with
  an action, Suggest edits, Editor, Rewrite or Regenerate, chosen as a kind (`WORK_KINDS`)
  and its switch: `_work_action`, held in the `work_action` State), Genres, Lore (settings),
  Library (published runs, `runs.published_at`). Genre and setting choices are read afresh on
  load (`load_genres`, `load_settings`) and after their tab saves or deletes one
- The Library tab's reader (`reader.py`) is one `gr.HTML`: `page_html` builds a page from its
  location (`library`, `genre/<key>`, `story/<id>`, `story/<id>/<n>`), and `reader.js` (its `js_on_load`)
  swaps pages by calling `reader_page`, a server function, with a link's `data-nav`. A
  sequel finds the story before it by `PreviousStory.run_id` (or a published copy of it). The
  index lists only genres with published stories (`shelves`: a `Shelf` per genre, keyed by
  `runs.genre_id`, named as the catalogue now names it; a run whose genre isn't in the catalogue
  (from before genre ids, or deleted) goes with the catalogue genre of its name, else
  `name:<name>`), and a genre's page its stories. The
  published site (`write_markdown`) does the same: `genres/<slug>/index.md` per genre, stories'
  folders where they were, nested under their genre in the nav
- Publishing (`publish.py`: `just publish`/`--publish` and the Library's Publish button, both
  `publish_library`) writes the published stories as markdown to a temp folder, builds them with
  MkDocs Material and deploys with wrangler to Cloudflare Pages (`config.publish`), behind
  `pages_middleware.js`'s Basic Auth (`LIBRARY_CREDENTIALS`, refused if unset), then checks the
  live site answers 401 (a 2xx fails it; anything else only warns). Raw HTML in a story is shown as text (`no_raw_html`, a Markdown
  extension, as the reader's markdown-it does). Its pages reuse the reader's `story_params`/`chapter_params`, so keep
  them in step with the Library's. The site is styled after the app (`site_css`): its Gradio theme's
  variables (dark mode's moved onto Material's slate scheme), then `shared.css` (the type scale
  and serif, which `ui.CSS` puts before `style.css`), then `site.css`, which sets Material's
  variables and the pages' classes (`library-meta`, `library-chapter`, …) from them, as
  `style.css`'s `.reader` rules do: keep the two in step

## Quality Gates (Mandatory)

Run before committing:

```bash
prek run --all-files  # typecheck, lint, format
uv run pytest
```

Or individually: `uv run ty check`, `uv run ruff check`, `uv run ruff format --check`.
Auto-fix: `uv run ruff format && uv run ruff check --fix`.

## Conventions

- Line length 100; multi-line docstrings use D213 (summary on second line)
- Type checking is ty (warnings fail too) plus ruff's `ANN` rules, since ty doesn't report a
  parameter with no type. Where no hint can say it, write `# ty: ignore[rule] -- reason`
- pydantic models subclass `longform_writer.typed.CheckedModel`, which is strict to the type
  checker only, so a wrong constructor argument is caught
- Use `TYPE_CHECKING` blocks to avoid circular imports
- Conventional commits: feat, fix, docs, chore, test, refactor, perf, style
- Tests: `test_<specific_behavior>`, grouped in classes where useful
- Version lives in pyproject.toml only
- Add dependencies with `uv add` (`uv add --group dev` for dev tools)

## GitHub Actions lockfile

`.github/workflows/actions.lock` pins every action the workflows use, including the actions those actions use, to an exact commit. After adding a workflow or changing any `uses:` line, run `gh actions-lock --no-interactive` and commit the lockfile with the workflow change, or the "Verify lockfile" check fails. Install the extension with `gh extension install github/gh-actions-lock --pin v0.4.1`. Never edit the lockfile by hand. Dependabot updates it in its own PRs.

## Opening pull requests

When you open a pull request, ask the user whether it needs a review. If they say yes:

1. Mark the PR ready for review, since the review bot skips drafts.
2. Request a review from `anentropic-reviewbot`. Claude then posts inline comments and a summary on the PR.
3. Watch the PR and address the review comments and any CI failures as they come in, until CI is green and no blocking comments are left open.

To get another review after pushing fixes, request one from `anentropic-reviewbot` again.
