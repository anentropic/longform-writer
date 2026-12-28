# longform-writer

A local web app for long-form creative writing with LLMs. It follows the multi-step method of [EQ-Bench's longform writing benchmark](https://eqbench.com/creative_writing_longform.html) (or the [GitHub repo](https://github.com/EQ-bench/longform-writing-bench)), without the judging. The model plans the story, critiques its own plan for "LLM-isms", revises it, builds out the characters, and then writes the story one chapter at a time. Every step happens in one growing conversation.

Built on Pydantic AI, Gradio, YAML config and SQLite. Uses OpenRouter as the API for LLMs.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
uv tool install prek   # pre-commit runner, installed globally as in CI
prek install           # git hooks
cp .env.example .env   # then set OPENROUTER_API_KEY
```

## Usage

```bash
uv run longform-writer                  # serves http://127.0.0.1:7860
uv run longform-writer --port 8000 --config path/to/config.yaml
uv run longform-writer --db path/to/other.db   # a different database than config.yaml's
uv run longform-writer --timings   # average request times by step type, model and reasoning (chapters also by word count)
```

Or with [just](https://just.systems): `just serve`, `just open` (also opens the browser), `just runs` (list runs from the DB), `just check` (quality gates). Run `just` to see all recipes.

- **New story** tab:
  - Pick a **Planner model** (the planning steps) and a **Writer model** (the chapters, Finalise and the lore steps after them). Below them, set the **Words per chapter** (a target written into the prompts, not enforced) and **Max tokens per response** (0 for no limit but the model's own).
  - Optionally override the model for individual steps.
  - Pick a genre (add your own in the **Genres** tab) and enter your story prompt.
  - Optionally add **Background context**, such as a world, a setting, or an earlier story. It goes into the brainstorm prompt, before the story prompt. It's pre-filled with the genre's.
  - Optionally pick a **Setting** (add your own in the **Lore** tab): a world with more lore than fits in the background, which grows as you write stories in it. See [Lore](#lore).
  - Edit the genre guidance for each step in the boxes on the right. They're pre-filled from the genre, and the edited guidance is what the run uses and saves. Switching genre swaps in the new genre's background and guidance, except where you've written your own.
  - Under *Editor*, tick **Edit each chapter** to have an editor model fix each chapter after it's written (see [The chapter editor](#the-chapter-editor)). The editor model, reasoning, max tokens per reply and **Editor style** (`standard` or `deslop`: see [The deslop editor](#the-deslop-editor)) default to `editor.model`, `editor.reasoning`, `editor.max_tokens` and `editor.style` in `config.yaml`. The editor's max tokens is its own: the story's doesn't apply to it.
  - Set the number of **Chapters**.
  - Under *Advanced*, you can set the temperature and min_p. Left empty or 0 (the default), each model uses its own from `config.yaml`, else its provider's default.
  - Choose the **Mode**: *One-shot* (the default) runs every step unattended. *Interactive* pauses after every step for your review (see [Interactive mode](#interactive-mode)).
- **Workspace** tab: browse runs and watch progress live. Choosing a run shows, at the top, what's for the whole story: its **Title**, download it as story `.md`, planning `.md`, or a `.zip` bundle with `metadata.json`, tick **Published**, **Backfill titles** for any written chapters still untitled, **Copy** it, or **Delete** it. Below are its tabs: **Write** (carrying on, reviewing and reworking steps, and their settings: see [The Write tab](#the-write-tab)), then the story (with chapter links beside it that stay in view as you scroll), the planning (a tab per planning step), the steps, summary, revisions and Edit. Click **↩ Reuse** on a row to copy that run's planner and writer models, genre, background, prompt, settings, mode, editor and per-step models back into the New story form, where you can edit them and generate again. Once a story has a synopsis and author's notes (from the Finalise step), click **➕ Sequel** to do the same, but with those two as the background context and an empty story prompt for you to fill in. See [Sequels](#sequels). Tick **Published** to put a story in the Library (its title is marked 📖 in the list). A story with no title yet is listed by the start of its id, as its header shows it.

Chapters can have optional titles. Each chapter prompt asks the writer for a short title on its first line (`Title: <chapter title>`), then the prose; the title is kept as metadata apart from the prose, so edits and revisions see only the chapter's text. Titled chapters display as `Chapter Three - <title>` (with untitled chapters staying `Chapter 3`) in the Workspace, the Library, the published site and the downloads. **Backfill titles** asks each written, still untitled chapter's model for one title (from `prompts/chapter_title.md`); existing titles and prose are left alone, and each answer is saved as soon as it arrives without making a new version. Custom chapter prompts and replies without a title line simply leave the chapter untitled. For stories that rotate point of view between chapters, the prompts ask for the viewpoint character's name in the title. You can add, change or remove a chapter's title in the **Edit** tab.

A story goes by your own title if you give it one: type it in **Title** and **Save title** (or press Enter), at any time, even while it's being written. It's kept apart from the title Finalise writes, which the story goes by only while it has none of yours: Finalise (or regenerating it) never replaces yours. Clear the box and save to go back to Finalise's. Your title is what the list, the header, the downloads, the Library and a sequel use. A story made from another starts with the other's title (yours, else Finalise's) and a mark as its own: "*Original title* (copy)" (**Copy**, or Apply ticked to a copy), "(fork)" (Fork) or "(sequel)" (Sequel). Change or clear it like any other; a sequel goes by its own Finalise title only once you clear it.
- **Genres** and **Lore** tabs: the genres and settings the New story form offers. See [Genres](#genres) and [Lore](#lore).
- **Library** tab: read the published stories, and **Publish** them to a password protected website. See [The Library](#the-library).

Runs execute in the background, and each step is saved to SQLite (`data/longform.db`) as it completes. When a new version of the app changes the database's layout, it first saves a copy of the database as it was, beside it (e.g. `data/longform.v15.bak.db`, for layout version 15): an older version of the app won't open the upgraded one, so copy that back to return to it. Closing the browser tab doesn't stop a run; **Stop** (on the Write tab, while something's being written) does. If a run fails, is stopped, or the server stops mid-run (the run then shows as *interrupted*), you can **Continue** it, from the first unfinished step.

**Continue** also brings older runs up to the current pipeline. If you've added steps to the end of the pipeline since a run was created, Continue adds them to the run and runs them, with the story so far as context. A Finalise step written before synopses and author's notes existed is also redone. The button names what it will add, e.g. *Continue (+ Finalise)*. Added steps use the run's own settings, genre guidance and background. Only steps after the run's last one can be added: a step inserted earlier in the pipeline can't be fitted into a conversation that has already moved past it.

### Sequels

**➕ Sequel** fills the New story form from a finished story: the author's notes and synopsis become the background context, and the story itself, all its chapters as they are now, becomes the new story's *previous story*, along with the outputs of the steps named in `sequel.context_steps` (by default its character sketches, as accepted). A note under the background says so; **Not a sequel** drops the previous story and keeps the background.

The sketches come from the planning, before the chapters were written, so they're labelled as such. What happened to the characters after that is in the author's notes: `prompts/title.md` asks Finalise for each main character's arc (where they started, what changed them, where they stand at the end) rather than repeating their sketch, and for a full description of anyone important who first appeared in the chapters. If you take `characters` out of `sequel.context_steps`, change that instruction too, or the sequel loses the sketches.

Background context goes into the brainstorm prompt, and every step replays the conversation, so it reaches every step. A whole story is much bigger (a 16-chapter story is about 27K tokens), so a sequel handles it differently:

- The steps before the chapters (brainstorm to characters, on the planner model) read the previous story in full, after its character sketches, to plan what comes next. The sketches add about 2–4K tokens to each.
- The chapters and Finalise see the author's notes and synopsis as usual, plus a note that the planning had the full text, and the previous story's last chapter for continuity. The plan and characters carry the rest.
- Tick **Writer sees the full previous story** to have every chapter re-read it too. That adds about the story's size to every chapter's input (over 400K tokens for 16 chapters, though it caches well), and the writer may echo its prose. It can be worth it for a short previous story or close stylistic continuity. You can change it later, while the story's paused, in **Step settings** on the Write tab: it applies to the chapters written from then on, and to the chapter in review's **Rewrite** and **Regenerate**. Each change is recorded, so the Summary tab and `metadata.json` say which chapters saw it in full.

A sequel of a sequel gets only its immediate predecessor in full: earlier stories carry over through the author's notes, which Finalise writes with the whole series in mind. The Summary tab says what the steps saw, and **↩ Reuse** on a sequel keeps its previous story.

#### Story lore

**Story lore** (`prompts/story_lore.md`, after Finalise) gathers what the chapters established about the story's world: places, peoples, customs, institutions, history, names and coined terms, and what the plot changed, each with the chapters it comes from. It also lists anything that contradicts the setting's lore or the earlier stories, and the questions about the world the story left open. The characters' arcs stay in the author's notes. It's written by the writer model (like Setting lore; set a step's `model` in config.yaml, or choose one in the step's settings, for another), and reads the whole story, so it costs about the story's size in input tokens: mostly cached, unless the story has lore, which it reads in full where the chapters saw a note, so its input after the planning steps isn't cached.

**➕ Sequel** adds it to the sequel's background, under *Story lore*, so every step of the sequel sees it, the chapters included. The sequel's own Story lore step then carries it forward: it keeps every entry, updates the ones the sequel changed, and adds the sequel's own, each marked with the story it came from. So the record is cumulative: the third story in a series gets what the first established, though it reads only the second in full. You can edit it in the background like the rest, and download it with the planning `.md`.

An older story gets it from **Continue (+ Story lore)**. If edits change the chapters of a finished story, the Write tab suggests regenerating it, as it does Finalise.

### Lore

A **setting** is a world your stories share, with more worldbuilding than fits in a page of background. Settings live in the database, and the **Lore** tab is where you add, edit and delete them: they're listed at the top; click one to edit it below, click **New setting** for a blank form, or **Copy as new** to start a new setting from the one you're editing, then **Save setting**. A setting has:

- a **Name**, unique whatever its case;
- its canon: a **Folder** of markdown (every `.md` under it, but hidden ones; a relative path is from `config.yaml`'s folder), and its **Glossary** within the folder (below), or **Canon** written in the tab, or both;
- what its stories added to it (below).

The New story form's **Setting** dropdown (shown once there's a setting) offers each, and **None** (the default). Below it, once the setting's stories have added to it, **What its stories added, read by this one** lists them, ticked as the Lore tab ticks them: untick one to leave it out of this story only, or tick one the Lore tab leaves out. A note under it says what the setting's lore holds (with the stories ticked) and roughly how many tokens it comes to, and whether its glossary is there. A story in a setting needs a `type: lore` step in the pipeline (the shipped one has it): without one it's refused, since the chapters would get neither the lore nor a brief.

Settings used to be config.yaml's `lore` list, which it no longer takes: add each entry in the Lore tab, with the same name, folder and glossary. Stories written before keep their lore, and **↩ Reuse** finds their setting by name.

#### What stories add to a setting

The last step of a story in a setting, **Setting lore** (`prompts/setting_lore.md`), writes what the story added to the setting's canon: only what's new, in the lore's own terms, with how settled it is and the chapters it comes from, but not the story's plot or its characters' arcs. Every story started in the setting after that reads it, with the rest of its lore, so the setting's canon grows with each story. It's read from the story as it is now, so editing or regenerating the step changes what later stories get. The Lore tab lists each story's addition under **Added by its stories**: untick one to keep it from new stories (each tick is saved as you click it). That's the default: the New story form can choose otherwise for one story (above). **↩ Reuse** and **➕ Sequel** tick what the story read, and what's been added since as the Lore tab has it (the story's own addition, for a sequel). A copy of a finished story starts unticked, since its original adds the same; so does a fork from its Setting lore step. A copy or fork that writes its own Setting lore is ticked if its original is.

A story finished without a setting (or older lore) can be added to one with **Add a story to it**, even an empty setting with no folder, canon or earlier additions yet: it's given the setting's lore as it is then, read only by the steps it runs from then on, and its Setting lore step pauses for review in the Lore tab, even in a one-shot story (a Story lore step, if the story has none yet, is written without pausing). An empty setting's first added story gathers the whole initial canon. The draft doesn't become an addition until you accept it in the Lore tab (the Write tab's Accept refuses it): keep or untick each entry and edit its wording; the original draft stays in the step's version history. Any **Contradictions** with the setting's existing lore or earlier additions are shown with the draft: settle each by keeping the existing canon, adding the story's account, writing a custom resolution, or leaving it unresolved. Resolving a contradiction for or against an earlier story addition can revise that addition's complete text, saved as a new version of its Setting lore step (never its chapters); future stories read the revised accepted additions, while existing stories keep the lore snapshots they were written with. Conflicts with a folder's lore or hand-written canon can only be settled by editing those outside the review. A story already in a setting can't be moved to another, since its Setting lore was written from that one's lore, and one with lore from config.yaml's old list can't be added, since its planning steps replay that lore. The Contradictions a lore step lists aren't read with the lore (nor carried into a sequel's background): they're yours to settle (below).

This is separate from a series' [story lore](#story-lore): the setting's additions are for every story in the world, set anywhere and at any time, while a sequel's story lore carries its series' own continuity.

#### Contradictions

Both lore steps end with the **Contradictions** they found between the chapters and the lore. When there are any, the Write tab of a finished story shows **Contradictions with the lore**, listing them. Its **Fill in a request to fix them** fills in a Suggest edits request on every chapter, listing them, on the story's writer model unless you choose another: nothing runs until you edit it and Send. You then apply or reject the edits proposed as in any round, and regenerate the lore steps afterwards if you like: the list hides once the chapters change, until they're written again.

The **Lore brief** finds them earlier, in the plan, before any chapter is written. While the story's paused before its chapters (with the brief in review in an interactive story, say), the Write tab shows the brief's in the same place, and the button fills in the request for the plan's steps (the editor's context steps before the brief, else every planning step before it), on the planner model. Once the plan's edits are applied the list hides: **Regenerate** the brief to have it work from the plan as fixed. In a one-shot story nothing stops: the chapters follow the brief's resolutions.

The planning steps read the lore in full, after the background context, as a sequel's read its previous story. The last of them, **Lore brief** (`prompts/lore_brief.md`, after Characters), writes the story's own reference from it: what the lore says about everything the plan touches, how settled each thing is, the questions the lore leaves open that the story mustn't answer, which terms are the author's and not the characters', and the names. It ends with the **Contradictions** it found between the final plan or the characters and the lore, and how the story keeps to the lore instead: the chapters follow the brief where it and the plan differ. From then on the chapters and Finalise see a note in place of the lore, and work from the brief (Story lore and Setting lore read the lore in full again, to judge what the story added to it and where it contradicts it), which they replay like any planning step: you can review it, and Suggest edits to it, like the plan. Keep a short summary of the setting (a primer) in the background context: every step sees that.

The lore is read when the story starts, and kept with it, so editing the setting or its folder later doesn't change the story; **↩ Reuse** and **➕ Sequel** choose the same setting, read again when the new story starts (None, with a warning, if it's been deleted). Every planning step replays the lore, so each costs its size in input tokens (a 200K-token corpus is about 1.2M tokens over the six planning steps, most of them cached): use a planner whose context holds it with room to spare. Story lore and Setting lore, on the writer, each replay it too, with the whole story, so the writer's context needs room for both: as the chapters saw a note in its place, little of that is cached, so each costs about the lore and the story in input tokens.

If the lore has a glossary (the setting's **Glossary**, the path within the folder: `### Term` entries, each optionally followed by an `*Also: alias; alias.*` line, aliases separated by semicolons), the chapter editor gets the entries for the terms each chapter uses, by name or alias, along with the lore brief. `prompts/editor.md` asks it to fix the lore's terms misused or superseded, things the brief marks as rumour or unresolved stated as fact or answered, and author-only terms in the narration.

The Summary tab and `metadata.json` say which folder was read, and which files.

### The Library

The **Library** tab is for reading. It lists the genres that have published stories, by name, each with how many stories it has and its latest titles. Click a genre to see its published stories, most recently written first, each with when it was written (a copy, when its original was) and last updated, its title and teaser. A genre goes by its name in the Genres tab, so renaming it renames its shelf; a story whose genre isn't in the Genres tab (from before genres had ids, or deleted) goes with the genre of its name. Tick **Published** on a story in the Workspace to add it (once it has a chapter); untick it to take it out. A copy or a fork starts unpublished.

Click a story to open its cover: the title and teaser, how it was generated (genre, models, editor, length, temperature and min_p, mode, and when it was written and published, with the story prompt folded away), its chapters, and any published sequels. A sequel's cover links back to the story it follows. A chapter page has the story's title, the chapter, how it was generated (its model, length, temperature and min_p, and the editor or revisions that changed it), and links to the previous and next chapters and back to the cover. **← Library** at the top of every page goes back to the genres, and the genre's name beside it (also above a story's title) back to its stories.

The Library shows each story as it is now, so edits and revisions show up as soon as they're saved. Leaving the tab keeps your place.

#### Publishing the Library

**Publish**, at the top of the Library tab, or `just publish` (`longform-writer --publish`), puts the published stories online as a static site on Cloudflare Pages, behind a password. Each story is written out as markdown in a temporary folder (the genres, a page per genre, and per story a cover page and a page per chapter, with the same details as the Library's), built into a site with MkDocs Material, and deployed with wrangler, replacing what was there. The site is `https://<project>.pages.dev`, where `project` is `publish.project` in `config.yaml` (created on first publish). It shows the stories as they were when published: publish again after changes. The site is styled as the app is: in its `ui.theme` (its colours and fonts, light and dark), with the app's type sizes and the Library tab's serif for the stories' own words.

It needs [Node.js](https://nodejs.org) (for `npx wrangler`) and, in `.env`:

- `CLOUDFLARE_API_TOKEN`: an API token with the *Account > Cloudflare Pages > Edit* permission;
- `CLOUDFLARE_ACCOUNT_ID`: your Cloudflare account's id;
- `LIBRARY_CREDENTIALS`: who may read it, as `user:password` pairs separated by commas (no commas in passwords).

Every page asks for one of those logins (HTTP Basic Auth, by a Pages Function). Publishing refuses to start without `LIBRARY_CREDENTIALS`, sets them on the project before each deploy, and afterwards checks that the live site asks a reader for them (HTTP 401). It fails loudly if the site serves a page without them, and warns you to check by hand if the check gets no clear answer (e.g. a new site's address isn't reachable yet).

## How generation works

Each step sends one prompt as the next user turn, and the full conversation so far is replayed every time. There is no system prompt. The default pipeline is:

| Step | Prompt file | Purpose |
|---|---|---|
| Brainstorm | `brainstorm.md` | Genre, background context, story prompt, then brainstorming and reflection |
| Plan | `plan.md` | Intention and chapter plan |
| Critique | `critique.md` | How a human would approach it; LLM tropes to avoid |
| Final plan | `final_plan.md` | Revised intention and chapter plan |
| Characters | `characters.md` | Character profiles |
| Lore brief | `lore_brief.md` | What the story needs from the setting's lore (only for a story in a [setting](#lore)) |
| Chapters | `chapter_first.md`, `chapter.md`, `chapter_last.md` | One turn per chapter |
| Finalise | `title.md` | A title, a tweet-length teaser, a synopsis, and author's notes summarising the inputs and planning decisions |
| Story lore | `story_lore.md` | What the chapters established about the world, carried forward to a sequel (see [Story lore](#story-lore)) |
| Setting lore | `setting_lore.md` | What the story adds to its setting's canon, reviewed before it becomes an addition (only for a story in a [setting](#what-stories-add-to-a-setting)) |

When a run is created, its prompts, models and settings are rendered and stored with it. Editing the config later doesn't change existing runs, except for the steps that **Continue** adds.

Responses are cleaned of inline `<think>` / `<reasoning>` blocks. A step is retried (up to `retries.content` times) when the response:

- is shorter than `min_response_chars` (its retry reason quotes the start of it, so a refusal or a question back shows as one),
- was cut off by `max_tokens` (or the model's own output limit), or
- contains no text at all because the model used the whole budget on reasoning.

Each failed attempt's reason and token usage are recorded and shown in the Workspace's steps table, along with how many input tokens the provider served from its prompt cache, and which providers OpenRouter routed the step's requests to (for example Google or Google AI Studio), failed attempts' included. They're listed by session: the writer's on each model, and the editor's (see [`config.yaml`](#configyaml) on caching). A failed attempt's note says where it went too. The Revisions tab and `metadata.json` give each version's providers (every attempt's), and `metadata.json` each Revise round's.

Every request to a model is also saved, as a row of the database's `model_requests` table, whether it succeeded, failed or was stopped: what it was for (the run, its conversation, the step or Revise round, and the attempt), the settings sent, how many messages and characters went in, when it started and how long it took, and what came back. That's the model and provider that served it, OpenRouter's generation id, the finish reason (and the provider's own), the service tier, the input, output, cached, cache-write and reasoning tokens, its cost in OpenRouter credits, and the whole reply, reasoning included. A failed request keeps its error and HTTP status. None of it is shown in the app yet. It's there to query (`just costs` sums it per run), and it's kept when a run is deleted, and isn't copied with one.

Transient HTTP errors are retried with exponential backoff. 400, 401, 402, 403 and 404 errors fail immediately.

A refusal isn't retried: when the provider's safety filter declines a step (OpenRouter's `content_filter` finish, which Anthropic models such as Claude Fable report as `refusal`), or OpenRouter's error says the request was refused or flagged, the step fails at once, since asking the same thing again is likely to be refused again. Its note in the steps table says it was refused, with the provider's own finish reason and the start of any text written before it stopped. That text is never taken as the step's, however long it is. Rework what leads up to the step (the plan, or **Rewrite** with guidance), or write it on another model (**Step settings**, or **Regenerate** with another model), then **Continue**. A failed attempt's note names the provider's own finish reason (e.g. `end_turn`) whenever it gives one, and so does each reply's line in the log. A Suggest edits round that's refused fails with the same note; an Editor request skips a chapter whose editor is refused, keeping the others' edits.

Every output a step goes through is kept as a version: the writer's, the editor's, and each revision you ask for. The latest one is the step's output, which later steps replay and the downloads use. The **Revisions** tab shows every step with more than one version, and `metadata.json` in the bundle has them all.

### Interactive mode

An interactive run pauses after every step, including each chapter, for your review on the Write tab (below): accept it as it is, or rework it first.

### The Write tab

The Write tab is where you carry a story on and rework it: the step in review in an interactive run, and any step already written, in a story paused or finished. It works the same whatever state the story is in.

Its conversation shows what you're working on. With a step in review, it shows how the step got there (its versions, and the requests made since its first draft, in order) with everything before its current version folded into collapsed blocks, titled as in **Restore version** (for example *v2 · Revision on feedback*), that you can click open. What you asked for stays in view. With no step in review, it shows every Suggest edits and Editor request. When a new reply arrives, the chat scrolls to its start.

Below it, a request: the **Steps** it works on, a **Message**, an **Action**, and the model and settings to send it with. Then **Send**. There are two actions, each with a switch, so four requests in all. **Suggest edits** proposes edits for you to decide on: with the switch **Suggest edits with the editor's instructions**, it's the Editor. **Rewrite** writes one step again whole: with its switch **Rewrite from the current text** off, it's Regenerate. The switch of the action not chosen is greyed out, and so is the Message for Regenerate, which doesn't use it (anything in it is kept for later). The four requests are:

- **Suggest edits**: a chat model reads the plan and the story written so far, and replies to your message with targeted edits to the steps chosen, for you to apply or reject, or just answers if you asked a question. Only what changes is written, so it costs far fewer output tokens than a rewrite. Use it for the step in review too: "make her hesitate before she answers" doesn't need the whole chapter written again. It can also propose a new title for a chapter it may edit (ask for one, e.g. "suggest a better title for chapter 3", or it may offer one when its edits make a title wrong): the title shows as a card like an edit, marked **New title**, with the old and new titles side by side, and applying it retitles the chapter (as a new version, so **Restore to before this round** puts the old title back).
- **Editor** (Suggest edits, with the editor's instructions): each chapter chosen goes to its editor (see [The chapter editor](#the-chapter-editor)), which proposes small fixes for you to apply or reject. Your message, if you write one, is a note on what to look for ("the dialogue is too on the nose"). **Editor style** beside the switch chooses its instructions for this request: **(default)** is each chapter's editor's own, `standard` is `prompts/editor.md`, and `deslop` is [the deslop editor](#the-deslop-editor). Sending its edits back with **Ask again**, or reopening them, keeps the request's style.
- **Rewrite** (from the current text): the step's writer revises it on your message and replies with the whole step, carrying on the story's own conversation. Send more to keep refining it.
- **Regenerate** (Rewrite, not from the current text): write the step again from scratch, from its prompt and the earlier steps as they are now. Your message isn't used. The earlier drafts stay in the chat, and the feedback given on them is dropped.

**Steps** starts as the step in review, if there is one, else a finished story's chapters, or an unfinished story's plan (the steps in `editor.context_steps`). Choose others as you like: Suggest edits may edit any written step but Finalise, the Editor goes over chapters, and Rewrite and Regenerate write one step at a time (Finalise included). Rewriting or regenerating a step that's done puts it back in review where it is, keeping the steps after it, as **Review here** does (below). Only one step is in review at a time.

**Model, Reasoning, Max tokens, Temperature, min_p** are this request's own. They fill in with what the action starts from when you choose it, or the steps: for Suggest edits, the writer's model (the planner's while the story's being written), the model's own reasoning, the story's max tokens, at least 32,000, or no limit if the story has none, and the story's temperature and min_p; for Editor, the first chapter's editor's; for Rewrite and Regenerate, the step's own (see **Step settings** below). Change any of them for this request: an empty box keeps what it started from (as does a temperature or min_p of 0), **(default)** reasoning is the model's own, and max tokens 0 is no limit. A Rewrite or Regenerate's model and settings become the step's, for what follows. A Suggest edits or Editor request's are for that request only: a chapter's editor stays as it was. A reasoning effort a model doesn't list in its `efforts` is refused.

If a request fails with an HTTP error (e.g. the account is out of quota), **Retry** (at the top of the Write tab) sends it again: a Suggest edits or Editor request (including the editor pass Accept starts) as a new round with the same message, steps, model and settings; a Rewrite or Regenerate as **Continue** does. Refusals and cancelled requests aren't offered for retry, and a round's Retry goes once the story's steps have changed.

**Proposed edits** appear as cards, grouped by step, each with a red/green word-level diff and some of the text around it, all ticked (any that no longer fit start unticked, with the reason). Untick any you don't want, or tick **Ask again** on one to have it proposed again, with an optional comment on what to change; then **Apply ticked**, or **Reject all**. Nothing changes until you do, and you decide on one batch before sending another request. Applied edits become new versions of their steps, shown in the Revisions tab: a done step's text changes at once, and the step in review's latest version is what **Accept** accepts. An edit that no longer matches its step's text exactly once, for example because another applied edit changed the same text, is marked *stale* and skipped. The next Suggest edits reply is told which of its edits you applied. Edits ticked to ask again go back to whoever proposed them once the rest are applied, on the same model and settings: the chat's to the chat, as a new message from you that quotes each as proposed with your comment (if any), and may edit only the parts its request could; the editor's to the same editor, which goes over each of those chapters again, as they are now, for just those edits. The new edits appear as cards to decide on as before.

With a step in review, its buttons come first, just under the conversation:

- **Accept & continue**: the latest version becomes the step's output, and the story carries on. The label under it names the step written next (or says the story's finished). For a chapter of a story with an editor, the chapter's editor goes over the latest version first, unless it's the editor's own (from an Editor request): its edits appear as cards, and **Apply ticked & accept** (or **Reject all & accept**) accepts the chapter once you've decided, and carries on. Asking it again waits for those edits too. If it proposes nothing, the chapter is accepted at once.
- **Accept & finish one-shot**: accept, then run the rest of the steps without pausing. You still decide on this chapter's editor's edits; the editor then applies its edits to the chapters after it, as in a one-shot run.
- **Cancel review**: stop reviewing the step, without accepting it. A step being written for the first time goes back to not written yet (its drafts stay in the Revisions tab), and **Continue** writes it afresh. A step put back in review keeps the text it had. The story pauses, so you can, say, review another step.

**Restore version** brings an earlier version back as the latest, by default the one before it: of the step in review, or else of the one step chosen in **Steps** (which goes back in review). Use it for a draft you preferred to its revision or a Regenerate. It's added as a new version, so nothing is lost, and it comes back with its context: further feedback revises it as a continuation of the feedback that led to it, and the feedback on the versions it replaces is dropped. The step goes back to the model that wrote (or last revised) it. If it was the editor's, **Accept** doesn't run the editor over it again.

In an interactive run the editor doesn't edit a chapter's drafts: it proposes edits when you accept, or ask for them. Until you decide on proposed edits, accepting, the other requests and **Continue** wait. Every request made, and what became of its edits, stays in the conversation, the Revisions tab and **Past rounds** (below).

**Step settings** (an accordion on the Write tab, while the story's unfinished and nothing is running for it: paused for review, interrupted or failed) changes the model and settings steps are written with, without writing anything. Choose the steps: **every step not written yet** (which also sets the story's own temperature, min_p and max tokens, that Continue and Suggest edits start from), the step in review (what its requests start from), or one kind of step still to come (each lists its steps and their model, for example the remaining chapters). The note below shows what they have now. Then set any of the model, the word count (chapters only), temperature, min_p, max tokens and reasoning, and the editor's model, reasoning and max tokens (shown when the chosen steps include chapters: what an Editor request starts from, and, if the story has an editor, Accept's and one-shot editing's. A story without one isn't edited unless you ask), and **Save settings**: a box left empty (or a temperature or min_p of 0) keeps each step's own. For every step not written yet, a new editor model, reasoning or max tokens also becomes the story's editor's, if it has one. A new model brings its settings from `config.yaml`. Max tokens 0 means no limit but the model's own. With a new word count and max tokens left empty, max tokens becomes 5 per word, at least the story's max tokens (if the story has one). A new word count rewrites each chapter's prompt from its prompt file, so it's refused if that file has changed since the story was planned (the edit would come with it). The Steps tab shows each step's model. For a sequel, the panel also has **Writer sees the full previous story**. It's for the whole story, and is saved as soon as you tick or untick it.

Later steps replay a step's accepted output followed by a short note listing the feedback you gave it, so the writer keeps to it without replaying every draft. A paused run uses no model calls and survives a restart. If a rewrite or regeneration fails, **Continue** retries it.

**Changing course mid-story.** When the chapters have gone somewhere the plan didn't expect, choose the plan's steps (with nothing else) and talk through where the rest of the story should go with Suggest edits, while the run is paused, for review or stopped. The chat has read the chapters written so far, so the revised plan can build on them. It sees the step in review only if you chose it (it's told it's a draft). Applied edits to the plan are what every chapter still to come replays. A chapter in review drafted from the old plan says so: **Regenerate** writes it again from the plan as it is now. A chapter drafted but never reviewed or accepted (say, the run stopped while the editor was on it) is written again from the new plan when the run carries on; its old draft stays in the Revisions tab.

Once edits have changed the chapters of a finished story, the Write tab suggests regenerating Finalise: choose it and **Regenerate** to write the title, teaser, synopsis and author's notes again from the story as it is now, for your review. The previous Finalise stays in the step's history.

**Apply ticked to a copy** saves the story as a new one in the Workspace, with the ticked edits applied to it, and opens it. The copy has everything the original had, including its version history and its requests, so you can keep working on it. The original doesn't change, and its edits still wait for you to decide on them. The copy gets "*Original title* (copy)" as its own **Title**, so renaming it drops the mark; its Finalise is left as it was. Its header names the run it was copied from.

**Past rounds** lists every Suggest edits reply and Editor request, with what became of its edits. Pick one to see its edits as diffs against the text they were proposed for, each marked applied, rejected or stale. From there:

- **Reopen unapplied edits** offers a round's rejected (or stale) edits again as tick cards. They're checked against the story as it is now, and any that no longer fit start unticked, with the reason.
- **Restore to before this round** puts every written step back to its text from just before that round was applied, undoing it and any later rounds. Steps accepted since the round are kept as they are. The restore is saved as new versions, so nothing is lost and you can still reopen or restore other rounds afterwards. It refuses, changing nothing, if a step's text from then wasn't kept: stories revised before version history kept original text lost it.

To compare editor models, send an Editor request with each and **Reject all** every time, so each model edits the same text. Then compare them in Past rounds and reopen the one you like best. Or apply one, read the story, restore, and try the next.

Each Suggest edits message sends the context steps (and any other steps it may edit) and the whole story written so far: roughly 35k input tokens for 16 chapters of 1,000 words. That prefix stays the same between messages until you apply edits, so prompt caching cuts the cost of a conversation. A reply may think over the whole story and edit many chapters, so by default it gets at least 32,000 output tokens if the run has a `max_tokens`; you pay only for what it uses.

### Copying a story

**Copy** (at the top of a story in the Workspace, while nothing is running for it) saves the story as it is as a new one, and opens it: every step, its version history, its requests and edits, and its settings, with nothing rolled back or rewritten. Take the copy its own way (review a step again, fork it, rework it) and the original stays as it was. The copy starts unpublished, lists first, and its header names the run it was copied from. **Apply ticked to a copy** is a copy with the ticked edits applied, and **Fork** a copy that writes the steps after one of them again.

### Reworking a step

Rewrite, Regenerate and Restore version put a done step back in review for you (see [The Write tab](#the-write-tab)), and Suggest edits and the Editor edit it where it is. **Rework a step** (an accordion on the Write tab) takes a written step back into review in one of two other ways. Choose the step, then:

- **Review here** puts it back in review in this story, with its text as it is and its history in the conversation (drafts, editor passes, earlier feedback and your edits). Work on it as on any step in review, then accept it. The steps after it are kept as they are, so the story carries on from where it was: a finished story is finished again, and a story paused on a later step goes back to reviewing that step. This works in a one-shot story too, which pauses only for this step. It's available while nothing is running, no other step is in review and no edits await a decision.
- **Fork** copies the story to take it a different way from that step, writing the steps after it again (below).

The steps after a reworked step were written from its old text. The Steps tab marks a step *earlier steps changed since* when a step before it has changed since it was drafted (by review, edits or the Edit tab): choose it and **Regenerate** to write it again from the text as it is now.

In a fork, the steps before the one you choose stay as they are, the one you choose waits for your review with its text as it is, and every step after it is cleared to be written again. The fork runs in interactive mode, so you can accept the step as it is, or rework it first, and change the models and settings of the steps ahead. **Accept & finish one-shot** writes the rest without pausing.

The original isn't changed. The fork lists first in the Workspace and its header names the run it came from. The fork's own **Title** is "*Original title* (fork)". If the steps written again include Finalise, its Finalise title is cleared until Finalise writes one again. It starts with no requests or edits from the original, since they were about the story as it was.

### The chapter editor

With **Edit each chapter** on, every chapter goes to an editor model once it's written. Its instructions are `prompts/editor.md`: sense and continuity checks, and the tells of AI-written prose (stock phrases, over-explained emotion, tidy endings, em dash and rule-of-three habits and so on), fixed with small targeted edits rather than a rewrite.

The editor sees the outputs of the steps in `editor.context_steps` (by default Final plan and Characters), the `editor.recent_chapters` chapters before this one, the chapter, and your note if an Editor request has one. It replies with a list of edits, each a passage to find (copied exactly from the chapter), its replacement, and a reason. Edits that don't match the chapter exactly once, or that overlap, are sent back for the editor to fix. In a one-shot run, the editor goes over each chapter's draft, and a regenerated chapter's, and its edits are applied: the edited chapter is what later steps see. If it keeps failing, the run fails with the reason in the steps table; the written chapter is kept, so **Continue** only retries the edit. In interactive mode, and in any Editor request, it proposes its edits for you to decide on instead (see [The Write tab](#the-write-tab)); a chapter whose editor fails is skipped, and the other chapters' edits are kept.

A chapter's editor is the story's, unless you've given chapters another in **Step settings**. A story without an editor uses `editor` in `config.yaml` (its model, else the writer's, and its style) with its prompt as it is now, for the Editor requests you make.

#### The deslop editor

The `deslop` editor style is an alternative to `prompts/editor.md`, built on [deslop](https://github.com/etodanik/deslop), whose rules come from corpus-linguistics research comparing human and model prose. Its instructions are `prompts/editor_deslop.md`: the same continuity checks and the same kind of small find/replace edits, but aimed at the measurable fingerprints of model prose (participial "-ing" tails, nominalizations, reflexive triads, flat sentence rhythm, echo fragments, a model family's favourite words) with deslop's guards against overcorrection. The difference is a check: deslop's scanner (vendored in `src/longform_writer/deslop_vendor/`, standard library only) runs on each chapter with its fiction thresholds, and the editor gets its report after the chapter, quoting the sentences behind each flag and the tells of the model family that wrote it (Claude, GPT or Gemini, by the model's name: other models get no tell list). Its edits are then scanned again: if they newly flag one of deslop's durable checks or slop lists, add echo fragments, or add the writer's or editor's family's tells, they're sent back once with the problems listed, and the editor's second answer stands. Choose it per story in the New story form, or per request on the Write tab. To compare the two, send an Editor request in each style on the same chapters and **Reject all** each time, then compare them in **Past rounds** (a pass in a chosen style is titled with it, e.g. *Editor pass (deslop)*) and reopen the one you prefer. Like `prompts/editor.md`, `prompts/editor_deslop.md` must be in your prompts folder whichever style you use: a workspace with its own `prompts_dir` from before needs a copy of it.

### Editing by hand

The **Edit** tab lets you rewrite any step's text yourself: the brainstorm, the plan, a chapter, or the Finalise step, which shows as separate **Title**, **Teaser**, **Synopsis** and **Author's notes** fields. A chapter has a **Chapter title** box above its text: leave it empty to remove its title. Pick a step, change the text (or title) and **Save**; **Discard changes** reloads it. Each save is a new version of the step (shown in the Revisions tab as *Edited by you*), so the earlier text is kept; changing only a chapter's title is a version too, with the same text, so its earlier title is kept as well (a retitle alone doesn't mark later chapters or Finalise as changed).

You can edit whenever nothing is running for the run: a finished story, one paused for review, or one that failed or was cancelled. Saving doesn't rewrite the steps already written after the one you edit, but steps still to come replay your text, so you can fix the plan before the chapters are written. Editing the step in review changes what **Accept** accepts, and further feedback revises your text. If the step's text changed since you opened it (say, suggested edits were applied meanwhile), Save refuses rather than overwrite them.

## Configuration

### `config.yaml`

- `models`: the model presets shown in the UI, keyed by OpenRouter model code. Each value holds extra model settings sent with every request to that model, for example `openrouter_reasoning: {enabled: false}` or `openrouter_provider: {...}`. You can also type any model code into the UI.

  Reasoning tokens count towards `max_tokens` (or the model's own output limit). A reasoning model left on its default effort can spend the whole budget thinking and return little or no text, so the presets turn reasoning off where the model allows it, and otherwise use `effort: low`. A model code you type in yourself gets OpenRouter's defaults, so add an entry for it here if it reasons. A run can override the effort for any model: *Planner reasoning*, *Writer reasoning* and *Editor reasoning* in the New story form, and *Reasoning* in Step settings (for steps not written yet, or the one in review). The levels are OpenRouter's (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); `none` turns reasoning off where the model allows it, and any other level turns it on for a model whose preset has it off.

  Not every model takes every level, and OpenRouter quietly uses the nearest one a model takes instead (`deepseek-v4-pro` takes no `low`, so asking for `low` gets `high`). So each preset lists the levels it takes in `efforts` (from OpenRouter's model list, plus `none` where reasoning can be switched off), and the app refuses any other for that model: starting a run, saving Step settings, or regenerating on another model. `efforts` isn't sent to OpenRouter. A model with no `efforts` takes any level. A model with no effort levels on OpenRouter (older Anthropic ones such as Claude Haiku 4.5) can take its reasoning as a token budget instead (`openrouter_reasoning: {max_tokens: 2048}`, with `efforts: [none]`): OpenRouter would turn an effort into a share of `max_tokens`, which most steps leave unset. A budget must leave room for the reply, so with a max tokens of the budget or less it's halved, or reasoning is switched off if half is under the minimum of 1024.

  The editor and the Suggest edits chat reply with structured edits, through a tool call the model is required to make. A few providers refuse to have a tool call required (Meta's, for `meta/muse-spark-1.3`), failing with a 400 error that names `tool_choice`. For those, `forced_tool_choice: false` has the call asked for instead (`tool_choice: auto`), and the reply is retried if it doesn't come as one. Like `efforts`, it isn't sent to OpenRouter.

  Temperature and min_p are left to each provider's default (about 1.0, and min_p off) unless a model's entry sets its own `temperature` or `min_p`: the defaults are what the model makers tune for, with reasoning on or off, and Google warns that lowering Gemini's temperature can make it loop. The open-weight presets set `min_p: 0.1`, which trims the unlikely tail of tokens at the default temperature. A story's or step's own temperature and min_p (`generation`, `pipeline`, or the UI) replace a model's. `min_p` is sent in the request body, where OpenRouter takes it.

  A model served by many providers (the open-weight ones) can be routed to any of them, and a provider ignores the parameters it doesn't support: `min_p`, or switching reasoning off. `openrouter_provider: {require_parameters: true}`, set on those presets, routes only to providers that take every parameter sent, so the settings apply the same way on every request, from fewer providers.

  Every step replays the whole conversation so far, so prompt caching saves a lot of input cost. Anthropic models need it switched on with `openrouter_cache_messages: true` (a 5 minute cache) or `'1h'` (which outlasts pauses for review, but costs more to write). The Anthropic presets enable it. Other providers cache automatically. A cache belongs to one provider, so each request names its conversation (`session_id`: the run, `story`, `editor` or `revise`, and the model), and OpenRouter keeps sending it to the same provider while it's in use. That stops after 10 minutes without a request, if the provider is down, or if you set a `provider.order`. Two providers in one session of a step (on one line of the steps table: the writer's on a model, or the editor's) mean it was rerouted, missing the cache. The writer and editor, or two models, are separate sessions, each with its own cache.
- `planner`, `writer`: each role's defaults for new runs, shown in the New story form. The planner writes the planning steps; the writer writes the chapters, Finalise and the lore steps after them (Story lore and Setting lore), with its reasoning effort. Each takes a `model` and an optional `reasoning` effort: unset, each model uses its own setting from `models`. A step's own `model` and `reasoning` (below) take precedence over both. A default effort its model doesn't take (its `efforts`) stops the app at startup.
- `ui.theme`: the Gradio theme. Use a built-in name (`base`, `citrus`, `cyberpunk`, `default`, `ember`, `glass`, `mario`, `monochrome`, `neon`, `ocean`, `origin`, `soft`), a Hugging Face Hub theme as `owner/name`, or `null` for Gradio's default. An unknown name stops the app at startup.
- `generation`: story defaults for new runs: chapters, words per chapter, temperature, min_p and max tokens, all shown in the New story form (temperature and min_p unset by default: each model's own), and `min_response_chars` (shorter replies are retried), set only here. `max_tokens` is optional: unset (the default), no limit is sent and each response may run to the model's own output limit. If set, a chapter's max tokens is at least `max_tokens`, raised to 5 tokens per word of `words_per_chapter` if that's more (real chapters use about 1.3 to 2, reasoning included), so long chapters aren't cut off.
- `retries`: `content`, the attempts at a usable reply (default 5); `http`, the retries of a request that failed with a transient HTTP error (default 3); and `backoff_seconds`, the first HTTP retry's wait, doubling after (default 5).
- `pipeline`: the ordered steps, keyed by step name. An empty value uses defaults. Each step can optionally set:
  - `prompt`: which prompt file to use (default: the step name)
  - `label`
  - `model`: this step's default model, used unless you override it in the UI
  - `reasoning`: this step's reasoning effort, in place of the run's planner (or writer) reasoning
  - `temperature`, `min_p`, `max_tokens`, `min_response_chars`

  Exactly one step must have `type: chapters`. It expands into one turn per chapter.

  An optional `type: title` step, placed after the chapters, finalises the story. Its reply must contain four labelled sections: `Title:`, `Teaser:` (at most 280 characters), `Synopsis:` and `Author's notes:`. Each section runs to the next label, so the synopsis and notes can span several paragraphs. A reply that is missing a section or leaves one empty is retried, with the reason recorded. The parsed fields are stored on the run. The title is the story's unless you've given it your own (**Title**, in the Workspace). The title and teaser are shown in the Workspace and the Library, and used in the downloads, all four are in `metadata.json`, and the synopsis and author's notes feed **➕ Sequel**. The title step is judged on this format rather than on `min_response_chars`.

**Model priority per step:** UI per-step override, then the step's `model` in config, then the run's writer model for the chapters, Finalise and the lore steps after them, or its planner model for every other step.

- `editor`: the chapter editor, switched on per run in the UI.
  - `model`: the default editor model for new runs (and for Editor requests on a story without an editor). If unset, it's the run's writer model.
  - `reasoning`: the default editor reasoning effort for new runs (also what an Editor request starts from, for a story without an editor). If unset, the model's own.
  - `max_tokens`: the default max tokens per editor reply for new runs, reasoning included (also what an Editor request starts from, for a story without an editor). If unset, no limit but the model's own. `generation.max_tokens` doesn't apply to the editor.
  - `context_steps`: the steps, before the chapters, whose outputs the editor sees. Default: none. The shipped config uses `[final_plan, characters]`.
  - `recent_chapters`: how many of the preceding chapters the editor sees (default 2).
- `sequel`: what **➕ Sequel** carries from the story it follows (see [Sequels](#sequels)).
  - `context_steps`: the steps, before the chapters, whose outputs a sequel's planning steps read before the previous story's text. Default: none. The shipped config uses `[characters]`.

A run snapshots its editor's model, instructions and context settings when it's created, like its steps.

### Adding a step

Create `prompts/<name>.md`, then add `<name>:` to `pipeline` where you want it in the conversation. A step after `chapters` sees the whole story. Non-chapter steps appear in the planning download. The UI picks up pipeline changes after a restart.

```yaml
pipeline:
  ...
  chapters:
    type: chapters
  titles:
    label: Chapter titles
    model: openai/gpt-6-luna
    min_response_chars: 50
```

### Prompt files (`prompts/*.md`)

Prompts use Python `str.format` placeholders. Write literal braces as `{{` and `}}`.

| Placeholder | Value |
|---|---|
| `{story_prompt}` | the story prompt entered in the UI |
| `{background_context}` | the background context entered in the UI, under a `Background context:` heading (empty if none); for a sequel, followed by the previous story (see [Sequels](#sequels)) |
| `{genre_name}` | the genre's context name (see [Genres](#genres)) |
| `{genre_guidance}` | the genre's guidance for *this prompt* (empty if none) |
| `{n_chapters}`, `{words_per_chapter}` | run settings |
| `{chapter_number}` | chapter prompts only |

Two prompt files aren't pipeline steps:

- `editor.md`: the chapter editor's instructions. Keep its mention of the author's note in line with the heading the editor's message gives it (`editor.NOTE_HEADING`). It takes the same placeholders as the other prompts except `{chapter_number}`. A genre can guide it too: it gets a guidance box on the New story form and in the Genres tab.
- `revise.md`: the user turn sent with your message for a **Rewrite**. Its only placeholder is `{feedback}`.
- `revise_story.md`: the **Suggest edits** chat's instructions, for a finished story or a paused one. Keep its rules on edits in line with the chat's checks (an edit names its part by heading, and its `find` matches that part's text exactly once). It takes the same placeholders as `editor.md`, and genres can guide it in the same way.
- `chapter_title.md`: asks for the title of one written chapter when **Backfill titles** runs. Its placeholders are `{story_title}`, `{chapter_number}`, `{chapter}` (the chapter's prose) and `{genre_name}`; it asks for the title alone on one line.

Unknown placeholders and missing prompt files are reported at startup.

### Genres

Genres live in the database, and the **Genres** tab is where you add, edit, rename and delete them. They're listed at the top; click one to edit it below, click **New genre** for a blank form, or **Copy as new** to start a new genre from the one you're editing (named "… (copy)" until you rename it), then **Save genre**. A genre has:

- a **Name**, what the app calls it: in the dropdowns, the Workspace, the Library and the downloads. Two genres can't share a name (whatever its case), to keep the dropdowns clear.
- a **Context name**, what the model is told the genre is: it fills the prompts' `{genre_name}` and heads each guidance (`Genre guidance (<context name>):`). Left empty, it's saved as the name; after that, the two are separate, so renaming a genre doesn't change what the model is told. The planning download shows it beside the name when they differ.
- **Background context**, which pre-fills the New story form's.
- **Guidance** for each prompt with a `{genre_guidance}` slot (one box each, labelled like the New story form's). It pre-fills that form's guidance boxes, and goes into that prompt's slot. Guidance can target any stage, including individual chapter prompts, the editor, the Revise chat and prompts you add yourself. Guidance for a prompt that no longer has a slot is kept, but not used, and the tab says so.

Each genre has an id (a uuid), so renaming it keeps it the same genre. Once a story is created it doesn't depend on its genre: it keeps its own copy of the genre's id, name and context name (in the bundle's `metadata.json` as `genre_id`, `genre` and `genre_context_name`), and of the background and guidance as you edited them on the New story form. Changing or deleting a genre doesn't change stories already written.

**↩ Reuse** and **➕ Sequel** carry the story's own genre over, not the Genres tab's: the form's genre shows as *<name> (from the story)*, with the story's guidance, and the new story gets the same genre id, name and context name, even if the genre has since been renamed, changed or deleted. Pick another genre to switch to it, or back to the story's.

Genres used to be in `genres.yaml`. The database starts with no genres, whether it's new or upgraded, so add them in the Genres tab before starting a story. Stories written before keep working as they were: each has its own genre name, background and guidance (they have no genre id). `config.yaml` no longer takes `genres_file`.

## Development

All code must pass these before committing:

```bash
prek run --all-files  # typecheck, lint, format
uv run pytest
```

Individually:

```bash
uv run ty check
uv run ruff check
uv run ruff format --check
```

Commits follow conventional format: `<type>(<scope>): <message>`.
