# longform-writer

A local web app for long-form creative writing with LLMs. It follows the multi-step method of [EQ-Bench's longform writing benchmark](https://eqbench.com/creative_writing_longform.html) (or the [GitHub repo](https://github.com/EQ-bench/longform-writing-bench)), without the judging. The model plans the story, critiques its own plan for "LLM-isms", revises it, builds out the characters, and then writes the story one chapter at a time. Every step happens in one growing conversation.

Built with Pydantic AI (via OpenRouter), Gradio, YAML config and SQLite.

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
```

Or with [just](https://just.systems): `just serve`, `just open` (also opens the browser), `just runs` (list runs from the DB), `just check` (quality gates). Run `just` to see all recipes.

- **New story** tab:
  - Pick a **Planner model** (every step except the chapters: the planning steps and Finalise) and a **Writer model** (the chapters). Below them, set the **Words per chapter** (a target written into the prompts, not enforced) and **Max tokens per response** (0 for no limit but the model's own).
  - Optionally override the model for individual steps.
  - Pick a genre (add your own in the **Genres** tab) and enter your story prompt.
  - Optionally add **Background context**, such as a world, a setting, or an earlier story. It goes into the brainstorm prompt, before the story prompt. It's pre-filled with the genre's.
  - Edit the genre guidance for each step in the boxes on the right. They're pre-filled from the genre, and the edited guidance is what the run uses and saves. Switching genre swaps in the new genre's background and guidance, except where you've written your own.
  - Under *Editor*, tick **Edit each chapter** to have an editor model fix each chapter after it's written (see [The chapter editor](#the-chapter-editor)). The editor model, reasoning and max tokens per reply default to `editor.model`, `editor.reasoning` and `editor.max_tokens` in `config.yaml`. The editor's max tokens is its own: the story's doesn't apply to it.
  - Set the number of **Chapters**.
  - Under *Advanced*, you can adjust the temperature and min_p.
  - Choose the **Mode**: *One-shot* (the default) runs every step unattended. *Interactive* pauses after every step for your review (see [Interactive mode](#interactive-mode)).
- **Workspace** tab: browse runs and watch progress live. Choosing a run shows, at the top, what's for the whole story: its **Title**, download it as story `.md`, planning `.md`, or a `.zip` bundle with `metadata.json`, tick **Published**, **Copy** it, or **Delete** it. Below are its tabs: **Write** (carrying on, reviewing a step, step settings and reworking a step), then the story (with chapter links beside it that stay in view as you scroll), the planning (a tab per planning step), the steps, summary, revisions, Revise and Edit. Click **↩ Reuse** on a row to copy that run's planner and writer models, genre, background, prompt, settings, mode, editor and per-step models back into the New story form, where you can edit them and generate again. Once a story has a synopsis and author's notes (from the Finalise step), click **➕ Sequel** to do the same, but with those two as the background context and an empty story prompt for you to fill in. See [Sequels](#sequels). Tick **Published** to put a story in the Library (its title is marked 📖 in the list). A story with no title yet is listed by the start of its id, as its header shows it.

A story goes by your own title if you give it one: type it in **Title** and **Save title** (or press Enter), at any time, even while it's being written. It's kept apart from the title Finalise writes, which the story goes by only while it has none of yours: Finalise (or **Redo Finalise**) never replaces yours. Clear the box and save to go back to Finalise's. Your title is what the list, the header, the downloads, the Library and a sequel use. A story made from another starts with the other's title (yours, else Finalise's) and a mark as its own: "*Original title* (copy)" (**Copy**, or Apply ticked to a copy), "(fork)" (Fork) or "(sequel)" (Sequel). Change or clear it like any other; a sequel goes by its own Finalise title only once you clear it.
- **Library** tab: read the published stories. See [The Library](#the-library).

Runs execute in the background, and each step is saved to SQLite (`data/longform.db`) as it completes. When a new version of the app changes the database's layout, it first saves a copy of the database as it was, beside it (e.g. `data/longform.v15.bak.db`, for layout version 15): an older version of the app won't open the upgraded one, so copy that back to return to it. Closing the browser tab doesn't stop a run; **Stop** (on the Write tab, while something's being written) does. If a run fails, is stopped, or the server stops mid-run (the run then shows as *interrupted*), you can **Continue** it, from the first unfinished step.

**Continue** also brings older runs up to the current pipeline. If you've added steps to the end of the pipeline since a run was created, Continue adds them to the run and runs them, with the story so far as context. A Finalise step written before synopses and author's notes existed is also redone. The button names what it will add, e.g. *Continue (+ Finalise)*. Added steps use the run's own settings, genre guidance and background. Only steps after the run's last one can be added: a step inserted earlier in the pipeline can't be fitted into a conversation that has already moved past it.

### Sequels

**➕ Sequel** fills the New story form from a finished story: the author's notes and synopsis become the background context, and the story itself, all its chapters as they are now, becomes the new story's *previous story*, along with the outputs of the steps named in `sequel.context_steps` (by default its character sketches, as accepted). A note under the background says so; **Not a sequel** drops the previous story and keeps the background.

The sketches come from the planning, before the chapters were written, so they're labelled as such. What happened to the characters after that is in the author's notes: `prompts/title.md` asks Finalise for each main character's arc (where they started, what changed them, where they stand at the end) rather than repeating their sketch, and for a full description of anyone important who first appeared in the chapters. If you take `characters` out of `sequel.context_steps`, change that instruction too, or the sequel loses the sketches.

Background context goes into the brainstorm prompt, and every step replays the conversation, so it reaches every step. A whole story is much bigger (a 16-chapter story is about 27K tokens), so a sequel handles it differently:

- The steps before the chapters (brainstorm to characters, on the planner model) read the previous story in full, after its character sketches, to plan what comes next. The sketches add about 2–4K tokens to each.
- The chapters and Finalise see the author's notes and synopsis as usual, plus a note that the planning had the full text, and the previous story's last chapter for continuity. The plan and characters carry the rest.
- Tick **Writer sees the full previous story** to have every chapter re-read it too. That adds about the story's size to every chapter's input (over 400K tokens for 16 chapters, though it caches well), and the writer may echo its prose. It can be worth it for a short previous story or close stylistic continuity.

A sequel of a sequel gets only its immediate predecessor in full: earlier stories carry over through the author's notes, which Finalise writes with the whole series in mind. The Summary tab says what the steps saw, and **↩ Reuse** on a sequel keeps its previous story.

### The Library

The **Library** tab is for reading. It lists the published stories, most recently written first, each with when it was written (a copy, when its original was) and last updated, its genre, title and teaser. Tick **Published** on a story in the Workspace to add it (once it has a chapter); untick it to take it out. A copy or a fork starts unpublished.

Click a story to open its cover: the title and teaser, how it was generated (genre, models, editor, length, temperature and min_p, mode, and when it was written and published, with the story prompt folded away), its chapters, and any published sequels. A sequel's cover links back to the story it follows. A chapter page has the story's title, the chapter, how it was generated (its model, length, temperature and min_p, and the editor or revisions that changed it), and links to the previous and next chapters and back to the cover. **← Library** at the top of every page goes back to the list.

The Library shows each story as it is now, so edits and revisions show up as soon as they're saved. Leaving the tab keeps your place.

## How generation works

Each step sends one prompt as the next user turn, and the full conversation so far is replayed every time. There is no system prompt. The default pipeline is:

| Step | Prompt file | Purpose |
|---|---|---|
| Brainstorm | `brainstorm.md` | Genre, background context, story prompt, then brainstorming and reflection |
| Plan | `plan.md` | Intention and chapter plan |
| Critique | `critique.md` | How a human would approach it; LLM tropes to avoid |
| Final plan | `final_plan.md` | Revised intention and chapter plan |
| Characters | `characters.md` | Character profiles |
| Chapters | `chapter_first.md`, `chapter.md`, `chapter_last.md` | One turn per chapter |
| Finalise | `title.md` | A title, a tweet-length teaser, a synopsis, and author's notes summarising the inputs and planning decisions |

When a run is created, its prompts, models and settings are rendered and stored with it. Editing the config later doesn't change existing runs, except for the steps that **Continue** adds.

Responses are cleaned of inline `<think>` / `<reasoning>` blocks. A step is retried (up to `retries.content` times) when the response:

- is shorter than `min_response_chars` (its retry reason quotes the start of it, so a refusal or a question back shows as one),
- was cut off by `max_tokens` (or the model's own output limit), or
- contains no text at all because the model used the whole budget on reasoning.

Each failed attempt's reason and token usage are recorded and shown in the Workspace's steps table, along with how many input tokens the provider served from its prompt cache.

Transient HTTP errors are retried with exponential backoff. 400, 401, 402, 403 and 404 errors fail immediately.

Every output a step goes through is kept as a version: the writer's, the editor's, and each revision you ask for. The latest one is the step's output, which later steps replay and the downloads use. The **Revisions** tab shows every step with more than one version, and `metadata.json` in the bundle has them all.

### Interactive mode

An interactive run pauses after every step, including each chapter, and the Write tab shows a review panel with the step's output. Its chat shows how the step got there: the earlier versions are collapsed blocks, titled as in **Restore version** (for example *v2 · Revision on feedback*), that you can click to open or close. Your feedback stays in view, and the current version is open below it. When a new reply arrives, the chat scrolls to its start. You can:

- **Send feedback**: the step's model replies with a complete revision. Send more feedback to keep refining it.
- **Regenerate**: write the step again from scratch, from its original prompt, on the model chosen in **Regenerate with** (by default the same one). A different model becomes the step's model, so it also writes any revisions on feedback after. The earlier drafts stay in the review chat, and the feedback given on them is dropped. Only this step changes model: the rest keep their own. It's written with the step's settings: to change them, use **Step settings** (below) on the step in review first.
- **Restore**: bring an earlier version back as the latest, chosen in **Restore version** (by default the one before the latest), for example a draft you preferred to its revision or to a **Regenerate**. It's added as a new version, so nothing is lost and you can restore again. It comes back with its context: further feedback revises it as a continuation of the feedback that led to it, and the feedback on the versions it replaces is dropped. The step goes back to the model that wrote (or last revised) it. If it was the editor's, **Accept** doesn't run the editor over it again.
- **Accept & continue**: the latest version becomes the step's output, and the run goes on to the next step. For a chapter of a story with an editor, the editor goes over the latest version first (see below).
- **Accept & finish one-shot**: accept, then run the rest of the steps without pausing.
- **Run editor**: have the editor propose edits to the chapter's latest version now, for example to a revision before you accept it. It's there for any chapter, even in a story without an editor (then it's on the writer's model, with `prompts/editor.md` as it is now).
- **Cancel**: stop reviewing the step, without accepting it. A step being written for the first time goes back to not written yet (its drafts stay in the Revisions tab), and **Continue** writes it afresh. A step put back in review with **Review here** keeps the text it had. The story pauses, so you can, say, review another step with **Review here**.

**The editor in review.** In an interactive run the editor doesn't edit a chapter's drafts. Instead, if the story has an editor, **Accept** has it go over the version you're accepting, unless that's the editor's own (from **Run editor**). Its edits appear in the review panel as cards, each with a red/green diff, all ticked: untick any you don't want, then **Apply ticked & accept** (or **Reject all & accept**). The chapter is accepted with the ticked edits and the story carries on. To have the editor try an edit again, tick its **Ask again** box and, if you like, add a comment on what to change. **Apply ticked** applies the ticked edits, then the same editor goes over the chapter again, as it is now, for just those edits, with your comments. Its new edits appear as cards to decide on as before, and accepting waits until you have. With **Accept & finish one-shot**, you still decide on this chapter's edits, and the editor then applies its edits to the chapters after it, as in a one-shot run. **Run editor** works the same way, but the chapter stays in review afterwards. Each pass uses the chapter's editor, shown above **Run editor**: the story's, unless you've given chapters another model, reasoning or max tokens in **Step settings** (below). For a single **Run editor** pass, you can pick another editor model, reasoning or max tokens (0 for no limit) beside the button. Boxes left empty keep the chapter editor's own. The chapter's editor stays as it was, and the boxes empty after the pass starts. Until you decide, feedback, Accept and Regenerate wait. If no edits are proposed, the pass is decided at once. Both the applied and the declined edits stay in the review chat and the Revisions tab.

**Step settings** (on the Write tab, while the story's unfinished and nothing is running for it: paused for review, interrupted or failed) changes the model and settings steps are written with, without writing anything. Choose the steps: **every step not written yet** (which also sets the story's own temperature, min_p and max tokens, that Continue and Revise start from), the step in review (for its feedback and **Regenerate**), or one kind of step still to come (each lists its steps and their model, for example the remaining chapters). The note below shows what they have now. Then set any of the model, the word count (chapters only), temperature, min_p, max tokens and reasoning, and the editor's model, reasoning and max tokens (shown when the chosen steps include chapters: for **Run editor**, and, if the story has an editor, **Accept** and one-shot editing. A story without one isn't edited unless you ask, with **Run editor**), and **Save settings**: a box left empty keeps each step's own. For every step not written yet, a new editor model, reasoning or max tokens also becomes the story's editor's, if it has one. A new model brings its settings from `config.yaml`. Max tokens 0 means no limit but the model's own. With a new word count and max tokens left empty, max tokens becomes 5 per word, at least the story's max tokens (if the story has one). A new word count rewrites each chapter's prompt from its prompt file, so it's refused if that file has changed since the story was planned (the edit would come with it). The Steps tab shows each step's model.

Later steps replay the accepted output followed by a short note listing the feedback you gave, so the writer keeps to it without replaying every draft. A paused run uses no model calls and survives a restart. If a revision or regeneration fails, **Continue** retries it.

### Copying a story

**Copy** (at the top of a story in the Workspace, while nothing is running for it) saves the story as it is as a new one, and opens it: every step, its version history, the Revise conversation and its settings, with nothing rolled back or rewritten. Take the copy its own way (review a step again, fork it, revise it) and the original stays as it was. The copy starts unpublished, lists first, and its header names the run it was copied from. **Apply ticked to a copy** (Revise) is a copy with the ticked edits applied, and **Fork** a copy that writes the steps after one of them again.

### Reworking a step

**Rework a step** (on the Write tab) takes a written step back into review, in one of two ways. Choose the step, then:

- **Review here** puts it back in review in this story, with its text as it is and its history in the review chat (drafts, editor passes, earlier feedback and your edits). Send feedback, regenerate it on any model, or edit it, as for any step in review, then accept it. The steps after it are kept as they are, so the story carries on from where it was: a finished story is finished again, and a story paused on a later step goes back to reviewing that step. This works in a one-shot story too, which pauses only for this step. It's available while nothing is running, no other step is in review and no Revise edits await a decision.
- **Fork** copies the story to take it a different way from that step, writing the steps after it again (below).

The steps after a reworked step were written from its old text. The Steps tab marks a step *earlier steps changed since* when a step before it has changed since it was drafted (by review, Revise or the Edit tab): use **Review here** and **Regenerate** to write it again from the text as it is now.

In a fork, the steps before the one you choose stay as they are, the one you choose waits for your review with its text as it is, and every step after it is cleared to be written again. The fork runs in interactive mode, so you can accept the step as it is, or give feedback, regenerate it or edit it first, and change the models and settings of the steps ahead. **Accept & finish one-shot** writes the rest without pausing.

The original isn't changed. The fork lists first in the Workspace and its header names the run it came from. The fork's own **Title** is "*Original title* (fork)". If the steps written again include Finalise, its Finalise title is cleared until Finalise writes one again. It starts with no Revise history, since that was about the story as it was.

### The chapter editor

With **Edit each chapter** on, every chapter goes to an editor model once it's written. Its instructions are `prompts/editor.md`: sense and continuity checks, and the tells of AI-written prose (stock phrases, over-explained emotion, tidy endings, em dash and rule-of-three habits and so on), fixed with small targeted edits rather than a rewrite.

The editor sees the outputs of the steps in `editor.context_steps` (by default Final plan and Characters), the `editor.recent_chapters` chapters before this one, and the chapter. It replies with a list of edits, each a passage to find (copied exactly from the chapter), its replacement, and a reason. Edits that don't match the chapter exactly once, or that overlap, are sent back for the editor to fix. The rest are applied, and the edited chapter is what later steps see. In a one-shot run, the editor goes over each chapter's draft, and a regenerated chapter's. In interactive mode it proposes its edits for you to decide on instead, when you accept a chapter or click **Run editor** (see [Interactive mode](#interactive-mode)).

If the editor keeps failing, the run fails with the reason in the steps table. The written chapter is kept, so **Continue** only retries the edit (in review too, where it then proposes its edits as before).

### Revising a story

A finished story, or an unfinished one that's paused (for review in interactive mode, or stopped: cancelled, interrupted or failed), can be revised in the **Revise** tab, whenever nothing is being written for it:

- **Send** a message to talk about the story with a model (by default the one that wrote the chapters, or the planner while the story is still being written). Ask a question, or ask for a change ("the detective's motive is unclear in chapters 3 and 7"). The model sees `prompts/revise_story.md` as instructions, the outputs of `editor.context_steps`, every chapter written so far as it is now, and the conversation so far. Its reply can include edits to the steps ticked under **May edit**: any written step but Finalise. By default that's every chapter of a finished story, or the plan (the steps in `editor.context_steps`) of an unfinished one. Beside the model, **Reasoning** (by default the model's own, from `config.yaml`) and **Max tokens** per reply, reasoning included (by default the story's max tokens, at least 32,000, or no limit if the story has none; 0 for no limit) are for the messages you send.
- **Run editor** has the editor go over every chapter written again, as in [The chapter editor](#the-chapter-editor), but it proposes its edits rather than applying them. A chapter whose edit fails is skipped, and the other chapters' edits are kept. Its model, **Editor reasoning** and **Editor max tokens** (per chapter; 0 for no limit) start as the story's editor's, or `editor` in `config.yaml`'s for a story without one.

A reasoning effort a model doesn't list in its `efforts` is refused. Each round keeps the settings it was sent with, and edits asked for again (below) are asked with the same reasoning, and a chat round's max tokens.

Proposed edits appear as cards, grouped by step, each with a red/green word-level diff and some of the text around it. Untick any you don't want, or tick **Ask again** on one to have it proposed again, with an optional comment on what to change; then **Apply ticked**, or **Reject all**. Nothing changes until you do, and you decide on one batch before sending another message. Applied edits become new versions of their steps, shown in the Revisions tab. An edit that no longer matches its step's text exactly once, for example because another applied edit changed the same text, is marked *stale* and skipped. The next chat reply is told which of its edits you applied.

Edits ticked to ask again are sent back to the chat once the rest are applied: a new message, from you, quotes each as proposed, with your comment if you wrote one, and asks for a new edit in its place, against the text as it is now. It's answered by the round's model and may edit only the parts the round could, so an editor pass's edits come back as a chat round limited to their chapters. The new edits appear as cards to decide on as usual.

**Changing course mid-story.** When the chapters have gone somewhere the plan didn't expect, revise the plan while the run is paused, for review or stopped: tick only the plan steps, and talk through where the rest of the story should go. The model has read the chapters written so far, so the revised plan can build on them. It isn't shown the step in review, which is a draft. Applied edits to the plan are what every chapter still to come replays. The chapter in review was drafted from the old plan, so its review panel says so: **Regenerate** writes it again from the plan as it is now. A chapter drafted but never reviewed or accepted (say, the run stopped while the editor was on it) is written again from the new plan when the run carries on; its old draft stays in the Revisions tab. Reviewing, and **Continue**, wait while the chat is working or its edits await a decision.

**Apply ticked to a copy** saves the story as a new one in the Workspace, with the ticked edits applied to it, and opens it. The copy has everything the original had, including its version history and the Revise conversation, so you can keep revising it. The original doesn't change, and its edits still wait for you to decide on them. The copy gets "*Original title* (copy)" as its own **Title**, so renaming it drops the mark; its Finalise is left as it was. Its header names the run it was copied from.

Once edits have changed the chapters of a finished story, **Redo Finalise** writes the title, teaser, synopsis and author's notes again from the story as it is now, and puts them in review: send feedback, regenerate or edit them, then accept. It's a shortcut for **Review here** on Finalise, then **Regenerate**. The previous Finalise stays in the step's history.

**Past rounds** lists every chat reply and editor pass, with what became of its edits. Pick one to see its edits as diffs against the text they were proposed for, each marked applied, rejected or stale. From there:

- **Reopen unapplied edits** offers a round's rejected (or stale) edits again as tick cards. They're checked against the story as it is now, and any that no longer fit start unticked, with the reason.
- **Restore to before this round** puts every written step back to its text from just before that round was applied, undoing it and any later rounds. Chapters accepted since the round are kept as they are. The restore is saved as new versions, so nothing is lost and you can still reopen or restore other rounds afterwards. It refuses, changing nothing, if a step's text from then wasn't kept: stories revised before version history kept original text lost it.

To compare editor models, run an editor pass with each and **Reject all** every time, so each model edits the same text. Then compare them in Past rounds and reopen the one you like best. Or apply one, read the story, restore, and try the next.

Each chat message sends the context steps (and any other steps it may edit) and the whole story written so far: roughly 35k input tokens for 16 chapters of 1,000 words. That prefix stays the same between messages until you apply edits, so prompt caching cuts the cost of a conversation. A reply may think over the whole story and edit many chapters, so if the run has a `max_tokens`, a reply gets at least 32,000 output tokens, whatever that is; you pay only for what it uses.

### Editing by hand

The **Edit** tab lets you rewrite any step's text yourself: the brainstorm, the plan, a chapter, or the Finalise step, which shows as separate **Title**, **Teaser**, **Synopsis** and **Author's notes** fields. Pick a step, change the text and **Save**; **Discard changes** reloads it. Each save is a new version of the step (shown in the Revisions tab as *Edited by you*), so the earlier text is kept.

You can edit whenever nothing is running for the run: a finished story, one paused for review, or one that failed or was cancelled. Saving doesn't rewrite the steps already written after the one you edit, but steps still to come replay your text, so you can fix the plan before the chapters are written. Editing the step in review changes what **Accept** accepts, and further feedback revises your text. If the step's text changed since you opened it (say, Revise edits were applied meanwhile), Save refuses rather than overwrite them.

## Configuration

### `config.yaml`

- `models`: the model presets shown in the UI, keyed by OpenRouter model code. Each value holds extra model settings sent with every request to that model, for example `openrouter_reasoning: {enabled: false}` or `openrouter_provider: {...}`. You can also type any model code into the UI.

  Reasoning tokens count towards `max_tokens` (or the model's own output limit). A reasoning model left on its default effort can spend the whole budget thinking and return little or no text, so the presets turn reasoning off where the model allows it, and otherwise use `effort: low`. A model code you type in yourself gets OpenRouter's defaults, so add an entry for it here if it reasons. A run can override the effort for any model: *Planner reasoning*, *Writer reasoning* and *Editor reasoning* in the New story form, and *Reasoning* in Step settings (for steps not written yet, or the one in review). The levels are OpenRouter's (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); `none` turns reasoning off where the model allows it, and any other level turns it on for a model whose preset has it off.

  Not every model takes every level, and OpenRouter quietly uses the nearest one a model takes instead (`deepseek-v4-pro` takes no `low`, so asking for `low` gets `high`). So each preset lists the levels it takes in `efforts` (from OpenRouter's model list, plus `none` where reasoning can be switched off), and the app refuses any other for that model: starting a run, saving Step settings, or regenerating on another model. `efforts` isn't sent to OpenRouter. A model with no `efforts` takes any level. A model with no effort levels on OpenRouter (older Anthropic ones such as Claude Haiku 4.5) can take its reasoning as a token budget instead (`openrouter_reasoning: {max_tokens: 2048}`, with `efforts: [none]`): OpenRouter would turn an effort into a share of `max_tokens`, which most steps leave unset. A budget must leave room for the reply, so with a max tokens of the budget or less it's halved, or reasoning is switched off if half is under the minimum of 1024.

  The editor and the Revise chat reply with structured edits, through a tool call the model is required to make. A few providers refuse to have a tool call required (Meta's, for `meta/muse-spark-1.3`), failing with a 400 error that names `tool_choice`. For those, `forced_tool_choice: false` has the call asked for instead (`tool_choice: auto`), and the reply is retried if it doesn't come as one. Like `efforts`, it isn't sent to OpenRouter.

  A model served by many providers (the open-weight ones) can be routed to any of them, and a provider ignores the parameters it doesn't support: `min_p`, or switching reasoning off. `openrouter_provider: {require_parameters: true}`, set on those presets, routes only to providers that take every parameter sent, so the settings apply the same way on every request, from fewer providers.

  Every step replays the whole conversation so far, so prompt caching saves a lot of input cost. Anthropic models need it switched on with `openrouter_cache_messages: true` (a 5 minute cache) or `'1h'` (which outlasts pauses for review, but costs more to write). The Anthropic presets enable it. Other providers cache automatically.
- `planner`, `writer`: each role's defaults for new runs, shown in the New story form. The planner writes every step except the chapters (the planning steps and Finalise); the writer writes the chapters. Each takes a `model` and an optional `reasoning` effort: unset, each model uses its own setting from `models`. A step's own `model` and `reasoning` (below) take precedence over both. A default effort its model doesn't take (its `efforts`) stops the app at startup.
- `ui.theme`: the Gradio theme. Use a built-in name (`base`, `citrus`, `cyberpunk`, `default`, `ember`, `glass`, `mario`, `monochrome`, `neon`, `ocean`, `origin`, `soft`), a Hugging Face Hub theme as `owner/name`, or `null` for Gradio's default. An unknown name stops the app at startup.
- `generation`: story defaults for new runs: chapters, words per chapter, temperature, min_p and max tokens, all shown in the New story form, and `min_response_chars` (shorter replies are retried), set only here. `max_tokens` is optional: unset (the default), no limit is sent and each response may run to the model's own output limit. If set, a chapter's max tokens is at least `max_tokens`, raised to 5 tokens per word of `words_per_chapter` if that's more (real chapters use about 1.3 to 2, reasoning included), so long chapters aren't cut off.
- `retries`: `content`, the attempts at a usable reply (default 5); `http`, the retries of a request that failed with a transient HTTP error (default 3); and `backoff_seconds`, the first HTTP retry's wait, doubling after (default 5).
- `pipeline`: the ordered steps, keyed by step name. An empty value uses defaults. Each step can optionally set:
  - `prompt`: which prompt file to use (default: the step name)
  - `label`
  - `model`: this step's default model, used unless you override it in the UI
  - `reasoning`: this step's reasoning effort, in place of the run's planner (or writer) reasoning
  - `temperature`, `min_p`, `max_tokens`, `min_response_chars`

  Exactly one step must have `type: chapters`. It expands into one turn per chapter.

  An optional `type: title` step, placed after the chapters, finalises the story. Its reply must contain four labelled sections: `Title:`, `Teaser:` (at most 280 characters), `Synopsis:` and `Author's notes:`. Each section runs to the next label, so the synopsis and notes can span several paragraphs. A reply that is missing a section or leaves one empty is retried, with the reason recorded. The parsed fields are stored on the run. The title is the story's unless you've given it your own (**Title**, in the Workspace). The title and teaser are shown in the Workspace and the Library, and used in the downloads, all four are in `metadata.json`, and the synopsis and author's notes feed **➕ Sequel**. The title step is judged on this format rather than on `min_response_chars`.

**Model priority per step:** UI per-step override, then the step's `model` in config, then the run's writer model for chapters or its planner model for every other step.

- `editor`: the chapter editor, switched on per run in the UI.
  - `model`: the default editor model for new runs. If unset, it's the run's writer model.
  - `reasoning`: the default editor reasoning effort for new runs (also the Revise tab's editor pass's, for a story without an editor). If unset, the model's own.
  - `max_tokens`: the default max tokens per editor reply for new runs, reasoning included (also the Revise tab's editor pass's, for a story without an editor). If unset, no limit but the model's own. `generation.max_tokens` doesn't apply to the editor.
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

- `editor.md`: the chapter editor's instructions. It takes the same placeholders as the other prompts except `{chapter_number}`. A genre can guide it too: it gets a guidance box on the New story form and in the Genres tab.
- `revise.md`: the user turn sent with your feedback in interactive mode. Its only placeholder is `{feedback}`.
- `revise_story.md`: the Revise chat's instructions, for a finished story or a paused one. Keep its rules on edits in line with the chat's checks (an edit names its part by heading, and its `find` matches that part's text exactly once). It takes the same placeholders as `editor.md`, and genres can guide it in the same way.

Unknown placeholders and missing prompt files are reported at startup.

### Genres

Genres live in the database, and the **Genres** tab is where you add, edit, rename and delete them. Choose a genre under **Edit genre** to change it, or click **New genre**, then **Save genre**. A genre has:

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
uv run basedpyright
uv run ruff check
uv run ruff format --check
```

Commits follow conventional format: `<type>(<scope>): <message>`.
