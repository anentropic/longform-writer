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
  - Pick a model for all steps.
  - Optionally override the model for individual steps.
  - Pick a genre and enter your story prompt.
  - Optionally add **Background context**, such as a world, a setting, or an earlier story. It goes into the brainstorm prompt, before the story prompt.
  - Edit the genre guidance for each step in the boxes on the right. They're pre-filled from `genres.yaml`, and the edited guidance is what the run uses and saves.
  - Under *Advanced*, you can adjust the chapter count, words per chapter, temperature, min_p and max tokens.
- **Library** tab: browse runs and watch progress live. Read the planning and the story, and download them as story `.md`, planning `.md`, or a `.zip` bundle with `metadata.json`. Click **↩ Reuse** on a row to copy that run's model, genre, background, prompt, settings and per-step models back into the New story form, where you can edit them and generate again. Once a story has a synopsis and author's notes (from the Finalise step), click **➕ Sequel** to do the same, but with those two as the background context and an empty story prompt for you to fill in.

Runs execute in the background, and each step is saved to SQLite (`data/longform.db`) as it completes. Closing the browser tab doesn't stop a run. If a run fails, is cancelled, or the server stops mid-run (the run then shows as *interrupted*), you can **Complete** it, which continues from the first unfinished step.

**Complete** also brings older runs up to the current pipeline. If you've added steps to the end of the pipeline since a run was created, Complete adds them to the run and runs them, with the story so far as context. A Finalise step written before synopses and author's notes existed is also redone. The button names what it will add, e.g. *Complete (+ Finalise)*. Added steps use the run's own settings, genre guidance and background. Only steps after the run's last one can be added: a step inserted earlier in the pipeline can't be fitted into a conversation that has already moved past it.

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

When a run is created, its prompts, models and settings are rendered and stored with it. Editing the config later doesn't change existing runs, except for the steps that **Complete** adds.

Responses are cleaned of inline `<think>` / `<reasoning>` blocks. A step is retried (up to `content_retries` times) when the response:

- is shorter than `min_response_chars`,
- was cut off by `max_tokens`, or
- contains no text at all because the model used the whole budget on reasoning.

Each failed attempt's reason and token usage are recorded and shown in the Library's steps table.

Transient HTTP errors are retried with exponential backoff. 400, 401, 402, 403 and 404 errors fail immediately.

## Configuration

### `config.yaml`

- `models`: the model presets shown in the UI, keyed by OpenRouter model code. Each value holds extra model settings sent with every request to that model, for example `openrouter_reasoning: {enabled: false}` or `openrouter_provider: {...}`. You can also type any model code into the UI.

  Reasoning tokens count towards `max_tokens`. A reasoning model left on its default effort can spend the whole budget thinking and return little or no text, so the presets turn reasoning off where the model allows it, and otherwise use `effort: low`. A model code you type in yourself gets OpenRouter's defaults, so add an entry for it here if it reasons.
- `ui.theme`: the Gradio theme. Use a built-in name (`base`, `citrus`, `cyberpunk`, `default`, `ember`, `glass`, `mario`, `monochrome`, `neon`, `ocean`, `origin`, `soft`), a Hugging Face Hub theme as `owner/name`, or `null` for Gradio's default. An unknown name stops the app at startup.
- `generation`: run-wide defaults (chapters, words per chapter, temperature, min_p, max tokens, retries).
- `pipeline`: the ordered steps, keyed by step name. An empty value uses defaults. Each step can optionally set:
  - `prompt`: which prompt file to use (default: the step name)
  - `label`
  - `model`: this step's default model, used unless you override it in the UI
  - `temperature`, `min_p`, `max_tokens`, `min_response_chars`

  Exactly one step must have `type: chapters`. It expands into one turn per chapter.

  An optional `type: title` step, placed after the chapters, finalises the story. Its reply must contain four labelled sections: `Title:`, `Teaser:` (at most 280 characters), `Synopsis:` and `Author's notes:`. Each section runs to the next label, so the synopsis and notes can span several paragraphs. A reply that is missing a section or leaves one empty is retried, with the reason recorded. The parsed fields are stored on the run. The title and teaser are shown in the Library and used in the downloads, all four are in `metadata.json`, and the synopsis and author's notes feed **➕ Sequel**. The title step is judged on this format rather than on `min_response_chars`.

**Model priority per step:** UI per-step override, then the step's `model` in config, then the run's all-steps model.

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
| `{background_context}` | the background context entered in the UI, under a `Background context:` heading (empty if none) |
| `{genre_name}` | the selected genre |
| `{genre_guidance}` | the genre's guidance for *this prompt* (empty if none) |
| `{n_chapters}`, `{words_per_chapter}` | run settings |
| `{chapter_number}` | chapter prompts only |

Unknown placeholders and missing prompt files are reported at startup.

### Genres (`genres.yaml`)

Genres are keyed by name. Everything inside a genre is optional:

- `example` is an example story prompt. It pre-fills the story prompt field when you choose the genre. Switching genre swaps in the new example, unless you've written your own prompt.
- `background` pre-fills the background context field in the same way. The example stays in the story prompt field.
- `steps` maps prompt names to guidance text, which is injected into that prompt's `{genre_guidance}` slot. Guidance can target any stage, including individual chapter prompts and prompts you add yourself.

```yaml
Space Western:
  example: Captain, something's... moving in that crate we picked up.
  background: |
    The Outer Reach: water is currency and the Concord's law ends at the asteroid belt.
  steps:
    brainstorm: |
      Frontier justice among dust-blown colonies...
    critique: Avoid cowboy-in-space pastiche...
    chapter_last: Endings in this genre are earned and rarely clean...
```

The shipped examples are the EQ-Bench longform writing prompts.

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
