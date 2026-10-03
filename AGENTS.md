# Guidance for AI Agents

Private Python application (not a published library). Docs live in README.md only.

## Project Structure

- **Source**: `src/longform_writer/` (entry point: `cli.py`, script `longform-writer`)
- **Tests**: `tests/`, fixtures in `conftest.py`
- **Build**: uv + pyproject.toml, uv_build backend
- **Python**: 3.14, strict type checking

## How It Works

- A run is one replayed conversation: each pipeline step (`config.yaml`) sends
  `prompts/<name>.md` as the next user turn after all earlier turns. Steps and their rendered
  prompts are snapshotted per run at creation (`pipeline.plan_steps`), so config edits don't
  change existing runs; `pipeline.plan_completion` can only append trailing steps
- Prompt placeholders are whitelisted in `prompts.COMMON_PLACEHOLDERS` and validated at startup
- The `type: title` (Finalise) step's reply is parsed by `pipeline.parse_finalise`; keep it in
  sync with `prompts/title.md`
- Schema changes: bump `db.SCHEMA_VERSION`, add a `_MIGRATIONS` entry, and update `_SCHEMA`
  to match (a test compares migrated vs fresh)
- UI (`ui.py`, Gradio): `render` returns values positionally for `view_outputs`, and tests
  call handlers by function name via `handler(app, name)`; keep both in step when editing

## Quality Gates (Mandatory)

Run before committing:

```bash
prek run --all-files  # typecheck, lint, format
uv run pytest
```

Or individually: `uv run basedpyright`, `uv run ruff check`, `uv run ruff format --check`.
Auto-fix: `uv run ruff format && uv run ruff check --fix`.

## Conventions

- Line length 100; multi-line docstrings use D213 (summary on second line)
- Strict typing; avoid `# type: ignore`, prefer pyproject-level exemptions
- Use `TYPE_CHECKING` blocks to avoid circular imports
- Conventional commits: feat, fix, docs, chore, test, refactor, perf, style
- Tests: `test_<specific_behavior>`, grouped in classes where useful
- Version lives in pyproject.toml only
- Add dependencies with `uv add` (`uv add --group dev` for dev tools)
