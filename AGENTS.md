# Guidance for AI Agents

Private Python application (not a published library). Docs live in README.md only.

## Project Structure

- **Source**: `src/longform_writer/` (entry point: `cli.py`, script `longform-writer`)
- **Tests**: `tests/`, fixtures in `conftest.py`
- **Build**: uv + pyproject.toml, uv_build backend
- **Python**: 3.14, strict type checking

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
