# longform-writer

An agent based on EQ-bench longform writing's methodology.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
prek install  # git hooks (uv tool install prek)
```

## Usage

```bash
uv run longform-writer
```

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
