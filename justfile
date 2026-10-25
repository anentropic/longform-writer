# longform-writer tasks. Run `just` to list recipes.

set positional-arguments

db := "data/longform.db"

# List available recipes
default:
    @just --list --unsorted

# Install dependencies and git hooks; create .env from the example if missing
setup:
    uv sync --dev
    uv tool install prek
    prek install
    @test -f .env || (cp .env.example .env && echo "Created .env — set OPENROUTER_API_KEY")

# Run the web UI (extra args are passed through, e.g. `just serve --port 8000`)
serve *args:
    uv run longform-writer "$@"

# Run the web UI and open it in the browser
open port="7860":
    (sleep 3 && open "http://127.0.0.1:{{port}}") &
    uv run longform-writer --port {{port}}

# Publish the Library's stories to their password protected Cloudflare Pages site (see `publish` in config.yaml)
publish:
    uv run longform-writer --publish

# Run the tests (extra args are passed to pytest, e.g. `just test -k pipeline`)
test *args:
    uv run pytest "$@"

# Run tests with a coverage report
cov:
    uv run pytest --cov=longform_writer --cov-report=term-missing

# Type check
typecheck:
    uv run basedpyright

# Lint and check formatting
lint:
    uv run ruff check
    uv run ruff format --check

# Auto-format and apply lint fixes
fix:
    uv run ruff format
    uv run ruff check --fix

# All quality gates (as required before committing)
check:
    prek run --all-files
    uv run pytest

# Show OpenRouter pricing for the models in config.yaml
pricing config="config.yaml":
    uv run python scripts/model_pricing.py {{config}}

# List runs in the database (status, progress, genre, model)
runs:
    @sqlite3 -header -column {{db}} "SELECT substr(id, 1, 8) AS id, datetime(created_at, 'localtime') AS created, status, (SELECT COUNT(*) FROM steps WHERE run_id = runs.id AND status = 'done') || '/' || (SELECT COUNT(*) FROM steps WHERE run_id = runs.id) AS progress, genre_name AS genre, CASE WHEN planner_model = writer_model THEN writer_model ELSE planner_model || ' / ' || writer_model END AS model FROM runs ORDER BY created_at DESC"

# Open a SQLite shell on the database
db:
    sqlite3 {{db}}

# Delete generated export files (they are regenerated on demand)
clean-exports:
    rm -rf data/exports

# Delete ALL runs: database and exports (asks for confirmation)
[confirm("Delete the database and all exports? This cannot be undone.")]
reset:
    rm -f {{db}} {{db}}-wal {{db}}-shm
    rm -rf data/exports

# Sum each run's model requests: how many, tokens, and cost in OpenRouter credits
costs:
    @sqlite3 -header -column {{db}} "SELECT substr(r.run_id, 1, 8) AS run, COALESCE(NULLIF(u.custom_title, ''), NULLIF(u.title, ''), NULLIF(substr(trim(u.story_prompt, ' ' || char(9) || char(10) || char(13)), 1, MIN(40, instr(trim(u.story_prompt, ' ' || char(9) || char(10) || char(13)) || char(10), char(10)) - 1)), ''), '(deleted)') AS title, COUNT(*) AS requests, SUM(r.status != 'ok') AS failed, SUM(r.input_tokens) AS input, SUM(r.cache_read_tokens) AS cached, SUM(r.output_tokens) AS output, SUM(r.reasoning_tokens) AS reasoning, printf('%.4f', SUM(r.cost)) AS cost, datetime(MIN(r.started_at), 'localtime') AS started FROM model_requests r LEFT JOIN runs u ON u.id = r.run_id GROUP BY r.run_id ORDER BY MIN(r.started_at) DESC"

# Average model request times by step type, model and reasoning (chapters also by word count)
timings:
    uv run longform-writer --timings
