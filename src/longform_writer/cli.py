"""Command-line entry point: load config and serve the Gradio UI."""

import argparse
import logging
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

from longform_writer.config import ConfigError, load_workspace

logger = logging.getLogger("longform_writer")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="longform-writer", description="Long-form story writing agent (web UI)."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="path to config.yaml"
    )
    parser.add_argument("--host", help="override server.host from config")
    parser.add_argument("--port", type=int, help="override server.port from config")
    parser.add_argument("--db", type=Path, help="override database_path from config")
    parser.add_argument(
        "--timings",
        action="store_true",
        help="print average model request times by step type, model and reasoning, then exit",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="publish the Library's stories to their password protected Cloudflare Pages site "
        "(config.yaml's `publish`), then exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    # a private local app: no usage telemetry to Hugging Face
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    args = parse_args(argv)
    # .env lives beside config.yaml; existing environment variables take precedence
    load_dotenv(args.config.resolve().parent / ".env")
    # OpenAI reasoning models don't take temperature; pydantic-ai drops it, and config.yaml
    # explains why, so the warning on every such request is just noise
    warnings.filterwarnings(
        "ignore", message=r"Sampling parameters .* are not supported when reasoning is enabled"
    )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        workspace = load_workspace(args.config)
    except ConfigError as e:
        raise SystemExit(str(e)) from e
    config = workspace.config
    if args.timings:
        from longform_writer.db import Repository
        from longform_writer.timings import format_timings

        path = args.db or config.database_path
        if not path.exists():  # Repository would create it
            raise SystemExit(f"No database at {path}")
        print(format_timings(Repository(path).request_timings()))
        return
    if args.publish:
        from longform_writer.db import Repository
        from longform_writer.publish import PublishError, publish_library

        path = args.db or config.database_path
        if not path.exists():  # Repository would create it
            raise SystemExit(f"No database at {path}")
        try:
            published = publish_library(Repository(path), config.publish, theme=config.ui.theme)
        except PublishError as e:
            raise SystemExit(str(e)) from e
        unconfirmed = "" if published.confirmed else " (its password isn't confirmed: see above)"
        print(f"Published to {published.url}{unconfirmed}")
        return
    api_key = os.environ.get(config.api_key_env)
    if not api_key:
        raise SystemExit(f"{config.api_key_env} is not set (add it to .env or the environment)")

    # imported late so `--help` and config errors stay fast
    from longform_writer.db import Repository
    from longform_writer.jobs import JobManager
    from longform_writer.llm import OpenRouterModels
    from longform_writer.ui import CSS, HEAD, build_app, resolve_theme

    try:
        theme = resolve_theme(config.ui.theme)
    except ValueError as e:
        raise SystemExit(f"Invalid ui.theme in {args.config}: {e}") from e

    repo = Repository(args.db or config.database_path)
    if failed := repo.fail_working_rounds():
        logger.info("Marked %d unfinished revision round(s) as failed", failed)
    if interrupted := repo.mark_stale_running_as_interrupted():
        logger.info(
            "Marked %d unfinished run(s) as interrupted; complete them from the UI", interrupted
        )
    models = OpenRouterModels(
        api_key,
        unforced_tool_choice=[
            m for m, forced in config.model_forced_tool_choice.items() if not forced
        ],
        record=repo.record_request,
    )
    jobs = JobManager(repo, models, max_concurrent=config.max_concurrent_runs)
    app = build_app(workspace, repo, jobs)
    try:
        app.launch(
            server_name=args.host or config.server.host,
            server_port=args.port or config.server.port,
            allowed_paths=[str(config.exports_dir)],
            css=CSS,
            head=HEAD,
            theme=theme,
        )
    finally:
        jobs.shutdown()
