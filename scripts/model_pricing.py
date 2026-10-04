"""Print OpenRouter's pricing for the models in config.yaml (run via `just pricing`)."""

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, cast

from longform_writer.config import load_config

MODELS_URL = "https://openrouter.ai/api/v1/models"

# (input, output) tokens from a real 16-chapter story (1000 words each), uncached; prompt
# caching can cut the input cost a lot.
# Writing it: every step replays the conversation so far, so input dwarfs output.
WRITE_TOKENS = (534_000, 42_000)
# An editor pass over it: one call per chapter, with the plan and recent chapters as context.
EDITOR_TOKENS = (173_000, 9_500)


def configured_models(config_path: Path) -> list[str]:
    """Model ids the config mentions: presets, then the default, editor and step models."""
    config = load_config(config_path)
    ids = [
        *config.models,
        config.planner_model,
        config.writer_model,
        *([config.editor.model] if config.editor.model else []),
        *(step.config.model for step in config.steps if step.config.model),
    ]
    return list(dict.fromkeys(ids))


def fetch_models() -> dict[str, dict[str, Any]]:
    with urllib.request.urlopen(MODELS_URL, timeout=30) as response:  # noqa: S310 (fixed https URL)
        data = cast("dict[str, Any]", json.load(response))
    return {m["id"]: m for m in cast("list[dict[str, Any]]", data["data"])}


def per_million(pricing: dict[str, Any], key: str) -> float | None:
    """A per-token price string as dollars per million tokens, or None if not listed."""
    value = pricing.get(key)
    if value in (None, ""):
        return None
    return float(value) * 1_000_000


def estimate(prompt: float | None, completion: float | None, tokens: tuple[int, int]) -> str:
    """The cost of `tokens` (input, output) at per-million prices, to the cent."""
    if prompt is None or completion is None:
        return money(None)
    cost = (prompt * tokens[0] + completion * tokens[1]) / 1_000_000
    return money(cost) if cost < 0.01 else f"${cost:,.2f}"


def money(value: float | None) -> str:
    """Dollars to at least 2 decimal places, 3 when that's what shows a small price."""
    if value is None:
        return "—"
    if value == 0:
        return "free"
    cents = f"{value:,.2f}"
    return f"${cents}" if round(value, 2) == round(value, 3) else f"${value:,.3f}"


def rows(model_ids: list[str], catalogue: dict[str, dict[str, Any]]) -> list[list[str]]:
    table: list[list[str]] = []
    for model_id in model_ids:
        model = catalogue.get(model_id)
        if model is None:
            table.append([model_id, *["?"] * 7])
            continue
        pricing = cast("dict[str, Any]", model.get("pricing") or {})
        prompt = per_million(pricing, "prompt")
        completion = per_million(pricing, "completion")
        context = model.get("context_length")
        table.append(
            [
                model_id,
                money(prompt),
                money(completion),
                money(per_million(pricing, "input_cache_read")),
                money(per_million(pricing, "input_cache_write")),
                f"{context // 1000:,}K" if isinstance(context, int) else "—",
                estimate(prompt, completion, WRITE_TOKENS),
                estimate(prompt, completion, EDITOR_TOKENS),
            ]
        )
    return table


def render(table: list[list[str]]) -> str:
    headers = [
        "Model",
        "In $/M",
        "Out $/M",
        "Cache read",
        "Cache write",
        "Context",
        "~Write",
        "~Editor",
    ]
    widths = [max(len(row[i]) for row in [headers, *table]) for i in range(len(headers))]

    def line(cells: list[str]) -> str:
        # model left-aligned, numbers right-aligned
        return "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()

    rule = "  ".join("-" * width for width in widths)
    return "\n".join([line(headers), rule, *(line(row) for row in table)])


def main() -> None:
    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    model_ids = configured_models(config_path)
    catalogue = fetch_models()
    print(render(rows(model_ids, catalogue)))
    if missing := [m for m in model_ids if m not in catalogue]:
        print(f"\n? Not found on OpenRouter (check the model code): {', '.join(missing)}")
    print(
        f"\nPrices in USD per million tokens, from {MODELS_URL}.\n"
        f"Estimates for a 16-chapter story, uncached: ~Write writes it ({tokens(WRITE_TOKENS)}), "
        f"~Editor runs the editor over it ({tokens(EDITOR_TOKENS)})."
    )


def tokens(counts: tuple[int, int]) -> str:
    return f"{counts[0] // 1000}K in, {counts[1] / 1000:g}K out"


if __name__ == "__main__":
    main()
