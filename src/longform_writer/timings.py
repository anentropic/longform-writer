"""The `--timings` report: how long model requests take, by step type, model and reasoning."""

import json
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_HEADERS = ("model", "reasoning", "words", "requests", "avg", "min", "max")
_GROUP_TITLES = {
    "planning": "Planning steps",
    "chapter": "Chapter steps",
    "other": "Other steps (Finalise, lore)",
}


def reasoning_sent(reasoning_json: str | None) -> str:
    """What a request's `openrouter_reasoning` setting asked for, as `llm.reasoning_label` says."""
    if not reasoning_json:
        return "model default"
    reasoning = json.loads(reasoning_json)
    if not isinstance(reasoning, dict):
        return "model default"
    sent = cast("dict[str, Any]", reasoning)
    if "effort" in sent:
        return str(sent["effort"])
    if "max_tokens" in sent:
        return f"{sent['max_tokens']} tokens"
    if sent.get("enabled") is False:
        return "none"
    return "model default"


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


def _merged(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows of `Repository.request_timings` with the same labels together, in report order."""
    merged: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        group = str(row["group"])
        label = reasoning_sent(row["reasoning"])
        words = row["words"] if row["words"] is not None else 0  # 0: not known, sorts first
        found = merged.setdefault(
            (group, str(row["model_id"]), label, words),
            {"requests": 0, "total_ms": 0, "min_ms": row["min_ms"], "max_ms": row["max_ms"]},
        )
        found["requests"] += row["requests"]
        found["total_ms"] += row["total_ms"]
        found["min_ms"] = min(found["min_ms"], row["min_ms"])
        found["max_ms"] = max(found["max_ms"], row["max_ms"])
    return [
        {"group": g, "model_id": m, "reasoning": r, "words": w, **found}
        for (g, m, r, w), found in sorted(merged.items())
    ]


def format_timings(rows: Sequence[Mapping[str, Any]]) -> str:
    """The rows of `Repository.request_timings` as one table per group."""
    if not rows:
        return "No timed requests yet."
    merged = _merged(rows)
    sections: list[str] = []
    for group, title in _GROUP_TITLES.items():
        table = [
            (
                row["model_id"],
                row["reasoning"],
                str(row["words"] or "?") if group == "chapter" else "-",
                str(row["requests"]),
                _seconds(row["total_ms"] / row["requests"]),
                _seconds(row["min_ms"]),
                _seconds(row["max_ms"]),
            )
            for row in merged
            if row["group"] == group
        ]
        if not table:
            continue
        widths = [
            max(len(cell) for cell in column) for column in zip(_HEADERS, *table, strict=True)
        ]
        lines = [
            "  ".join(
                cell.ljust(w) if i < 3 else cell.rjust(w)
                for i, (cell, w) in enumerate(zip(line, widths, strict=True))
            ).rstrip()
            for line in (_HEADERS, *table)
        ]
        sections.append("\n".join([title, *lines]))
    return "\n\n".join(sections)
