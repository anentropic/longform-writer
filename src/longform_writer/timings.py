"""The `--timings` report: how long model requests take, by step type, model and reasoning."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_HEADERS = ("model", "reasoning", "words", "requests", "avg", "min", "max")
_GROUP_TITLES = {
    "planning": "Planning steps",
    "chapter": "Chapter steps",
    "other": "Other steps (Finalise, lore)",
}


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


def format_timings(rows: Sequence[Mapping[str, Any]]) -> str:
    """The rows of `Repository.request_timings` as one table per group."""
    if not rows:
        return "No timed requests yet."
    sections: list[str] = []
    for group, title in _GROUP_TITLES.items():
        table = [
            (
                str(row["model_id"]),
                str(row["effort"] or "default"),
                str(row["words"] or "-"),
                str(row["requests"]),
                _seconds(row["avg_ms"]),
                _seconds(row["min_ms"]),
                _seconds(row["max_ms"]),
            )
            for row in rows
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
