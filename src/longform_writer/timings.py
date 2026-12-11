"""The `--timings` report: how long model requests take, by step type, model and reasoning."""

import json
from typing import TYPE_CHECKING, NamedTuple

from longform_writer.llm import reasoning_level

if TYPE_CHECKING:
    from collections.abc import Sequence

    from longform_writer.domain import TimingGroup, TimingRow

_HEADERS = ("model", "reasoning", "words", "requests", "avg", "min", "max")
_GROUP_TITLES: dict[TimingGroup, str] = {
    "planning": "Planning steps",
    "chapter": "Chapter steps",
    "other": "Other steps (Finalise, lore)",
}


def reasoning_sent(reasoning_json: str | None) -> str:
    """What a request's `openrouter_reasoning` setting asked for, as `llm.reasoning_label` says."""
    return reasoning_level(json.loads(reasoning_json) if reasoning_json else None) or (
        "model default"
    )


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.1f}s"


class _Line(NamedTuple):
    """A line of the report: the requests of rows with the same labels, together."""

    group: TimingGroup
    model_id: str
    reasoning: str  # as `reasoning_sent` labels it
    words: int  # 0: not known (or not a chapter), sorted first
    requests: int
    total_ms: int
    min_ms: int
    max_ms: int


def _merged(rows: Sequence[TimingRow]) -> list[_Line]:
    """Rows of `Repository.request_timings` with the same labels together, in report order."""
    merged: dict[tuple[TimingGroup, str, str, int], _Line] = {}
    for row in rows:
        key = (row.group, row.model_id, reasoning_sent(row.reasoning), row.words or 0)
        line = merged.get(key)
        merged[key] = (
            _Line(*key, row.requests, row.total_ms, row.min_ms, row.max_ms)
            if line is None
            else line._replace(
                requests=line.requests + row.requests,
                total_ms=line.total_ms + row.total_ms,
                min_ms=min(line.min_ms, row.min_ms),
                max_ms=max(line.max_ms, row.max_ms),
            )
        )
    return [merged[key] for key in sorted(merged)]


def format_timings(rows: Sequence[TimingRow]) -> str:
    """The rows of `Repository.request_timings` as one table per group."""
    if not rows:
        return "No timed requests yet."
    merged = _merged(rows)
    sections: list[str] = []
    for group, title in _GROUP_TITLES.items():
        table = [
            (
                line.model_id,
                line.reasoning,
                str(line.words or "?") if group == "chapter" else "-",
                str(line.requests),
                _seconds(line.total_ms / line.requests),
                _seconds(line.min_ms),
                _seconds(line.max_ms),
            )
            for line in merged
            if line.group == group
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
