"""
deslop's scanner (`deslop_vendor`), as the deslop editor style uses it.

It measures the fingerprints of LLM prose in a chapter (participial tails, flagged words, flat
rhythm, a model family's tells, ...) and quotes the sentences behind each flag. The editor
gets that report with the chapter, and its edits are scanned again: what they newly flag is
sent back to it once (`regressions`).
"""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from longform_writer.deslop_vendor import slop_scan

if TYPE_CHECKING:
    from collections.abc import Sequence

type Family = Literal["claude", "gpt", "gemini"]

# the scanner's thresholds for fiction (its other genres are chat, docs, essays and the like)
GENRE = "fiction"
# metrics left out: those for coding-agent and technical prose (its "profile B"), and those
# for documents (headings, formatting), replies (to a request) or with a baseline sample
_SKIPPED = frozenset(
    {"request_fit", "js_divergence", "unattested_bigrams", "wh_headings", "formatting"}
)
# the scanner points each flag at deslop's pattern catalog, which the editor doesn't have:
# prompts/editor_deslop.md explains the flags by name instead
_FIX_REF = re.compile(r"\s+-> fix: \S+(?: \S+)*$")
# what edits newly flag that's sent back to the editor: the checks whose direction held for
# every model deslop tested (its "durable" ones), and its lists of slop words and frames. The
# others (rhythm, punctuation, ...) move with small edits either way
_REGRESSIONS = frozenset(
    {
        *slop_scan.DURABLE,
        "echo_fragments",
        "flagged_vocab",
        "stock_phrases",
        "contrast_frames",
        "staged_reveals",
        "mannered_frames",
    }
)
# the families whose tells the scanner knows, as their models' names have them
_FAMILIES: tuple[Family, ...] = ("claude", "gpt", "gemini")


def model_family(model_id: str) -> Family | None:
    """
    The scanner's family for a model (whose tells it lists), from its name, if it has one.

    By name, not vendor: `google/gemma-*` isn't Gemini, nor are a vendor's other open models.
    """
    name = model_id.lower().rpartition("/")[2]
    return next((f for f in _FAMILIES if f in name), None)


def _metrics() -> list[str]:
    return [
        name
        for name, metric in slop_scan.METRICS.items()
        if metric.profile != "B" and name not in _SKIPPED
    ]


def _results(doc: slop_scan.Doc) -> dict[str, dict[str, Any]]:
    return {name: slop_scan.run_metric(name, doc) for name in _metrics()}


def _flags(results: dict[str, dict[str, Any]]) -> dict[str, str]:
    flags = {name: slop_scan.flag(name, result, GENRE) for name, result in results.items()}
    return {name: why for name, why in flags.items() if why}


def _tells(doc: slop_scan.Doc, family: Family | None, top: int = 12) -> list[dict[str, Any]]:
    if family is None:
        return []
    return slop_scan.own_family_tells(doc, family, top=top)


@dataclass(frozen=True)
class Scan:
    """A text as the scanner measured it: its metrics' results and flags."""

    doc: slop_scan.Doc
    results: dict[str, dict[str, Any]]
    flags: dict[str, str]


def scan(text: str) -> Scan:
    doc = slop_scan.Doc(text)
    results = _results(doc)
    return Scan(doc, results, _flags(results))


def report(text: str, family: Family | None) -> str:
    """
    The scanner's report on a chapter: each flag, with the sentences behind it.

    `family` is the writer's: its models' tells found in the chapter are listed too.
    """
    doc = slop_scan.Doc(text)
    results = _results(doc)
    flags = _flags(results)
    lines = [
        _FIX_REF.sub("", line)
        for line in slop_scan.agent_report(doc, results, {**flags}, None).split("\n")
    ]
    if tells := _tells(doc, family):
        lines.append(f"TELLS of {family} models (which wrote this chapter), with where they are:")
        lines.extend(
            f"  '{t['term']}' {t['ratio'] or 'inf'}x the human rate, in "
            + ", ".join(f"s{i}" for i in t["sentences"])
            for t in tells
        )
    return "\n".join(lines)


def regressions(before: Scan, after: str, families: Sequence[Family | None]) -> list[str]:
    """
    What edits made worse: checks newly flagged (`_REGRESSIONS`), echo fragments, tells added.

    `before` is the text as it was, scanned once for every reply checked against it.
    `families`: those whose tells to look for (the writer's, the editor's).
    """
    after_scan = scan(after)
    doc_before, doc_after = before.doc, after_scan.doc
    results_before, results_after = before.results, after_scan.results
    flags_before, flags_after = before.flags, after_scan.flags
    problems: list[str] = []
    for name, why in flags_after.items():
        if name in flags_before or name not in _REGRESSIONS:
            continue
        problem = f"newly flagged {name} ({why})"
        hits = cast("list[Any]", results_after[name].get("hits") or [])
        quoted = [
            doc_after.sentences[i][:150]
            for hit in hits[:2]
            for i in slop_scan.locate(doc_after, hit)[:1]
        ]
        problems.append(problem + "".join(f'\n  "{q}"' for q in quoted))
    echo_before = results_before["echo_fragments"].get("count") or 0
    echo_after = results_after["echo_fragments"].get("count") or 0
    if echo_after > echo_before and "echo_fragments" in flags_before:  # else flagged anew above
        problems.append(f"echo_fragments up from {echo_before} to {echo_after}")
    for family in dict.fromkeys(families):
        had = {t["term"] for t in _tells(doc_before, family, top=200)}
        if added := [t["term"] for t in _tells(doc_after, family, top=200) if t["term"] not in had]:
            problems.append(f"{family} tells added: " + ", ".join(f"'{t}'" for t in added[:12]))
    return problems
