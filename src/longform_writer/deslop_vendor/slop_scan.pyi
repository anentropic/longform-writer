# Types for the parts of the vendored slop_scan.py that longform_writer.deslop uses (ours, not
# upstream's: keep in step with it when updating the vendored copy)
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

@dataclass
class Doc:
    raw: str
    text: str = ...
    paragraphs: list[str] = ...
    sentences: list[str] = ...
    words: list[str] = ...
    lines: list[str] = ...

@dataclass
class Metric:
    name: str
    layer: str
    profile: str
    description: str
    fn: Callable[[Doc], dict[str, Any]]
    key: str
    warn_above: float | None = ...
    warn_below: float | None = ...

METRICS: dict[str, Metric]
DURABLE: list[str]

def run_metric(
    name: str,
    d: Doc,
    baseline: Doc | None = ...,
    impl: dict[str, Callable[[Doc], dict[str, Any]]] | None = ...,
    prompt: str | None = ...,
) -> dict[str, Any]: ...
def flag(name: str, result: dict[str, Any], genre: str | None) -> str | None: ...
def locate(d: Doc, hit: object) -> list[int]: ...
def own_family_tells(d: Doc, family: str, top: int = ...) -> list[dict[str, Any]]: ...
def agent_report(
    d: Doc,
    results: dict[str, dict[str, Any]],
    flags: dict[str, str | None],
    self_family: str | None,
    max_hits: int = ...,
) -> str: ...
