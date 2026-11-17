# Vendored: deslop's scanner

From [etodanik/deslop](https://github.com/etodanik/deslop) at commit
`a3260a6e7d2e9836673257b761c4824b5c80bb34` (2026-11-17), used by `longform_writer.deslop` for
the deslop editor style. Only what the scanner needs is copied:

- `slop_scan.py`: `scripts/slop_scan.py`, MIT (`LICENSE.md`, Danny Povolotski). One change:
  `LEXICON_PATH` points beside this file rather than at `../references/data/`.
- `graphite_tells_lexicon.json`: `references/data/graphite_tells_lexicon.json`, derived from
  Graphite's "AI Tells" (2026), https://graphite.io/five-percent/research/ai-tells, under
  CC BY 4.0 (a trailing newline added).

It's standard library only, and is excluded from ruff and basedpyright: keep it as upstream
has it, so it can be updated by copying the files again. Call it only through
`longform_writer.deslop`.
