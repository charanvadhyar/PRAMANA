"""Benchmark decontamination.

Every benchmark item (a whole contract, or a single target function for
function-level benchmarks such as SolEval) is cut into 13-gram token hashes
(comments stripped, identifiers kept). For each training document we compute:

  doc_overlap   fraction of the document's 13-grams that occur in any benchmark item
  item_cover    the highest fraction of any single benchmark item's 13-grams that
                the document contains (catches a short benchmark function hidden
                inside a long training file)
  struct_match  label of a benchmark item whose identifier-renamed token stream
                equals the document's (a renamed clone)

A document is contaminated if doc_overlap >= 0.5, item_cover >= 0.8 for an item
with at least MIN_ITEM_GRAMS grams, or struct_match is set. All three values are
kept per row so the paper can report the full distribution, not only the cut.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .normalize import lex, structural_hash

N = 13
MIN_ITEM_GRAMS = 20
DOC_FRAC = 0.5
ITEM_COVER = 0.8


def grams(code: str) -> set[int]:
    toks = lex(code, rename_identifiers=False)
    return {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + N]).encode(), digest_size=8).digest(), "big")
            for i in range(max(0, len(toks) - N + 1))}


class BenchmarkIndex:
    def __init__(self) -> None:
        self.labels: list[str] = []
        self.sizes: list[int] = []
        self.inv: dict[int, list[int]] = defaultdict(list)
        self.struct: dict[str, str] = {}

    @property
    def files(self) -> int:
        return len(self.labels)

    def add_dir(self, root: str | Path, name: str, exts=(".sol", ".rs", ".vy")) -> int:
        n = 0
        for p in sorted(Path(root).rglob("*")):
            if p.suffix in exts and p.is_file():
                self.add(p.read_text(errors="ignore"), f"{name}:{p.relative_to(root)}")
                n += 1
        return n

    def add(self, code: str, label: str) -> None:
        idx = len(self.labels)
        g = grams(code)
        self.labels.append(label)
        self.sizes.append(len(g))
        for h in g:
            self.inv[h].append(idx)
        if len(g) >= MIN_ITEM_GRAMS:
            self.struct[structural_hash(code)] = label

    def check(self, code: str) -> dict:
        g = grams(code)
        hits = Counter()
        in_bench = 0
        for h in g:
            items = self.inv.get(h)
            if items:
                in_bench += 1
                hits.update(items)
        doc_overlap = in_bench / len(g) if g else 0.0
        best_item, best_cover = None, 0.0
        for i, c in hits.items():
            if self.sizes[i] >= MIN_ITEM_GRAMS:
                cov = c / self.sizes[i]
                if cov > best_cover:
                    best_item, best_cover = self.labels[i], cov
        sm = self.struct.get(structural_hash(code))
        contaminated = doc_overlap >= DOC_FRAC or best_cover >= ITEM_COVER or sm is not None
        return dict(bench_overlap=round(doc_overlap, 4), bench_item_cover=round(best_cover, 4),
                    bench_item=best_item if best_cover >= ITEM_COVER else None,
                    bench_struct_match=sm, contaminated=contaminated)
