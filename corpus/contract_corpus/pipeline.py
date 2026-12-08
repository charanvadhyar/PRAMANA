"""End-to-end curation of raw contract sources into a training pool.

Input : Parquet files with at least `content` (Sourcify v2 `sources` shards work as-is;
        `source_hash` is kept for provenance when present).
Output: parts.parquet   one row per (file, flattened part) with every signal and a
                        `drop_reason` (null = kept in the training pool)
        stats.json      the funnel, licence mix, token totals, version mix

Order of filters (first failing reason is recorded):
  not_contract -> too_small / too_large -> licence -> exact_dup -> structural_dup
  -> near_dup -> contaminated -> library (kept as a separate pool, not training code)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from . import dedup, licence, meta, normalize, tokens
from .decontam import BenchmarkIndex
from .flatten import library_of, split_flattened

MIN_CHARS, MAX_CHARS = 200, 400_000
_BENCH: BenchmarkIndex | None = None


def _bench_check(code: str) -> dict:
    return _BENCH.check(code)


def load(inputs: list[str], limit: int | None) -> list[dict]:
    files = ", ".join(f"'{p}'" for p in inputs)
    cols = duckdb.sql(f"describe select * from read_parquet([{files}])").fetchall()
    has_hash = any(c[0] == "source_hash" for c in cols)
    sel = "hex(source_hash) as source_hash, content" if has_hash else "null as source_hash, content"
    q = f"select {sel} from read_parquet([{files}], filename=true) where content is not null"
    if limit:
        q += f" limit {limit}"
    return [dict(source_hash=h, content=c) for h, c in duckdb.sql(q).fetchall()]


def explode(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        parts = split_flattened(r["content"])
        for k, (path, body) in enumerate(parts):
            out.append(dict(source_hash=r["source_hash"], part_idx=k, n_parts=len(parts),
                            declared_path=path, content=body))
    return out


def annotate(args: tuple[str | None, str]) -> dict:
    """Signals for one part. Takes (declared_path, content) and returns only the
    new fields, so workers never send file contents back to the parent."""
    path, c = args
    p: dict = {"declared_path": path}
    p["language"] = normalize.language(c)
    li = licence.detect(c)
    p.update(spdx_ids=li.spdx_ids, licence_src=li.licence_src, licence_class=li.licence_class,
             licence_ok=li.licence_ok)
    p["library"] = library_of(p["declared_path"], c)
    p["pragma"], p["solc_minor"] = meta.solidity_version(c)
    p["oz_version"] = meta.oz_version(c)
    p["oz_import_major"] = meta.oz_import_major(c)
    p["n_funcs"], p["natspec_funcs"] = meta.natspec_stats(c)
    p["kinds"] = meta.kinds(c)
    p["n_chars"] = len(c)
    p["exact_hash"] = normalize.exact_hash(c)
    p["struct_hash"] = normalize.structural_hash(c)
    del p["declared_path"]
    return p


def run(inputs: list[str], out_dir: str, bench_dirs: list[str], limit: int | None,
        near_threshold: float, processes: int, tokenizer: str | None) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = load(inputs, limit)
    parts = explode(files)
    from multiprocessing import Pool
    with Pool(processes) as pool:
        sig = pool.imap(annotate, ((p["declared_path"], p["content"]) for p in parts), chunksize=256)
        for p, s in zip(parts, sig):
            p.update(s)
    for p in parts:
        p["drop_reason"] = None

    def drop(pred, reason):
        for p in parts:
            if p["drop_reason"] is None and pred(p):
                p["drop_reason"] = reason

    drop(lambda p: p["language"] not in ("solidity", "vyper"), "not_contract")
    drop(lambda p: p["n_chars"] < MIN_CHARS, "too_small")
    drop(lambda p: p["n_chars"] > MAX_CHARS, "too_large")
    drop(lambda p: not p["licence_ok"], "licence")

    live = [p for p in parts if p["drop_reason"] is None]
    for col, reason in (("exact_hash", "exact_dup"), ("struct_hash", "structural_dup")):
        keep = dedup.pick_representatives(live, col)
        for i, p in enumerate(live):
            if i not in keep:
                p["drop_reason"] = reason
        live = [p for p in live if p["drop_reason"] is None]

    clusters = dedup.near_duplicate_clusters([p["content"] for p in live], near_threshold, processes)
    for p, c in zip(live, clusters):
        p["near_cluster"] = c
    keep = dedup.pick_representatives(live, "near_cluster")
    for i, p in enumerate(live):
        if i not in keep:
            p["drop_reason"] = "near_dup"

    global _BENCH
    _BENCH = BenchmarkIndex()
    bench_counts = {}
    for spec in bench_dirs:
        name, _, path = spec.partition("=")
        bench_counts[name] = _BENCH.add_dir(path, name)
    if _BENCH.files:
        todo = [i for i, p in enumerate(parts) if p["drop_reason"] is None]
        with Pool(processes) as pool:  # fork start method shares the index
            res = pool.map(_bench_check, [parts[i]["content"] for i in todo], chunksize=64)
        for i, r in zip(todo, res):
            parts[i].update(r)
    drop(lambda p: p.get("contaminated"), "contaminated")
    drop(lambda p: p["library"] is not None, "library")

    if tokenizer:
        kept_idx = [i for i, p in enumerate(parts) if p["drop_reason"] in (None, "library")]
        counts = tokens.count([parts[i]["content"] for i in kept_idx], tokenizer)
        for i, n in zip(kept_idx, counts):
            parts[i]["n_tokens"] = n

    cols = ["source_hash", "part_idx", "n_parts", "declared_path", "language", "spdx_ids", "licence_src",
            "licence_class", "licence_ok", "library", "pragma", "solc_minor", "oz_version", "oz_import_major",
            "n_funcs", "natspec_funcs", "kinds", "n_chars", "n_tokens", "exact_hash", "struct_hash",
            "near_cluster", "bench_overlap", "bench_item_cover", "bench_item", "bench_struct_match",
            "drop_reason", "content"]
    table = pa.Table.from_pylist([{c: p.get(c) for c in cols} for p in parts])
    pq.write_table(table, out / "parts.parquet", compression="zstd")

    stats = summarize(files, parts, bench_counts, time.time() - t0)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def summarize(files, parts, bench_counts, secs) -> dict:
    kept = [p for p in parts if p["drop_reason"] is None]
    lib = [p for p in parts if p["drop_reason"] == "library"]
    funnel = Counter(p["drop_reason"] or "kept" for p in parts)
    tok = [p.get("n_tokens") for p in kept if p.get("n_tokens") is not None]
    nf = sum(p["n_funcs"] for p in kept)
    nd = sum(p["natspec_funcs"] for p in kept)
    return {
        "input_files": len(files),
        "parts_after_unflatten": len(parts),
        "funnel": dict(funnel.most_common()),
        "kept_parts": len(kept),
        "library_pool_parts": len(lib),
        "licence_class_all_parts": dict(Counter(p["licence_class"] for p in parts).most_common()),
        "licence_class_contract_parts": dict(Counter(p["licence_class"] for p in parts if p["language"] in ("solidity", "vyper")).most_common()),
        "kept_chars": sum(p["n_chars"] for p in kept),
        "kept_tokens": sum(tok) if tok else None,
        "kept_tokens_median_per_part": sorted(tok)[len(tok) // 2] if tok else None,
        "library_pool_tokens": sum(p.get("n_tokens") or 0 for p in lib) or None,
        "kept_functions": nf,
        "kept_functions_with_natspec": nd,
        "kept_solc_minor": dict(Counter(p["solc_minor"] for p in kept).most_common(10)),
        "kept_oz_import_major": dict(Counter(p["oz_import_major"] for p in kept if p["oz_import_major"]).most_common()),
        "kept_parts_with_natspec_func": sum(1 for p in kept if p["natspec_funcs"] > 0),
        "benchmarks_indexed": bench_counts,
        "contaminated_parts": funnel.get("contaminated", 0),
        "contaminated_by_benchmark": dict(Counter(
            (p.get("bench_item") or p.get("bench_struct_match") or "doc_overlap").split(":")[0]
            for p in parts if p["drop_reason"] == "contaminated").most_common()),
        "contaminated_that_were_library": sum(1 for p in parts if p["drop_reason"] == "contaminated" and p["library"]),
        "seconds": round(secs, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Curate raw smart-contract sources into a training pool.")
    ap.add_argument("inputs", nargs="+", help="Parquet files with a `content` column")
    ap.add_argument("--out", default="out")
    ap.add_argument("--bench", action="append", default=[], help="name=dir of benchmark files to decontaminate against")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--near-threshold", type=float, default=0.85)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--tokenizer", default=tokens.DEFAULT, help="HF repo for tokenizer.json, or '' to skip")
    a = ap.parse_args(argv)
    s = run(a.inputs, a.out, a.bench, a.limit, a.near_threshold, a.processes, a.tokenizer or None)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
