"""Shard-by-shard version of the pipeline for the full corpus (millions of files).

Memory stays bounded by one shard plus the MinHash index, so it runs on a
modest machine; the full Sourcify `sources` table is 674 shards (~6.7M files).

  python -m contract_corpus.sharded annotate data/raw/sources/*.parquet --work data/work
  python -m contract_corpus.sharded dedup   --work data/work
  python -m contract_corpus.sharded finish  --work data/work --bench soleval=data/bench/soleval ...

Pass 1  annotate  per shard: unflatten, signals, hashes      -> work/parts/*.parquet
Pass 2  dedup     global: filters + exact/structural dedup in DuckDB, then
                  MinHash LSH over the survivors (content streamed shard by shard)
                                                                -> work/keep_ids.parquet
Pass 3  finish    per shard: decontamination, token counts, final drop_reason
                                                                -> work/final/*.parquet, stats.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from datasketch import MinHashLSH

from . import dedup, tokens
from .decontam import BenchmarkIndex
from .pipeline import MAX_CHARS, MIN_CHARS, annotate, explode, load

_BENCH: BenchmarkIndex | None = None


def _bench(code: str) -> dict:
    return _BENCH.check(code)


def cmd_annotate(inputs: list[str], work: Path, processes: int) -> None:
    out = work / "parts"
    out.mkdir(parents=True, exist_ok=True)
    for shard in inputs:
        dest = out / Path(shard).name
        if dest.exists():
            continue
        parts = explode(load([shard], None))
        with Pool(processes) as pool:
            sig = pool.imap(annotate, ((p["declared_path"], p["content"]) for p in parts), chunksize=256)
            for k, (p, s) in enumerate(zip(parts, sig)):
                p.update(s)
                p["part_id"] = f"{Path(shard).stem}:{k}"
                p["shard"] = Path(shard).name
        pq.write_table(pa.Table.from_pylist(parts), dest, compression="zstd")
        print(f"annotated {dest.name}: {len(parts)} parts", flush=True)


def cmd_dedup(work: Path, threshold: float, processes: int) -> None:
    parts = str(work / "parts" / "*.parquet")
    con = duckdb.connect()
    print(f"dedup: reading the part index from {len(list((work / 'parts').glob('*.parquet')))} shards...", flush=True)
    con.execute(f"""
      create table p as select part_id, shard, language, n_chars, licence_ok, natspec_funcs,
             exact_hash, struct_hash from read_parquet('{parts}')""")
    con.execute(f"""
      create table cand as
      with f as (select * from p where language in ('solidity','vyper')
                 and n_chars between {MIN_CHARS} and {MAX_CHARS} and licence_ok),
      e as (select *, row_number() over (partition by exact_hash
                 order by natspec_funcs desc, n_chars desc, part_id) rn from f),
      s as (select *, row_number() over (partition by struct_hash
                 order by natspec_funcs desc, n_chars desc, part_id) rn2 from e where rn = 1)
      select part_id, shard from s where rn2 = 1""")
    print(f"dedup: {con.execute('select count(*) from p').fetchone()[0]} parts indexed", flush=True)
    n_cand = con.execute("select count(*) from cand").fetchone()[0]
    print(f"after filters + exact/structural dedup: {n_cand} parts", flush=True)

    # Near-dup: stream content shard by shard, keep only MinHashes in memory.
    lsh = MinHashLSH(threshold=threshold, num_perm=dedup.NUM_PERM)
    dropped: list[str] = []
    shards = [r[0] for r in con.execute("select distinct shard from cand order by shard").fetchall()]
    for i, shard in enumerate(shards, 1):
        rows = con.execute(f"""select c.part_id, x.content from cand c join read_parquet('{work}/parts/{shard}') x
                               using (part_id) order by c.part_id""").fetchall()
        with Pool(processes) as pool:
            mhs = pool.map(dedup._mh_worker, [r[1] for r in rows], chunksize=64)
        for (pid, _), m in zip(rows, mhs):
            if m is None:
                continue
            if any(True for _ in lsh.query(m)):  # first seen is kept (shard order)
                dropped.append(pid)
            else:
                lsh.insert(pid, m)
        print(f"near-dup {i}/{len(shards)} {shard}: {len(dropped)} dropped so far", flush=True)
    con.execute("create table nd as select unnest(?::varchar[]) as part_id", [dropped])
    con.execute(f"copy (select part_id from cand anti join nd using (part_id)) to '{work}/keep_ids.parquet' (format parquet)")
    con.execute(f"copy (select part_id, 'near_dup' reason from nd) to '{work}/near_dup_ids.parquet' (format parquet)")


def cmd_finish(work: Path, bench_dirs: list[str], tokenizer: str | None, processes: int) -> None:
    global _BENCH
    _BENCH = BenchmarkIndex()
    bench_counts = {}
    for spec in bench_dirs:
        name, _, path = spec.partition("=")
        bench_counts[name] = _BENCH.add_dir(path, name)
    keep = set(pq.read_table(work / "keep_ids.parquet").column("part_id").to_pylist())
    near = set(pq.read_table(work / "near_dup_ids.parquet").column("part_id").to_pylist())
    out = work / "final"
    out.mkdir(exist_ok=True)
    funnel, lic, tok_total, n_kept, natspec_parts = Counter(), Counter(), 0, 0, 0
    for shard in sorted((work / "parts").glob("*.parquet")):
        rows = pq.read_table(shard).to_pylist()
        for r in rows:
            lic[r["licence_class"]] += 1
            if r["language"] not in ("solidity", "vyper"):
                r["drop_reason"] = "not_contract"
            elif r["n_chars"] < MIN_CHARS:
                r["drop_reason"] = "too_small"
            elif r["n_chars"] > MAX_CHARS:
                r["drop_reason"] = "too_large"
            elif not r["licence_ok"]:
                r["drop_reason"] = "licence"
            elif r["part_id"] in near:
                r["drop_reason"] = "near_dup"
            elif r["part_id"] not in keep:
                r["drop_reason"] = "exact_or_structural_dup"
            else:
                r["drop_reason"] = None
        live = [r for r in rows if r["drop_reason"] is None]
        if _BENCH.files and live:
            with Pool(processes) as pool:
                for r, b in zip(live, pool.map(_bench, [r["content"] for r in live], chunksize=64)):
                    r.update(b)
                    if b["contaminated"]:
                        r["drop_reason"] = "contaminated"
        for r in live:
            if r["drop_reason"] is None and r["library"]:
                r["drop_reason"] = "library"
        final = [r for r in rows if r["drop_reason"] in (None, "library")]
        if tokenizer and final:
            for r, n in zip(final, tokens.count([r["content"] for r in final], tokenizer)):
                r["n_tokens"] = n
        kept = [r for r in rows if r["drop_reason"] is None]
        n_kept += len(kept)
        tok_total += sum(r.get("n_tokens") or 0 for r in kept)
        natspec_parts += sum(1 for r in kept if r["natspec_funcs"] > 0)
        funnel.update(r["drop_reason"] or "kept" for r in rows)
        pq.write_table(pa.Table.from_pylist(final), out / shard.name, compression="zstd")
        print(f"finished {shard.name}: kept {len(kept)}", flush=True)
    stats = dict(funnel=dict(funnel.most_common()), kept_parts=n_kept, kept_tokens=tok_total or None,
                 kept_parts_with_natspec_func=natspec_parts, licence_class_all_parts=dict(lic.most_common()),
                 benchmarks_indexed=bench_counts)
    (work / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("annotate")
    a1.add_argument("inputs", nargs="+")
    a2 = sub.add_parser("dedup")
    a2.add_argument("--near-threshold", type=float, default=0.85)
    a3 = sub.add_parser("finish")
    a3.add_argument("--bench", action="append", default=[])
    a3.add_argument("--tokenizer", default=tokens.DEFAULT)
    for a in (a1, a2, a3):
        a.add_argument("--work", required=True)
        a.add_argument("--processes", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    work = Path(a.work)
    if a.cmd == "annotate":
        cmd_annotate(a.inputs, work, a.processes)
    elif a.cmd == "dedup":
        cmd_dedup(work, a.near_threshold, a.processes)
    else:
        cmd_finish(work, a.bench, a.tokenizer or None, a.processes)


if __name__ == "__main__":
    main()
