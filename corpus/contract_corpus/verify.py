"""Verification gate and function-level pair builder (pipeline steps 5 and 6).

Every kept file came from a contract that Sourcify verified, so its exact compilation
(all source files with their original paths, compiler version, settings) is known.
We recompile that compilation, keep only what type-checks, and cut function-level
pairs from the compiler's AST: context (the contract with one function body removed),
spec (the function's NatSpec, or an LLM-written spec), and the reference body.
The same recompile-with-a-spliced-body check verifies model outputs later.

  python -m contract_corpus.verify link    --work W        # pick compilations, fetch settings
  python -m contract_corpus.verify sources --work W --raw '/content/raw/*.parquet'
  python -m contract_corpus.verify pairs   --work W [--limit 50000]
  python -m contract_corpus.verify audit   --work W --out W/audit [--spec-runs haiku sonnet]
  python -m contract_corpus.verify spec-requests --work W --out requests.jsonl --model claude-haiku-5-5 [--limit N]
  python scripts/batch_specs.py submit requests.jsonl ...      # Anthropic Message Batches (see script)
  python -m contract_corpus.verify spec-ingest   --work W results.jsonl --name haiku
  python -m contract_corpus.verify sft     --work W --out W/sft [--spec-run haiku]

Outputs live in W/verify/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import subprocess
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .normalize import exact_hash

EXPORT = "https://export.sourcify.dev/"
HOLE = "{ /* FILL_ME */ }"
MIN_SOLC = (0, 4, 11)            # first release with --standard-json
MAX_CONTEXT_CHARS = 24_000       # roughly 6K tokens
BODY_LINES = (3, 120)
SYSTEM = ("You are Pramana, a Solidity engineer. Implement the requested function so that it "
          "meets the specification and compiles in the given contract.")


# --------------------------------------------------------------------------- compile

def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.match(r"(\d+)\.(\d+)\.(\d+)", v).groups())


def solc_path(version: str) -> str | None:
    """Path to a solc binary for '0.8.7+commit.e28d00a7' (installed on demand)."""
    import solcx
    from solcx.install import get_executable
    v = version.split("+")[0]
    if "nightly" in version or _vtuple(v) < MIN_SOLC:
        return None
    try:
        return str(get_executable(v))
    except Exception:
        try:
            solcx.install_solc(v)
            return str(get_executable(v))
        except Exception:
            return None


def settings_for_ast(raw: str | dict | None) -> dict:
    """Keep only what affects type checking; ask for the AST and nothing else."""
    s = json.loads(raw) if isinstance(raw, str) else (raw or {})
    out = {k: s[k] for k in ("evmVersion", "remappings") if s.get(k)}
    out["outputSelection"] = {"*": {"": ["ast"]}}
    return out


def compile_sources(version: str, sources: dict[str, str], settings: dict, timeout: int = 180) -> dict:
    """Run solc --standard-json. Returns {ok, error, output}."""
    exe = solc_path(version)
    if exe is None:
        return dict(ok=False, error="unsupported_compiler", output=None)
    inp = dict(language="Solidity", sources={p: {"content": c} for p, c in sources.items()}, settings=settings)
    try:
        r = subprocess.run([exe, "--standard-json"], input=json.dumps(inp), capture_output=True,
                           text=True, timeout=timeout)
        out = json.loads(r.stdout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error="timeout", output=None)
    except Exception as e:  # crash, bad JSON
        return dict(ok=False, error=f"solc_failed: {e}"[:300], output=None)
    errs = [e for e in out.get("errors", []) if e.get("severity") == "error"]
    if errs:
        return dict(ok=False, error=(errs[0].get("formattedMessage") or errs[0].get("message", ""))[:500], output=out)
    return dict(ok=True, error=None, output=out)


def splice(content: str, start: int, length: int, new: str) -> str:
    """Replace bytes [start, start+length) of content (solc offsets are UTF-8 bytes)."""
    b = content.encode()
    return (b[:start] + new.encode() + b[start + length:]).decode()


# --------------------------------------------------------------------------- AST -> pairs

def _src(node: dict) -> tuple[int, int]:
    s, l, _ = node["src"].split(":")
    return int(s), int(l)


def _doc(fn: dict) -> str | None:
    d = fn.get("documentation")
    text = d.get("text") if isinstance(d, dict) else d
    if not text:
        return None
    text = "\n".join(line.strip() for line in text.strip().splitlines()).strip()
    return text if len(re.sub(r"@\w+", "", text).strip()) >= 15 else None


def extract_pairs(ast: dict, content: str, meta: dict, kept_parts: list[str] | None = None) -> list[dict]:
    """Cut one pair per implemented function/constructor of each contract or library.

    meta carries provenance copied into every row (compilation_id, path, version, ...).
    kept_parts: for flattened files, the kept part texts; a function must lie in one.
    """
    if not isinstance(ast, dict) or ast.get("nodeType") != "SourceUnit":
        return []
    b = content.encode()
    header = "\n".join(b[slice(*(lambda s, l: (s, s + l))(*_src(n)))].decode()
                       for n in ast.get("nodes", []) if n.get("nodeType") in ("PragmaDirective", "ImportDirective"))
    rows = []
    for c in ast.get("nodes", []):
        if c.get("nodeType") != "ContractDefinition" or c.get("contractKind") not in ("contract", "library"):
            continue
        cs, cl = _src(c)
        for fn in c.get("nodes", []):
            if fn.get("nodeType") != "FunctionDefinition":
                continue
            kind = fn.get("kind") or ("constructor" if fn.get("isConstructor") else "function")
            body = fn.get("body")
            if kind not in ("function", "constructor") or not fn.get("implemented") or not body:
                continue
            fs, fl = _src(fn)
            bs, bl = _src(body)
            try:
                body_txt = b[bs:bs + bl].decode()
                fn_txt = b[fs:fs + fl].decode()
                context = b[cs:bs].decode() + HOLE + b[bs + bl:cs + cl].decode()
                signature = b[fs:bs].decode().strip()
            except UnicodeDecodeError:
                continue
            n_lines = body_txt.count("\n") + 1
            if not BODY_LINES[0] <= n_lines <= BODY_LINES[1]:
                continue
            context = (header + "\n\n" + context).strip()
            if len(context) > MAX_CONTEXT_CHARS:
                continue
            if kept_parts is not None and not any(fn_txt in p for p in kept_parts):
                continue
            name = fn.get("name") or kind
            pid = hashlib.sha1(f"{meta.get('compilation_id')}|{meta.get('path')}|{fs}".encode()).hexdigest()[:16]
            rows.append(dict(
                pair_id=pid, **meta, contract=c.get("name"), contract_kind=c.get("contractKind"),
                function=name, kind=kind, visibility=fn.get("visibility"),
                mutability=fn.get("stateMutability") or ("view" if fn.get("constant") else None),
                signature=signature, natspec=_doc(fn), context=context, body=body_txt,
                body_start=bs, body_len=bl, body_lines=n_lines, body_hash=exact_hash(body_txt)))
    return rows


# --------------------------------------------------------------------------- link

def _keys(table: str) -> list[str]:
    keys, marker = [], ""
    while True:
        xml = urllib.request.urlopen(f"{EXPORT}?prefix=v2/{table}/" + (f"&marker={marker}" if marker else ""),
                                     timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+\.parquet)</Key>", xml)
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        if not m or "<IsTruncated>true" not in xml:
            return keys
        marker = m.group(1)


def cmd_link(work: Path, max_sources: int) -> None:
    v = work / "verify"
    (v / "ccs").mkdir(parents=True, exist_ok=True)
    for k in _keys("compiled_contracts_sources"):  # ~2 GB, maps compilation <-> source file
        dest = v / "ccs" / Path(k).name
        if not dest.exists():
            urllib.request.urlretrieve(EXPORT + k, dest)
    con = duckdb.connect()
    con.execute(f"""create table kept as select distinct source_hash h from read_parquet('{work}/final/*.parquet')
                    where drop_reason is null and source_hash is not null""")
    con.execute(f"create table m as select compilation_id, hex(source_hash) h, path from read_parquet('{v}/ccs/*.parquet')")
    con.execute("""create table cand as select distinct compilation_id from m semi join kept using (h)""")
    con.execute("""create table size as select compilation_id, count(*) n from m semi join cand using (compilation_id) group by 1""")
    # each kept file -> its smallest compilation (fewest source files = cheapest recompile)
    con.execute(f"""create table pick as select h, arg_min(compilation_id, n) compilation_id
                    from m join size using (compilation_id) semi join kept using (h)
                    where n <= {max_sources} group by h""")
    con.execute("create table chosen as select distinct compilation_id from pick")
    print("kept files:", con.execute("select count(*) from kept").fetchone()[0],
          "linked:", con.execute("select count(*) from pick").fetchone()[0],
          "compilations:", con.execute("select count(*) from chosen").fetchone()[0], flush=True)
    urls = [EXPORT + k for k in _keys("compiled_contracts")]
    con.execute("create table cc (id varchar, version varchar, language varchar, fqn varchar, settings varchar)")
    for i in range(0, len(urls), 40):  # column projection over HTTP range reads: no bytecode downloaded
        con.execute(f"""insert into cc select id, version, language, fully_qualified_name, compiler_settings
                        from read_parquet({urls[i:i + 40]}) semi join chosen on id = compilation_id""")
        print(f"settings: {min(i + 40, len(urls))}/{len(urls)} files", flush=True)
    con.execute(f"""copy (select distinct on (id) id compilation_id, version, settings, fqn from cc
                    where language = 'solidity' order by id) to '{v}/compilations.parquet'""")
    con.execute(f"""copy (select compilation_id, path, h from m semi join chosen using (compilation_id))
                    to '{v}/comp_sources.parquet'""")
    con.execute(f"copy pick to '{v}/targets.parquet'")


# --------------------------------------------------------------------------- sources

def cmd_sources(work: Path, raw: str, for_sft: str | None = None) -> None:
    """Copy every needed source text, and the kept parts, into an indexed SQLite file.

    With for_sft (a train/val JSONL from `sft`), only the compilations those pairs come from:
    enough to score generated bodies, and much smaller and faster to build."""
    v = work / "verify"
    need = f"(select distinct h from read_parquet('{v}/comp_sources.parquet'))"
    if for_sft:
        cids = sorted({json.loads(line)["meta"]["compilation_id"] for line in open(for_sft)})
        duckdb.connect().execute("select 1")  # fail early if duckdb is broken
        need_tbl = pa.Table.from_pylist([{"compilation_id": c} for c in cids])
    db = v / "src.sqlite"
    db.unlink(missing_ok=True)
    lite = sqlite3.connect(db)
    lite.execute("create table src (h text primary key, content text)")
    lite.execute("create table kept (h text, part_idx int, n_parts int, content text, spdx text, licence_class text)")
    con = duckdb.connect()
    if for_sft:
        con.register("need_c", need_tbl)
        need = f"(select distinct h from read_parquet('{v}/comp_sources.parquet') semi join need_c using (compilation_id))"
        print(f"restricting to {len(cids)} compilations used by {for_sft}", flush=True)
    cur = con.execute(f"""select hex(r.source_hash), r.content from read_parquet('{raw}') r
                          where hex(r.source_hash) in {need}""")
    n = 0
    while rows := cur.fetchmany(20_000):
        lite.executemany("insert or ignore into src values (?, ?)", rows)
        n += len(rows)
        print(f"sources: {n}", flush=True)
    # whole-file parts need no text (the file is the part); flattened files keep their kept parts
    if not list((work / "final").glob("*.parquet")):
        lite.execute("create index kept_h on kept(h)")
        lite.commit()
        print(f"src.sqlite: {n} source files (no final/ here: kept-parts table left empty)", flush=True)
        return
    cur = con.execute(f"""select source_hash, part_idx, n_parts, case when n_parts > 1 then content end,
                          array_to_string(spdx_ids, ' '), licence_class
                          from read_parquet('{work}/final/*.parquet') where drop_reason is null""")
    while rows := cur.fetchmany(20_000):
        lite.executemany("insert into kept values (?, ?, ?, ?, ?, ?)", rows)
    lite.execute("create index kept_h on kept(h)")
    lite.commit()
    print(f"src.sqlite: {n} source files", flush=True)


# --------------------------------------------------------------------------- pairs

_LITE: sqlite3.Connection | None = None


def _init(db: str) -> None:
    global _LITE
    _LITE = sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def load_compilation(lite: sqlite3.Connection, files: list[tuple[str, str]]) -> dict[str, str] | None:
    out = {}
    for path, h in files:
        r = lite.execute("select content from src where h = ?", (h,)).fetchone()
        if r is None:
            return None
        out[path] = r[0]
    return out


def _work_one(job: dict) -> tuple[dict, list[dict]]:
    status = dict(compilation_id=job["compilation_id"], version=job["version"], ok=False, error=None, n_pairs=0)
    sources = load_compilation(_LITE, job["files"])
    if sources is None:
        status["error"] = "missing_source"
        return status, []
    res = compile_sources(job["version"], sources, settings_for_ast(job["settings"]))
    status["ok"], status["error"] = res["ok"], res["error"]
    if not res["ok"]:
        return status, []
    pairs = []
    for path, h in job["files"]:
        kept = _LITE.execute("select n_parts, content, spdx, licence_class, part_idx from kept where h = ?", (h,)).fetchall()
        if not kept:
            continue  # a dependency, not a training file
        parts = None if kept[0][0] == 1 else [k[1] for k in kept]
        ast = res["output"].get("sources", {}).get(path, {}).get("ast")
        meta = dict(compilation_id=job["compilation_id"], path=path, source_hash=h, solc=job["version"].split("+")[0],
                    spdx=kept[0][2], licence_class=kept[0][3])
        pairs += extract_pairs(ast, sources[path], meta, parts)
    status["n_pairs"] = len(pairs)
    return status, pairs


def _table(rows: list[dict]) -> pa.Table:
    """Arrow table with all-null columns typed as string (a NULL-typed column breaks multi-file reads)."""
    t = pa.Table.from_pylist(rows)
    return t.cast(pa.schema([f.with_type(pa.string()) if pa.types.is_null(f.type) else f for f in t.schema]))


def cmd_summary(work: Path) -> None:
    v = work / "verify"
    con = duckdb.connect()
    st = con.execute(f"""select ok, coalesce(regexp_extract(error, '^(\\w+)', 1), '') e, count(*)
                         from read_parquet('{v}/status/*.parquet', union_by_name=true) group by all order by 3 desc""").fetchall()
    print("compile status:", st)
    print(con.execute(f"""select count(*) pairs, count(natspec) with_natspec, count(distinct body_hash) unique_bodies,
                            count(distinct compilation_id) compilations, round(avg(body_lines), 1) avg_body_lines,
                            median(length(context)) median_context_chars
                            from read_parquet('{v}/pairs/*.parquet', union_by_name=true)""").df().to_string(index=False))


def cmd_pairs(work: Path, limit: int | None, seed: int, batch: int, processes: int) -> None:
    v = work / "verify"
    con = duckdb.connect()
    comps = con.execute(f"select compilation_id, version, settings from read_parquet('{v}/compilations.parquet') order by 1").fetchall()
    files = {}
    for cid, path, h in con.execute(f"select compilation_id, path, h from read_parquet('{v}/comp_sources.parquet')").fetchall():
        files.setdefault(cid, []).append((path, h))
    if limit and limit < len(comps):
        comps = sorted(random.Random(seed).sample(comps, limit))
    versions = sorted({c[1] for c in comps})
    print(f"{len(comps)} compilations, {len(versions)} compiler versions; installing...", flush=True)
    ok_versions = {ver for ver in versions if solc_path(ver)}
    print(f"usable compiler versions: {len(ok_versions)}/{len(versions)}", flush=True)
    (v / "pairs").mkdir(exist_ok=True)
    (v / "status").mkdir(exist_ok=True)
    for b in range(0, len(comps), batch):
        name = f"batch_{b // batch:05d}.parquet"
        if (v / "status" / name).exists():
            continue
        jobs = [dict(compilation_id=c, version=ver, settings=s, files=files.get(c, []))
                for c, ver, s in comps[b:b + batch]]
        statuses, pairs = [], []
        with Pool(processes, initializer=_init, initargs=(str(v / "src.sqlite"),)) as pool:
            for st, ps in pool.imap_unordered(_work_one, jobs, chunksize=4):
                statuses.append(st)
                pairs += ps
        if pairs:
            pq.write_table(_table(pairs), v / "pairs" / name, compression="zstd")
        pq.write_table(_table(statuses), v / "status" / name, compression="zstd")
        n_ok = sum(s["ok"] for s in statuses)
        print(f"{name}: compiled {n_ok}/{len(statuses)}, pairs {len(pairs)}", flush=True)
    cmd_summary(work)


def check_completion(work: Path, pair: dict, completion: str) -> dict:
    """Splice a generated body into its original compilation and type-check it."""
    v = Path(work) / "verify"
    lite = sqlite3.connect(v / "src.sqlite")
    con = duckdb.connect()
    files = con.execute(f"select path, h from read_parquet('{v}/comp_sources.parquet') where compilation_id = ?",
                        [pair["compilation_id"]]).fetchall()
    version, settings = con.execute(f"select version, settings from read_parquet('{v}/compilations.parquet') where compilation_id = ?",
                                    [pair["compilation_id"]]).fetchone()
    sources = load_compilation(lite, files)
    sources[pair["path"]] = splice(sources[pair["path"]], pair["body_start"], pair["body_len"], completion)
    return compile_sources(version, sources, settings_for_ast(settings))


def extract_body(completion: str) -> str | None:
    """The function body in a model reply: the first balanced { ... } block, inside a code fence if any."""
    m = re.search(r"```(?:solidity|sol)?\s*\n(.*?)```", completion, re.S)
    text = m.group(1) if m else completion
    i = text.find("{")
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"
        depth -= text[j] == "}"
        if depth == 0:
            return text[i:j + 1]
    return None


def _check_one(job: dict) -> dict:
    body = extract_body(job["completion"]) if job["completion"] is not None else job["reference"]
    r = dict(pair_id=job["pair_id"], model=job["model"], sample=job["sample"], spec_from=job["spec_from"],
             extracted=body is not None, compiles=False, exact=False, error=None)
    if body is None:
        r["error"] = "no_body"
        return r
    r["exact"] = exact_hash(body) == job["body_hash"]
    sources = load_compilation(_LITE, job["files"])
    if sources is None:
        r["error"] = "missing_source"
        return r
    sources[job["path"]] = splice(sources[job["path"]], job["body_start"], job["body_len"], body)
    res = compile_sources(job["version"], sources, settings_for_ast(job["settings"]))
    r["compiles"], r["error"] = res["ok"], (res["error"] or "")[:300] or None
    return r


def cmd_check(work: Path, gens: list[str], out: Path, processes: int, reference: bool) -> None:
    """Compile every generated body inside its original contract; report rates per model."""
    v = work / "verify"
    rows = [json.loads(line) for p in gens for line in open(p)]
    ids = sorted({r["pair_id"] for r in rows})
    con = duckdb.connect()
    pairs = {r[0]: r for r in con.execute(
        f"""select pair_id, compilation_id, path, body_start, body_len, body, body_hash
            from read_parquet('{v}/pairs/*.parquet', union_by_name=true) where pair_id in (select unnest(?::varchar[]))""",
        [ids]).fetchall()}
    cids = sorted({p[1] for p in pairs.values()})
    comp = {c: (ver, st) for c, ver, st in con.execute(
        f"select compilation_id, version, settings from read_parquet('{v}/compilations.parquet') "
        f"where compilation_id in (select unnest(?::varchar[]))", [cids]).fetchall()}
    files = {}
    for c, path, h in con.execute(f"select compilation_id, path, h from read_parquet('{v}/comp_sources.parquet') "
                                  f"where compilation_id in (select unnest(?::varchar[]))", [cids]).fetchall():
        files.setdefault(c, []).append((path, h))
    if reference:  # control: the original bodies must compile, or the checker itself is wrong
        rows += [dict(pair_id=i, model="reference", sample=0, completion=None,
                      meta=next(r["meta"] for r in rows if r["pair_id"] == i)) for i in ids]
    jobs = []
    for r in rows:
        p = pairs.get(r["pair_id"])
        if p is None:
            continue
        _, cid, path, bs, bl, body, bh = p
        jobs.append(dict(pair_id=r["pair_id"], model=r["model"], sample=r.get("sample", 0), completion=r["completion"],
                         reference=body, body_hash=bh, path=path, body_start=bs, body_len=bl,
                         version=comp[cid][0], settings=comp[cid][1], files=files.get(cid, []),
                         spec_from=r.get("meta", {}).get("spec_from")))
    print(f"checking {len(jobs)} bodies from {len({j['model'] for j in jobs})} models over {len(cids)} contracts", flush=True)
    results = []
    with Pool(processes, initializer=_init, initargs=(str(v / "src.sqlite"),)) as pool:
        for k, r in enumerate(pool.imap_unordered(_check_one, jobs, chunksize=4), 1):
            results.append(r)
            if k % 500 == 0:
                print(f"checked {k}/{len(jobs)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(_table(results), out / "check_results.parquet")
    con.register("res", pa.Table.from_pylist(results))
    q = """select model, coalesce(spec_from, 'all') spec_from, count(*) n,
                  round(100 * avg(extracted::int), 1) extracted_pct,
                  round(100 * avg(compiles::int), 1) compile_pct,
                  round(100 * avg(exact::int), 1) exact_pct
           from res group by grouping sets ((model), (model, spec_from)) order by model, spec_from"""
    df = con.execute(q).df()
    df.to_csv(out / "summary.csv", index=False)
    print(df.to_string(index=False))
    # pass@k over samples of one pair (unbiased estimator), when a model has several samples
    k_rows = con.execute("""select model, pair_id, count(*) n, sum(compiles::int) c from res
                            group by 1, 2 having count(*) > 1""").fetchall()
    if k_rows:
        from math import comb
        agg = {}
        for model, _, n, c in k_rows:
            for k in (1, 5):
                if k <= n:
                    agg.setdefault((model, k), []).append(1 - comb(n - c, k) / comb(n, k))
        for (model, k), vals in sorted(agg.items()):
            print(f"{model}: compile pass@{k} = {100 * sum(vals) / len(vals):.1f}% over {len(vals)} pairs")


# --------------------------------------------------------------------------- specs

SPEC_PROMPT = """Below is a Solidity contract with one function body removed (marked FILL_ME), followed by the \
removed body. Write the short specification a developer would be given before implementing this function.

Format: NatSpec tags, each starting with @: one @notice line (what it does), one @dev paragraph (requirements and \
revert conditions, state changes, events emitted, external calls, access control — only those that apply), then \
@param and @return lines if it has parameters or return values. No /// or /** */ markers.

Rules: at most 120 words in total. Describe required behaviour only: no security review, no opinions, no \
remarks about what the code does not check, no gas notes. Do not quote the body, name its local variables, or \
copy literal addresses or magic numbers unless the behaviour depends on them.

Contract ({solc}):
```solidity
{context}
```

Function `{signature}` body:
```solidity
{body}
```"""


_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_MEMBER_WITH_BODY = re.compile(r"\b(function|modifier|constructor|fallback|receive)\b")


def outline(context: str, max_chars: int) -> str:
    """Shrink a contract context for the spec writer: drop comments and collapse every
    function/modifier body except the FILL_ME one to `{ ... }`. State variables, structs,
    events and all signatures stay. Truncated to max_chars as a last resort."""
    src = _COMMENT.sub("", context.replace(HOLE, "\0"))
    out, depth, i, seg_start = [], 0, 0, 0
    while i < len(src):
        ch = src[i]
        if ch == "{":
            seg = src[seg_start:i]
            if depth == 1 and _MEMBER_WITH_BODY.search(seg):
                j, d = i, 0          # skip the whole member body
                while j < len(src):
                    d += src[j] == "{"
                    d -= src[j] == "}"
                    j += 1
                    if d == 0:
                        break
                out.append(src[seg_start:i] + "{ ... }")
                i = seg_start = j
                continue
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == ";" and depth <= 1:
            out.append(src[seg_start:i + 1])
            seg_start = i + 1
        i += 1
        if ch in "{}":
            out.append(src[seg_start:i])
            seg_start = i
    out.append(src[seg_start:])
    text = re.sub(r"\n\s*\n+", "\n", "".join(out)).replace("\0", HOLE).strip()
    if len(text) > max_chars:  # keep the part around the hole
        k = text.find(HOLE)
        lo = max(0, min(k - max_chars // 2, len(text) - max_chars))
        text = ("// ...\n" if lo else "") + text[lo:lo + max_chars] + ("\n// ..." if lo + max_chars < len(text) else "")
    return text


def cmd_spec_requests(work: Path, out: Path, fmt: str, model: str, limit: int | None, seed: int,
                      max_context_chars: int, max_tokens: int = 1024, thinking: bool = False,
                      min_body_lines: int = 4) -> None:
    """One request per distinct undocumented body (bodies that already have NatSpec elsewhere are skipped)."""
    con = duckdb.connect()
    pairs = f"read_parquet('{work}/verify/pairs/*.parquet', union_by_name=true)"
    rows = con.execute(f"""select arg_min(pair_id, pair_id), any_value(solc), arg_min(context, pair_id),
                                  arg_min(signature, pair_id), arg_min(body, pair_id)
                           from {pairs} where natspec is null and body_lines >= {min_body_lines}
                             and body_hash not in (select body_hash from {pairs} where natspec is not null)
                           group by body_hash order by 1""").fetchall()
    print(f"{len(rows)} distinct undocumented bodies with >= {min_body_lines} lines")
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    n_chars = 0
    with open(out, "w") as f:
        for pid, solc, context, sig, body in rows:
            text = SPEC_PROMPT.format(solc=solc, context=outline(context, max_context_chars), signature=sig, body=body)
            n_chars += len(text)
            msg = [{"role": "user", "content": text}]
            if fmt == "bedrock":
                rec = dict(recordId=pid, modelInput=dict(anthropic_version="bedrock-2023-05-31", max_tokens=max_tokens, messages=msg))
            else:
                params = dict(model=model, max_tokens=max_tokens, messages=msg)
                if not thinking:  # a spec needs no reasoning pass; thinking tokens are billed as output
                    params["thinking"] = {"type": "disabled"}
                rec = dict(custom_id=pid, params=params)
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(rows)} requests to {out} (~{n_chars / 3.3 / 1e6:.1f}M input tokens)")


def cmd_spec_ingest(work: Path, results: list[str], name: str) -> None:
    got = []
    for p in results:
        for line in open(p):
            r = json.loads(line)
            if "recordId" in r:  # Bedrock batch output
                pid, msg = r["recordId"], r.get("modelOutput")
            else:                # Anthropic Message Batches output
                pid = r["custom_id"]
                msg = r["result"].get("message") if r.get("result", {}).get("type") == "succeeded" else None
            text = "".join(c.get("text", "") for c in (msg or {}).get("content", [])).strip()
            if text:
                got.append(dict(pair_id=pid, llm_spec=text, spec_run=name))
    dest = work / "verify" / "llm_specs"
    dest.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(got), dest / f"{name}.parquet")
    print(f"ingested {len(got)} specs as run '{name}'")


# --------------------------------------------------------------------------- audit

def cmd_audit(work: Path, out: Path, n: int, seed: int, spec_runs: list[str]) -> None:
    """Write a readable sample for hand checking, plus a CSV to record verdicts.

    Without --spec-runs: n random NatSpec pairs. With runs: n pairs that every run covered,
    each run's spec shown side by side."""
    v = work / "verify"
    con = duckdb.connect()
    pairs = f"read_parquet('{v}/pairs/*.parquet', union_by_name=true)"
    if spec_runs:
        runs = ", ".join(f"'{r}'" for r in spec_runs)
        ids = con.execute(f"""select pair_id from read_parquet('{v}/llm_specs/*.parquet', union_by_name=true)
                              where spec_run in ({runs}) group by 1 having count(distinct spec_run) = {len(spec_runs)}""").fetchall()
        specs = {}
        for pid, run, spec in con.execute(f"""select pair_id, spec_run, llm_spec from read_parquet('{v}/llm_specs/*.parquet',
                                              union_by_name=true) where spec_run in ({runs})""").fetchall():
            specs.setdefault(pid, {})[run] = spec
    else:
        ids = con.execute(f"select pair_id from {pairs} where natspec is not null").fetchall()
    ids = sorted(random.Random(seed).sample([i[0] for i in ids], min(n, len(ids))))
    rel = con.execute(f"select * from {pairs} where pair_id in (select unnest(?::varchar[]))", [ids])
    cols = [d[0] for d in rel.description]
    rows = [dict(zip(cols, r)) for r in rel.fetchall()]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "audit.md", "w") as md, open(out / "audit.csv", "w") as csv:
        heads = [f"spec_ok_{r}" for r in spec_runs] or ["spec_ok"]
        csv.write("n,pair_id,contract,function," + ",".join(heads) + ",context_ok,notes\n")
        for k, r in enumerate(rows, 1):
            md.write(f"## {k}. `{r['contract']}.{r['function']}`  ({r['pair_id']}, solc {r['solc']}, {r['body_lines']} lines)\n\n")
            if spec_runs:
                for run in spec_runs:
                    md.write(f"**Spec — {run}:**\n\n```\n{specs[r['pair_id']][run]}\n```\n\n")
            else:
                md.write(f"**Spec (NatSpec):**\n\n```\n{r['natspec']}\n```\n\n")
            md.write(f"**Signature:** `{' '.join(r['signature'].split())}`\n\n**Reference body:**\n\n```solidity\n{r['body']}\n```\n\n")
            md.write(f"<details><summary>Context ({len(r['context'])} chars)</summary>\n\n```solidity\n{r['context']}\n```\n</details>\n\n---\n\n")
            csv.write(f"{k},{r['pair_id']},{r['contract']},{r['function']}," + ",".join("" for _ in heads) + ",,\n")
    print(f"wrote {len(rows)} pairs to {out}/audit.md and a verdict sheet {out}/audit.csv")


# --------------------------------------------------------------------------- sft

def to_messages(r: dict, spec: str) -> list[dict]:
    user = (f"Implement the body of `{r['signature']}` in contract `{r['contract']}` (Solidity {r['solc']}).\n\n"
            f"Specification:\n{spec}\n\n"
            f"Contract, with the body to write marked FILL_ME:\n```solidity\n{r['context']}\n```\n\n"
            "Reply with the function body only, from `{` to `}`.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": f"```solidity\n{r['body']}\n```"}]


def cmd_sft(work: Path, out: Path, val_pct: int, spec_run: str | None, context: str = "full",
            max_context_chars: int = 6000) -> None:
    """NatSpec pairs, plus LLM-spec pairs from one named spec run if given. One example per body."""
    v = work / "verify"
    con = duckdb.connect()
    if spec_run:
        spec_src = f"(select pair_id, llm_spec from read_parquet('{v}/llm_specs/*.parquet', union_by_name=true) where spec_run = '{spec_run}')"
    else:
        spec_src = "(select null::varchar pair_id, null::varchar llm_spec where false)"
    q = f"""select p.*, s.llm_spec from read_parquet('{v}/pairs/*.parquet', union_by_name=true) p left join {spec_src} s using (pair_id)
            where p.natspec is not null or s.llm_spec is not null
            order by p.natspec is null, p.pair_id"""   # NatSpec first, so it wins a duplicate body
    rel = con.execute(q)
    cols = [d[0] for d in rel.description]
    out.mkdir(parents=True, exist_ok=True)
    seen, stats = set(), Counter()
    with open(out / "train.jsonl", "w") as tr, open(out / "val.jsonl", "w") as va:
        while rows := rel.fetchmany(10_000):
            for row in rows:
                r = dict(zip(cols, row))
                if r["body_hash"] in seen:
                    stats["dup_body"] += 1
                    continue
                seen.add(r["body_hash"])
                spec_from = "natspec" if r["natspec"] else "llm"
                if context == "outline":  # other function bodies collapsed, comments dropped
                    r["context"] = outline(r["context"], max_context_chars)
                rec = dict(messages=to_messages(r, r["natspec"] or r["llm_spec"]),
                           meta={k: r[k] for k in ("pair_id", "compilation_id", "path", "source_hash", "contract",
                                                   "function", "solc", "spdx", "licence_class", "body_lines")}
                           | {"spec_from": spec_from, "spec_run": spec_run if spec_from == "llm" else None})
                # split by source file so no file contributes to both sides
                split = "val" if int(r["source_hash"][-4:], 16) % 100 < val_pct else "train"
                (va if split == "val" else tr).write(json.dumps(rec) + "\n")
                stats[f"{split}_{spec_from}"] += 1
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


# --------------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("link"); a.add_argument("--max-sources", type=int, default=80)
    a = sub.add_parser("sources"); a.add_argument("--raw", required=True)
    a.add_argument("--for-sft", help="only the compilations of the pairs in this SFT JSONL (for scoring)")
    a = sub.add_parser("pairs"); a.add_argument("--limit", type=int); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--batch", type=int, default=2000); a.add_argument("--processes", type=int, default=os.cpu_count() or 4)
    a = sub.add_parser("spec-requests"); a.add_argument("--out", required=True)
    a.add_argument("--format", choices=["anthropic", "bedrock"], default="anthropic")
    a.add_argument("--model", default="claude-haiku-5-5"); a.add_argument("--limit", type=int)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--max-context-chars", type=int, default=3500)
    a.add_argument("--max-tokens", type=int, default=1024); a.add_argument("--thinking", action="store_true")
    a.add_argument("--min-body-lines", type=int, default=4, help="skip one-statement bodies (3 lines incl. braces)")
    a = sub.add_parser("spec-ingest"); a.add_argument("results", nargs="+"); a.add_argument("--name", required=True)
    a = sub.add_parser("audit"); a.add_argument("--out", required=True); a.add_argument("--n", type=int, default=200)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--spec-runs", nargs="*", default=[])
    sub.add_parser("summary")
    a = sub.add_parser("check"); a.add_argument("gens", nargs="+"); a.add_argument("--out", required=True)
    a.add_argument("--processes", type=int, default=os.cpu_count() or 4)
    a.add_argument("--no-reference", action="store_true", help="skip the original-body control")
    a = sub.add_parser("sft"); a.add_argument("--out", required=True); a.add_argument("--val-pct", type=int, default=2)
    a.add_argument("--spec-run", help="also include LLM-spec pairs from this spec run")
    a.add_argument("--context", choices=["full", "outline"], default="full",
                   help="outline: collapse other function bodies and drop comments (shorter, cheaper to train)")
    a.add_argument("--max-context-chars", type=int, default=6000, help="cap for --context outline")
    for p in sub.choices.values():
        p.add_argument("--work", required=True)
    x = ap.parse_args(argv)
    w = Path(x.work)
    if x.cmd == "link":
        cmd_link(w, x.max_sources)
    elif x.cmd == "sources":
        cmd_sources(w, x.raw, x.for_sft)
    elif x.cmd == "pairs":
        cmd_pairs(w, x.limit, x.seed, x.batch, x.processes)
    elif x.cmd == "spec-requests":
        cmd_spec_requests(w, Path(x.out), x.format, x.model, x.limit, x.seed, x.max_context_chars, x.max_tokens, x.thinking, x.min_body_lines)
    elif x.cmd == "spec-ingest":
        cmd_spec_ingest(w, x.results, x.name)
    elif x.cmd == "audit":
        cmd_audit(w, Path(x.out), x.n, x.seed, x.spec_runs)
    elif x.cmd == "check":
        cmd_check(w, x.gens, Path(x.out), x.processes, not x.no_reference)
    elif x.cmd == "summary":
        cmd_summary(w)
    elif x.cmd == "sft":
        cmd_sft(w, Path(x.out), x.val_pct, x.spec_run, x.context, x.max_context_chars)


if __name__ == "__main__":
    main()
