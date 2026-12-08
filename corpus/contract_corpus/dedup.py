"""Exact and near-duplicate removal.

Stage A  exact:      SHA-256 of the comment/whitespace-free text (normalize.exact_hash)
Stage B  structural: SHA-256 of the identifier-renamed token stream (renamed clones)
Stage C  near:       MinHash LSH over 5-gram shingles of the renamed token stream

Within each duplicate cluster one representative is kept, chosen by `rank_key`
(licence admitted first, then more NatSpec, then longer file).
"""
from __future__ import annotations

from multiprocessing import Pool

from datasketch import MinHash, MinHashLSH

from .normalize import lex

NUM_PERM = 128
SHINGLE = 5


def _minhash(code: str) -> MinHash | None:
    toks = lex(code)
    if len(toks) < SHINGLE * 4:  # too short to compare meaningfully
        return None
    sh = {" ".join(toks[i:i + SHINGLE]).encode() for i in range(len(toks) - SHINGLE + 1)}
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch(list(sh))
    return m


def _mh_worker(code: str):
    return _minhash(code)  # MinHash objects pickle cleanly across processes


def near_duplicate_clusters(codes: list[str], threshold: float = 0.85, processes: int = 8) -> list[int]:
    """Return a cluster id per document (documents that are not near-duplicates of
    anything get their own id). Union-find over LSH candidate pairs."""
    with Pool(processes) as pool:
        hv = pool.map(_mh_worker, codes, chunksize=64)
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    parent = list(range(len(codes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mhs: list[MinHash | None] = []
    for i, m in enumerate(hv):
        mhs.append(m)
        if m is None:
            continue
        for j in lsh.query(m):
            j = int(j)
            if m.jaccard(mhs[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
        lsh.insert(str(i), m)
    return [find(i) for i in range(len(codes))]


def rank_key(row: dict) -> tuple:
    return (bool(row.get("licence_ok")), row.get("natspec_funcs", 0), len(row.get("content", "")))


def pick_representatives(rows: list[dict], cluster_col: str) -> set[int]:
    """Indices of the rows to keep: the best-ranked row of each cluster."""
    best: dict = {}
    for i, r in enumerate(rows):
        c = r[cluster_col]
        if c not in best or rank_key(r) > rank_key(rows[best[c]]):
            best[c] = i
    return set(best.values())
