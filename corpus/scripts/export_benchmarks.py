"""Write evaluation items as individual .sol files for decontamination.

  git clone --depth 1 https://github.com/pzy2000/SolEval
  git clone --depth 1 https://github.com/ChenS0827/SCG          # SolidityBench
  python scripts/export_benchmarks.py --soleval SolEval --scg SCG --out data/bench

SolEval items are the 1,125 target functions (function-level benchmark).
SolidityBench items are the val + test contracts (the train split is training data).
Add more sets (SolBench, SolBehave, your own frozen benchmark) the same way.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soleval")
    ap.add_argument("--scg")
    ap.add_argument("--out", default="data/bench")
    a = ap.parse_args()
    out = Path(a.out)
    if a.soleval:
        d = json.loads((Path(a.soleval) / "data/dataset.json").read_text())
        dst = out / "soleval"
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for path, funcs in d.items():
            for f in funcs:
                (dst / f"{n:05d}__{safe(Path(path).stem)}__{safe(f['identifier'])}.sol").write_text(f["body"])
                n += 1
        print("soleval functions:", n)
    if a.scg:
        for split in ("val", "test"):
            rows = json.loads((Path(a.scg) / f"dataset/{split}/{split}.json").read_text())
            dst = out / f"soliditybench_{split}"
            dst.mkdir(parents=True, exist_ok=True)
            for r in rows:
                (dst / f"{r['index']}_{safe(r['filename'])}").write_text(r["code"])
            print(f"soliditybench {split}:", len(rows))


if __name__ == "__main__":
    main()
