"""Download Sourcify v2 Parquet shards (public bucket, no key needed).

  python scripts/fetch_sourcify.py --table sources --out data/raw/sources            # all 674 shards (~18.6 GB)
  python scripts/fetch_sourcify.py --table sources --sample 10 --out data/raw/sample # evenly spaced sample
"""
from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

BASE = "https://export.sourcify.dev/"


def list_keys(table: str) -> list[str]:
    keys, marker = [], ""
    while True:
        url = f"{BASE}?prefix=v2/{table}/" + (f"&marker={marker}" if marker else "")
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+\.parquet)</Key>", xml)
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
        if not m or "<IsTruncated>true" not in xml:
            break
        marker = m.group(1)
    return sorted(keys, key=lambda k: int(re.search(r"_(\d+)_\d+\.parquet$", k).group(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="sources")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, help="download N evenly spaced shards instead of all")
    a = ap.parse_args()
    keys = list_keys(a.table)
    if a.sample:
        keys = [keys[round(i * (len(keys) - 1) / max(1, a.sample - 1))] for i in range(a.sample)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(keys, 1):
        dest = out / Path(k).name
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        urllib.request.urlretrieve(BASE + k, dest)
        print(f"[{i}/{len(keys)}] {dest.name} {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
