"""Send spec-writing requests through the Anthropic Message Batches API (50% of normal price).

  python scripts/batch_specs.py estimate requests.jsonl                 # cost estimate, sends nothing
  python scripts/batch_specs.py submit   requests.jsonl --run haiku --yes   # submit; batch ids saved to haiku.batches.json
  python scripts/batch_specs.py status   haiku.batches.json
  python scripts/batch_specs.py download haiku.batches.json --out haiku.results.jsonl

The API key is read from ANTHROPIC_API_KEY (in Colab: store it as a secret and export it).
Nothing is sent without --yes. Results usually arrive within an hour; the API allows up to 24 h.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# USD per million tokens, Batch API (half the standard price). Check current prices before large runs:
# https://platform.claude.com/docs/en/about-claude/pricing
BATCH_PRICE = {
    "claude-haiku-5-5": (0.05, 0.25),
    "claude-sonnet-5-5": (1.00, 5.00),
    "claude-opus-5-5": (2.00, 10.00),
    "claude-haiku-4-5": (0.50, 2.50),
    "claude-sonnet-4-5": (1.50, 7.50),
}
CHARS_PER_TOKEN = 3.3      # Solidity + English prompt; conservative
OUT_TOKENS_EST = 250       # a NatSpec spec is usually 120-300 tokens
MAX_PER_BATCH = 30_000     # API limit is 100,000 requests or 256 MB per batch; ~5 KB per request here


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def estimate(reqs: list[dict]) -> tuple[str, float, float, float]:
    model = reqs[0]["params"]["model"]
    tin = sum(len(m["content"]) for r in reqs for m in r["params"]["messages"]) / CHARS_PER_TOKEN
    tout = OUT_TOKENS_EST * len(reqs)
    pin, pout = BATCH_PRICE.get(model, (float("nan"), float("nan")))
    return model, tin, tout, tin / 1e6 * pin + tout / 1e6 * pout


def client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("estimate"); a.add_argument("requests")
    a = sub.add_parser("submit"); a.add_argument("requests"); a.add_argument("--run", required=True)
    a.add_argument("--yes", action="store_true", help="actually send (costs money)")
    a.add_argument("--max-usd", type=float, default=50.0, help="refuse if the estimate is above this")
    a = sub.add_parser("status"); a.add_argument("ids")
    a = sub.add_parser("download"); a.add_argument("ids"); a.add_argument("--out", required=True)
    x = ap.parse_args()

    if x.cmd in ("estimate", "submit"):
        reqs = load(x.requests)
        model, tin, tout, usd = estimate(reqs)
        print(f"{len(reqs)} requests to {model}: ~{tin / 1e6:.1f}M input + ~{tout / 1e6:.1f}M output tokens "
              f"≈ ${usd:.2f} at batch prices (an estimate; you are billed for actual tokens)")
        if x.cmd == "estimate":
            return
        if usd > x.max_usd:
            sys.exit(f"estimate ${usd:.2f} is above --max-usd {x.max_usd}; raise it or send fewer requests")
        if not x.yes:
            sys.exit("not sent: add --yes to submit")
        c = client()
        ids = []
        for i in range(0, len(reqs), MAX_PER_BATCH):
            b = c.messages.batches.create(requests=reqs[i:i + MAX_PER_BATCH])
            ids.append(b.id)
            print(f"submitted batch {b.id} ({len(reqs[i:i + MAX_PER_BATCH])} requests)")
        dest = Path(f"{x.run}.batches.json")
        dest.write_text(json.dumps(dict(run=x.run, model=model, batches=ids), indent=2))
        print(f"batch ids saved to {dest}")
    elif x.cmd == "status":
        c = client()
        for bid in json.loads(Path(x.ids).read_text())["batches"]:
            b = c.messages.batches.retrieve(bid)
            print(bid, b.processing_status, b.request_counts.model_dump())
    elif x.cmd == "download":
        c = client()
        n, model = 0, json.loads(Path(x.ids).read_text()).get("model")
        use, stops, empty = {"input_tokens": 0, "output_tokens": 0}, {}, 0
        with open(x.out, "w") as f:
            for bid in json.loads(Path(x.ids).read_text())["batches"]:
                if c.messages.batches.retrieve(bid).processing_status != "ended":
                    sys.exit(f"batch {bid} has not ended yet; check status later")
                for r in c.messages.batches.results(bid):
                    d = r.model_dump(mode="json")
                    f.write(json.dumps(d) + "\n")
                    n += 1
                    msg = (d.get("result") or {}).get("message") or {}
                    for k in use:
                        use[k] += (msg.get("usage") or {}).get(k) or 0
                    stops[msg.get("stop_reason")] = stops.get(msg.get("stop_reason"), 0) + 1
                    empty += not "".join(b.get("text") or "" for b in msg.get("content") or []).strip()
        pin, pout = BATCH_PRICE.get(model, (float("nan"), float("nan")))
        usd = use["input_tokens"] / 1e6 * pin + use["output_tokens"] / 1e6 * pout
        print(f"wrote {n} results to {x.out}")
        print(f"usage: {use['input_tokens']:,} input + {use['output_tokens']:,} output tokens ≈ ${usd:.2f} actual "
              f"(avg {use['output_tokens'] / max(n, 1):.0f} output tokens/request)")
        print(f"stop reasons: {stops}; results with no text: {empty}")


if __name__ == "__main__":
    main()
