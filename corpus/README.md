# Pramana corpus pipeline (`contract_corpus`)

A curation pipeline that turns raw verified smart-contract sources into a licence-clean,
deduplicated, benchmark-decontaminated training pool with full provenance.

Status: v0.2. Covers downloading, licence filtering, deduplication, decontamination,
version tags and token counts (`sharded`), then a compiler verification gate and
function-level SFT pairs (`verify`). Slither and test-based checks are next.

## Install

```bash
pip install duckdb pyarrow datasketch tokenizers huggingface_hub py-solc-x pytest
python -m pytest -q tests
```

## Run on a sample (one process, everything in memory)

```bash
python scripts/fetch_sourcify.py --table sources --sample 3 --out data/raw/sample
git clone --depth 1 https://github.com/pzy2000/SolEval data/src/SolEval
git clone --depth 1 https://github.com/ChenS0827/SCG data/src/SCG
python scripts/export_benchmarks.py --soleval data/src/SolEval --scg data/src/SCG --out data/bench

python -m contract_corpus.pipeline data/raw/sample/*.parquet --out data/out_sample \
  --bench soleval=data/bench/soleval \
  --bench soliditybench_val=data/bench/soliditybench_val \
  --bench soliditybench_test=data/bench/soliditybench_test
```

## Run on the full corpus (shard by shard, bounded memory)

The Sourcify `sources` table is 674 shards (~6.7M unique files, ~18.6 GB of Parquet).

```bash
python scripts/fetch_sourcify.py --table sources --out data/raw/sources
python -m contract_corpus.sharded annotate data/raw/sources/*.parquet --work data/work
python -m contract_corpus.sharded dedup  --work data/work
python -m contract_corpus.sharded finish --work data/work \
  --bench soleval=data/bench/soleval \
  --bench soliditybench_val=data/bench/soliditybench_val \
  --bench soliditybench_test=data/bench/soliditybench_test
```

Pass 1 and pass 3 parallelise across CPU cores. Pass 2 keeps one MinHash (128 × 8 bytes)
per surviving file in memory, so ~2–3M survivors need roughly 8–16 GB of RAM. Use a
machine with 32+ GB and 16+ cores for the full run.

## Verification gate and SFT pairs (after the full run)

Every kept file comes from a contract Sourcify verified, so its exact compilation (all source
files at their original paths, compiler version, settings) is on record. `verify` recompiles
it, keeps only what type-checks, and cuts one pair per implemented function from the
compiler's AST: the contract with that body replaced by `{ /* FILL_ME */ }`, a spec, and the
reference body. The same splice-and-recompile check scores model outputs later
(`verify.check_completion`).

```bash
python -m contract_corpus.verify link    --work data/work        # map files to compilations, fetch settings (column reads, no bytecode)
python -m contract_corpus.verify sources --work data/work --raw 'data/raw/sources/*.parquet'
python -m contract_corpus.verify pairs   --work data/work --limit 50000   # recompile a sample of compilations
python -m contract_corpus.verify audit   --work data/work --out data/audit          # 200 NatSpec pairs to hand-check
# LLM specs for undocumented functions (one request per distinct body; contract shown as an outline)
python -m contract_corpus.verify spec-requests --work data/work --out haiku.jsonl --model claude-haiku-5-5 [--limit N]
python scripts/batch_specs.py estimate haiku.jsonl                    # cost estimate, sends nothing
python scripts/batch_specs.py submit   haiku.jsonl --run haiku --yes  # needs ANTHROPIC_API_KEY
python scripts/batch_specs.py download haiku.batches.json --out haiku.results.jsonl
python -m contract_corpus.verify spec-ingest --work data/work haiku.results.jsonl --name haiku
python -m contract_corpus.verify sft --work data/work --out data/sft [--spec-run haiku]   # train.jsonl / val.jsonl, chat format
```

Functions with NatSpec use it as the spec; the rest get an LLM-written spec. Pairs are
deduplicated by body, bodies of 3–120 lines are kept, contexts are capped at 24K characters,
and train/val are split by source file.

## What each stage does

| Stage | Module | Rule |
|---|---|---|
| Unflatten | `flatten.py` | Split Etherscan-style flattened files at `// File:` markers; copy the SPDX line to every part |
| Licence | `licence.py` | Admit MIT/Apache/BSD/ISC/CC0/Unlicense and GPL/LGPL/MPL; reject AGPL, BUSL, CC-BY-NC, UNLICENSED and files with no licence. A file with any rejected section is rejected |
| Exact dedup | `normalize.exact_hash` | SHA-256 of the text without comments and whitespace |
| Structural dedup | `normalize.structural_hash` | SHA-256 of the token stream with identifiers renamed (renamed clones) |
| Near dedup | `dedup.py` | MinHash LSH, 5-gram shingles, Jaccard ≥ 0.85 |
| Decontamination | `decontam.py` | 13-gram overlap: ≥ 50 % of the document in benchmarks, or ≥ 80 % of any single benchmark item inside the document, or a renamed clone |
| Library split | `flatten.library_of` | OpenZeppelin, Uniswap, Chainlink, solmate, solady, forge-std … go to a separate pool |
| Metadata | `meta.py` | `pragma`, minimum solc minor, OpenZeppelin version, NatSpec coverage, contract kinds |
| Tokens | `tokens.py` | Base model's tokenizer (default Qwen2.5-Coder) |

Every output row keeps `source_hash` (Sourcify's key), `part_idx`, `declared_path`,
`spdx_ids`, all hashes and scores, and a `drop_reason` (null = kept).

## First results (9 of 674 Sourcify shards, 90,000 files)

| Funnel step | Parts |
|---|---|
| After unflattening | 170,794 |
| Dropped: licence | 74,339 |
| Dropped: exact or structural duplicate | 37,099 |
| Dropped: near duplicate | 16,429 |
| Dropped: benchmark contamination | 6,375 |
| Dropped: too small / not a contract / too large | 2,872 |
| Moved to library pool | 781 |
| **Kept for training** | **32,899 parts, 67.97M tokens** |

Kept parts: median 1,003 tokens, mean 2,065, p90 5,102, p99 14,338. 4.1 % of parts exceed
8,192 tokens but hold 26 % of the tokens. 24.6 % of 499,567 functions carry NatSpec;
11,840 parts have at least one documented function.

Extrapolating survivors over 1, 3, 5 and 9 shards with a power law (exponent 0.898) puts
the full corpus at about 1.6M training parts and 3.3B tokens (5.1B if growth were linear).
Treat this as an upper estimate: the sample shards are far apart in time, so they share
fewer duplicates than neighbouring shards will.
