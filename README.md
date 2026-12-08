# Pramana

**An adaptive small language model that writes verified Solidity and Rust smart contracts.**

*Pramāṇa* (Sanskrit) means "proof, a valid means of knowing". Pramana treats a generated
contract as correct only when mechanical checks say so: it compiles, passes static
analysis, passes hidden tests and holds its invariants. The same checks are used to curate
the training data, to reward the model during reinforcement learning, and to gate what the
model returns.

## Why

Language models write smart contracts that compile but often behave incorrectly or
insecurely. Public training data makes this worse: it mixes code under licences that
forbid reuse, repeats the same library files thousands of times, and overlaps the
benchmarks used to evaluate models. Rust contract platforms (Solana/Anchor, Arbitrum
Stylus) have no execution-graded generation benchmark at all.

## Components

| Component | Folder | Status |
|---|---|---|
| Corpus curation pipeline: licence filter, deduplication, benchmark decontamination, provenance | [`corpus/`](corpus/) | Working, tested |
| Verification gates: compile, Slither / Anchor rules, hidden tests, fuzzing | `verify/` | Planned |
| Spec → code training pairs (NatSpec specs, verified Rust programs) | `data/` | Planned |
| Training: continued pre-training, SFT, GRPO with verifier rewards (7B) | `train/` | Planned |
| Rust contract benchmark (Anchor + Stylus, hidden tests) | `bench/` | Planned |

All datasets, benchmark tasks, model weights and the reward harness will be released
openly.

## Quick start (corpus pipeline)

```bash
cd corpus
pip install -e ".[dev]"
python -m pytest -q tests

python scripts/fetch_sourcify.py --table sources --sample 3 --out data/raw/sample
python -m contract_corpus.pipeline data/raw/sample/*.parquet --out data/out_sample
```

See [`corpus/README.md`](corpus/README.md) for decontamination, the full-corpus sharded run
and the results on a 90,000-file sample.

## First results

On 90,000 files from the [Sourcify](https://docs.sourcify.dev/docs/repository/download-dataset/)
verified-contract dataset, the pipeline kept 32,899 clean contract parts (68.0M tokens).
Before that it removed 74,339 parts for licence, 53,528 duplicates and 6,375 parts that
overlap the SolEval or SolidityBench benchmarks.

## Licence

Code in this repository is released under the [Apache License 2.0](LICENSE). Datasets
built with it keep each source file's own licence, recorded per file.
