# Pramana SFT training

`sft_lora.py` fine-tunes a code model (default `Qwen/Qwen2.5-Coder-7B-Instruct`) with LoRA on the
chat-format pairs written by `python -m contract_corpus.verify sft`. Loss is on the function body
only; examples longer than `--max-len` tokens are dropped rather than truncated.

```bash
pip install -r train/requirements.txt
# 1. benchmark: speed, memory and projected cost of one epoch (~20-40 min on one A100 80GB)
python train/sft_lora.py --train data/sft/train.jsonl --out runs/bench --benchmark-steps 60 --usd-per-hour 2.5
# 2. full run, checkpoints pushed to a private Hub repo (export HF_TOKEN first)
python train/sft_lora.py --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/sft1 \
    --epochs 1 --hub-repo <user>/pramana-sft1
# multi-GPU on one node
torchrun --nproc_per_node 4 train/sft_lora.py ...same args...
```

On Colab, point `--out` and `--cache-dir` at Drive: if the session dies, rerunning the same
command resumes from the last checkpoint and reuses the tokenised data.

`throughput.json` in the output folder records tokens/s across all GPUs, peak memory and the
projected hours (and dollars, with `--usd-per-hour`) for one epoch of the given training file.

## Evaluation on held-out pairs

`generate.py` writes completions for a fixed random sample of `val.jsonl` (same `--seed`, same
pairs for every model); `verify check` splices each generated body into the pair's original,
verified compilation and compiles it, reporting compile rate and exact match per model, plus a
`reference` row (the original bodies) that must compile 100% as a control.

```bash
python train/generate.py --data data/sft/val.jsonl --out gen/base.jsonl --limit 1000
python train/generate.py --data data/sft/val.jsonl --out gen/r2.jsonl --limit 1000 --adapter runs/r2/final
# CPU: a source database for just these contracts, then the check
python -m contract_corpus.verify sources --work W --raw 'raw/*.parquet' --for-sft data/sft/val.jsonl
python -m contract_corpus.verify check --work W gen/base.jsonl gen/r2.jsonl --out results/val_check
```
