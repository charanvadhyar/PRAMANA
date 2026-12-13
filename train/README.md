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
