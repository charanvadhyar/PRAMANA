"""LoRA / QLoRA supervised fine-tuning on Pramana SFT pairs (chat-format JSONL from `verify sft`).

Loss is computed on the assistant turn only (the function body). Long examples are dropped,
not truncated, so no target is cut off.

Benchmark (measure speed and cost, ~20-40 min):
  python train/sft_lora.py --train data/sft/train.jsonl --out runs/bench --benchmark-steps 60 --usd-per-hour 2.5

Full run (one GPU):
  python train/sft_lora.py --train data/sft/train.jsonl --val data/sft/val.jsonl --out runs/sft1 \
      --epochs 1 --hub-repo <user>/pramana-sft1
Several GPUs (one node):
  torchrun --nproc_per_node 4 train/sft_lora.py ...same args...

Checkpoints go to --out and, with --hub-repo, to a private Hugging Face repo (needs HF_TOKEN),
so a lost Colab session can pick up again: rerun the same command and it resumes from the
last checkpoint in --out. Use --cache-dir on Drive to skip re-tokenising.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)

IGNORE = -100


def load_jsonl(path: str, limit: int | None, seed: int) -> tuple[list[dict], int]:
    """Rows (a random subset of `limit` if given) and the file's total row count."""
    rows = [json.loads(line) for line in open(path)]
    total = len(rows)
    if limit and limit < total:
        rows = random.Random(seed).sample(rows, limit)
    return rows, total


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    """input_ids for the whole chat; labels only on the final assistant turn."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len or f_ids[:len(p_ids)] != p_ids:
        return None
    return {"input_ids": f_ids, "labels": [IGNORE] * len(p_ids) + f_ids[len(p_ids):]}


def build(tok, rows: list[dict], max_len: int, chunk: int = 2000) -> tuple[Dataset, dict]:
    """Batch-tokenise (the fast tokenizer runs each batch in parallel); same result as encode()."""
    out, dropped = [], 0
    for i in range(0, len(rows), chunk):
        part = [r["messages"] for r in rows[i:i + chunk]]
        prompts = [tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True) for m in part]
        fulls = [tok.apply_chat_template(m, tokenize=False) for m in part]
        P = tok(prompts, add_special_tokens=False)["input_ids"]
        F = tok(fulls, add_special_tokens=False)["input_ids"]
        for p_ids, f_ids in zip(P, F):
            if len(f_ids) > max_len or f_ids[:len(p_ids)] != p_ids:
                dropped += 1
            else:
                out.append({"input_ids": f_ids, "labels": [IGNORE] * len(p_ids) + f_ids[len(p_ids):]})
        print(f"tokenised {min(i + chunk, len(rows))}/{len(rows)}", flush=True)
    n_tok = sum(len(e["input_ids"]) for e in out)
    n_tgt = sum(len(e["input_ids"]) - e["labels"].count(IGNORE) for e in out)
    return Dataset.from_list(out), dict(examples=len(out), dropped_too_long=dropped, tokens=n_tok, target_tokens=n_tgt)


def cached_build(tok, path: str, limit, seed, max_len, model, cache_root: str | None) -> tuple[Dataset, dict, int]:
    """Tokenise once and keep the result (e.g. on Drive) so a restarted session skips it."""
    import hashlib
    key = hashlib.sha1(f"{os.path.abspath(path)}|{os.path.getsize(path)}|{limit}|{seed}|{max_len}|{model}".encode()).hexdigest()[:12]
    d = os.path.join(cache_root, f"tok_{os.path.basename(path)}_{key}") if cache_root else None
    if d and os.path.exists(os.path.join(d, "info.json")):
        info = json.load(open(os.path.join(d, "info.json")))
        print(f"using tokenised cache {d}", flush=True)
        return Dataset.load_from_disk(d), info["info"], info["total_rows"]
    rows, total = load_jsonl(path, limit, seed)
    print(f"loaded {len(rows)} of {total} examples from {path}", flush=True)
    ds, info = build(tok, rows, max_len)
    if d:
        ds.save_to_disk(d)
        json.dump(dict(info=info, total_rows=total), open(os.path.join(d, "info.json"), "w"))
    return ds, info, total


class Collator:
    """Right-pad to the longest example in the batch."""

    def __init__(self, pad_id: int):
        self.pad = pad_id

    def __call__(self, feats: list[dict]) -> dict:
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad, dtype=torch.long)
        lab = torch.full((len(feats), n), IGNORE, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            k = len(f["input_ids"])
            ids[i, :k] = torch.tensor(f["input_ids"])
            lab[i, :k] = torch.tensor(f["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class Throughput(TrainerCallback):
    """Real (non-padding) tokens per second across all GPUs, and what a full epoch would cost."""

    def __init__(self, epoch_tokens: int, usd_per_hour: float | None, world: int, skip: int = 5):
        self.epoch_tokens, self.usd, self.world, self.skip = epoch_tokens, usd_per_hour, world, skip
        self.t0 = self.tok0 = None
        self.tokens = 0

    def on_step_begin(self, args, state, control, **kw):
        if state.global_step == self.skip:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t0, self.tok0 = time.time(), self.tokens

    def count(self, n: int):
        self.tokens += n

    def report(self, state) -> dict | None:
        if self.t0 is None or state.global_step <= self.skip:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - self.t0
        tps = (self.tokens - self.tok0) * self.world / dt
        hours = self.epoch_tokens / tps / 3600
        r = dict(tokens_per_sec=round(tps), epoch_hours=round(hours, 2),
                 peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None)
        if self.usd:
            r["epoch_usd"] = round(hours * self.usd, 2)
        return r

    def on_log(self, args, state, control, logs=None, **kw):
        r = self.report(state)
        if r and state.is_world_process_zero:
            print(f"[throughput] step {state.global_step}: {r}", flush=True)


class CountingTrainer(Trainer):
    meter: Throughput | None = None

    def training_step(self, model, inputs, *a, **kw):
        if self.meter is not None:
            self.meter.count(int(inputs["attention_mask"].sum()))
        return super().training_step(model, inputs, *a, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, help="use a random subset of N training examples")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4, help="per-GPU micro-batch")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--qlora", action="store_true", help="4-bit base model (needs bitsandbytes); slower, less memory")
    ap.add_argument("--benchmark-steps", type=int, help="stop after N optimizer steps and print speed/cost")
    ap.add_argument("--usd-per-hour", type=float, help="GPU price, for the cost projection")
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--hub-repo", help="private HF repo for checkpoints (needs HF_TOKEN)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="keep activations instead of recomputing them: ~25-30%% faster, needs more GPU memory")
    ap.add_argument("--cache-dir", help="keep tokenised data here (e.g. on Drive) to skip tokenising after a restart")
    x = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    tok = AutoTokenizer.from_pretrained(x.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t = time.time()
    train_ds, train_info, total_rows = cached_build(tok, x.train, x.limit, x.seed, x.max_len, x.model, x.cache_dir)
    val_ds = cached_build(tok, x.val, 2000, x.seed, x.max_len, x.model, x.cache_dir)[0] if x.val else None
    # with --limit, project the cost of an epoch over the whole file, not just the subset
    n_used = train_info["examples"] + train_info["dropped_too_long"]
    train_info["epoch_tokens_full_file"] = round(train_info["tokens"] * total_rows / n_used)
    print(f"data: {train_info} (tokenised in {time.time() - t:.0f}s)", flush=True)
    print(f"loading {x.model} ...", flush=True)

    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    if x.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    if world > 1:
        kw["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}
    elif torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(x.model, **kw)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if x.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not x.no_grad_ckpt)
    model = get_peft_model(model, LoraConfig(
        r=x.lora_r, lora_alpha=x.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    epoch_tokens = train_info["epoch_tokens_full_file"]
    meter = Throughput(epoch_tokens, x.usd_per_hour, world)
    total_steps = x.benchmark_steps or math.ceil(len(train_ds) / (x.batch * x.grad_accum * world) * x.epochs)
    targs = dict(
        output_dir=x.out, num_train_epochs=x.epochs, max_steps=x.benchmark_steps or -1,
        per_device_train_batch_size=x.batch, per_device_eval_batch_size=x.batch,
        gradient_accumulation_steps=x.grad_accum, learning_rate=x.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)), weight_decay=0.0, bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(),
        gradient_checkpointing=not x.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5 if x.benchmark_steps else 20, save_steps=x.save_steps, save_total_limit=2,
        eval_strategy="steps" if (val_ds is not None and not x.benchmark_steps) else "no",
        eval_steps=x.save_steps, dataloader_num_workers=2,
        report_to="none", seed=x.seed, remove_unused_columns=False, ddp_find_unused_parameters=False,
        push_to_hub=bool(x.hub_repo and not x.benchmark_steps), hub_model_id=x.hub_repo,
        hub_private_repo=True, hub_strategy="checkpoint")
    # batch similar lengths together (less padding); the option was renamed in transformers 5
    import inspect
    accepted = inspect.signature(TrainingArguments.__init__).parameters
    targs.update({"train_sampling_strategy": "group_by_length"} if "train_sampling_strategy" in accepted
                 else {"group_by_length": True})
    if "warmup_steps" not in accepted:
        targs.pop("warmup_steps")
    args = TrainingArguments(**targs)
    trainer = CountingTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                              data_collator=Collator(tok.pad_token_id), callbacks=[meter])
    trainer.meter = meter
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(x.out) if os.path.isdir(x.out) else None
    if last:
        print(f"resuming from {last}", flush=True)
    trainer.train(resume_from_checkpoint=last)

    r = meter.report(trainer.state)
    if trainer.is_world_process_zero():
        summary = dict(model=x.model, qlora=x.qlora, grad_ckpt=not x.no_grad_ckpt, gpus=world, micro_batch=x.batch, grad_accum=x.grad_accum,
                       max_len=x.max_len, data=train_info, throughput=r)
        print("SUMMARY " + json.dumps(summary), flush=True)
        os.makedirs(x.out, exist_ok=True)
        with open(os.path.join(x.out, "throughput.json"), "w") as f:
            json.dump(summary, f, indent=2)
        if not x.benchmark_steps:
            trainer.save_model(os.path.join(x.out, "final"))
            if x.hub_repo:
                trainer.push_to_hub()


if __name__ == "__main__":
    main()
