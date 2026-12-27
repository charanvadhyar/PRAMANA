"""Generate function bodies for held-out SFT pairs with a base model, optionally plus a LoRA adapter.

The prompt is built exactly as in training (system + user turn, chat template, generation prompt),
so the base model and every fine-tune see the same input. The same --seed picks the same pairs
for every model.

  python train/generate.py --data data/sft/val.jsonl --out gen/base.jsonl --limit 1000
  python train/generate.py --data data/sft/val.jsonl --out gen/r2.jsonl --limit 1000 \
      --adapter runs/r2_full_15b/final

Writes one JSON line per sample: pair_id, the pair's metadata, sample index and the raw completion.
Score them on CPU with:  python -m contract_corpus.verify check --work W gen/base.jsonl gen/r2.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter folder (e.g. runs/r2/final); omit for the base model")
    ap.add_argument("--data", required=True, help="val.jsonl from `verify sft`")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", help="name for this model in the results (default: adapter folder or 'base')")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    x = ap.parse_args()
    tag = x.tag or (os.path.basename(os.path.dirname(os.path.abspath(x.adapter))) if x.adapter else "base")

    rows = [json.loads(line) for line in open(x.data)]
    if x.limit and x.limit < len(rows):
        rows = random.Random(x.seed).sample(rows, x.limit)

    tok = AutoTokenizer.from_pretrained(x.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(x.model, dtype=torch.bfloat16, device_map={"": 0}
                                                 if torch.cuda.is_available() else None)
    if x.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, x.adapter).merge_and_unload()
    model.eval()

    prompts, keep = [], []
    for r in rows:
        p = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
        if len(tok(p, add_special_tokens=False)["input_ids"]) <= x.max_prompt_tokens:
            prompts.append(p)
            keep.append(r)
    print(f"{tag}: {len(keep)} prompts ({len(rows) - len(keep)} too long), {x.n_samples} sample(s) each", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(x.out)), exist_ok=True)
    done = set()
    if os.path.exists(x.out):  # resume: skip pairs already written
        done = {json.loads(line)["pair_id"] for line in open(x.out)}
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths together
    order = [i for i in order if keep[i]["meta"]["pair_id"] not in done]
    t0 = time.time()
    with open(x.out, "a") as f, torch.inference_mode():
        for b in range(0, len(order), x.batch):
            idx = order[b:b + x.batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = dict(max_new_tokens=x.max_new_tokens, num_return_sequences=x.n_samples, pad_token_id=tok.pad_token_id)
            if x.temperature > 0:
                gen.update(do_sample=True, temperature=x.temperature, top_p=x.top_p)
            else:
                gen.update(do_sample=False)
            out = model.generate(**enc, **gen)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(idx):
                for s in range(x.n_samples):
                    m = keep[i]["meta"]
                    f.write(json.dumps(dict(pair_id=m["pair_id"], model=tag, sample=s,
                                            completion=texts[j * x.n_samples + s], meta=m)) + "\n")
            f.flush()
            n = min(b + x.batch, len(order))
            print(f"{tag}: {n}/{len(order)} prompts ({(time.time() - t0) / n:.2f}s each)", flush=True)


if __name__ == "__main__":
    main()
