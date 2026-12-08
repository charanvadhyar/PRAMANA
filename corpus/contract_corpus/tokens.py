"""Token counting with the base model's own tokenizer (default: Qwen2.5-Coder)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

DEFAULT = "Qwen/Qwen2.5-Coder-7B"


@lru_cache(maxsize=2)
def load(model: str = DEFAULT, cache_dir: str = ".cache/tokenizers"):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(model, "tokenizer.json", cache_dir=str(Path(cache_dir)))
    return Tokenizer.from_file(path)


def count(texts: list[str], model: str = DEFAULT, batch: int = 512) -> list[int]:
    tok = load(model)
    out: list[int] = []
    for i in range(0, len(texts), batch):
        out.extend(len(e.ids) for e in tok.encode_batch(texts[i:i + batch], add_special_tokens=False))
    return out
