"""
Loads one model at a time (6GB GPU), as BF16 or INT4 (NF4 via bitsandbytes), and frees memory.

INT4 is created by quantising the merged BF16 checkpoint at load time. That is a faithful
stand-in for a deployed 4-bit artifact, and we record which scheme was used.
"""
from __future__ import annotations

import gc
import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .. import config
from ..config import ModelSpec


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def fingerprint(spec: ModelSpec) -> str:
    """Cheap reproducibility id: hash of weight/config file names and sizes."""
    p = Path(spec.path)
    items = sorted((f.name, f.stat().st_size) for f in p.glob("*")
                   if f.suffix in (".safetensors", ".bin", ".json")) if p.exists() else []
    return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def _load_tokenizer(spec: ModelSpec):
    src = spec.path if (Path(spec.path) / "tokenizer_config.json").exists() else config.BASE_MODEL
    tok = AutoTokenizer.from_pretrained(src)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(spec: ModelSpec, precision: str = "bf16") -> Tuple[torch.nn.Module, "AutoTokenizer"]:
    if not Path(spec.path).exists() and spec.adapter_base is None:
        raise FileNotFoundError(f"checkpoint not found: {spec.path}")
    cuda = torch.cuda.is_available()
    kw = {"device_map": {"": 0}} if cuda else {}

    if precision == "int4":
        if not cuda:
            raise RuntimeError("INT4 (bitsandbytes NF4) needs a CUDA GPU")
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False)
    elif precision == "bf16":
        kw["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"unknown precision {precision!r}")

    if spec.adapter_base:                                   # LoRA adapter on a base model
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(spec.adapter_base, **kw)
        model = PeftModel.from_pretrained(model, spec.path)
        if precision == "bf16":
            model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(spec.path, **kw)
    model.eval()
    return model, _load_tokenizer(spec)


@contextmanager
def loaded_model(spec: ModelSpec, precision: str = "bf16"):
    """with loaded_model(spec, 'int4') as (model, tok): ...   (memory freed on exit)"""
    model, tok = load_model(spec, precision)
    try:
        yield model, tok
    finally:
        del model
        free_memory()