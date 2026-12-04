import copy

import pytest
import torch

from evaluation import config


@pytest.fixture(scope="session")
def tiny():
    """A random 2-layer Qwen2 with the real Qwen tokenizer: tests plumbing, not accuracy."""
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
    try:
        tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    except Exception as e:                       # offline
        pytest.skip(f"cannot load tokenizer: {e}")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval(), tok


@pytest.fixture(scope="session")
def ds():
    if not config.FACTS_PATH.exists():
        pytest.skip("facts.json missing")
    from evaluation.common.dataset_loader import load_dataset
    d = load_dataset()
    if not d.patients("control"):
        pytest.skip("run `python -m evaluation.make_control` first")
    return d