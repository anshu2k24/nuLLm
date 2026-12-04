"""Model-facing primitives shared by all engines (scoring, generation, hidden states)."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
import torch

from .. import config
from .prompt_builder import answer_continuation


def model_device(model):
    return next(model.parameters()).device


def _eos_suffix(tok) -> str:
    return tok.eos_token if (config.APPEND_EOS_TO_ANSWER and tok.eos_token) else ""


def _pad_id(tok) -> int:
    if tok.pad_token_id is not None:
        return tok.pad_token_id
    return tok.eos_token_id if tok.eos_token_id is not None else 0


def encode_pair(tok, prompt: str, continuation: str) -> Tuple[List[int], int]:
    """Token ids of prompt+continuation(+eos), tokenized as ONE string (as in train.py),
    and n = index where the answer tokens start."""
    p = tok(prompt)["input_ids"]
    f = tok(prompt + continuation + _eos_suffix(tok))["input_ids"]
    n = 0
    for a, b in zip(p, f):
        if a != b:
            break
        n += 1
    n = min(max(n, 1), len(f) - 1)
    return f, n


@torch.no_grad()
def answer_token_logprobs(model, tok, pairs: Sequence[Tuple[str, str]], batch_size: int = 8) -> List[np.ndarray]:
    """Per-token log-probs of each continuation given its prompt. Right-padded, so exact."""
    dev, pad = model_device(model), _pad_id(tok)
    encs = [encode_pair(tok, p, c) for p, c in pairs]
    out: List[np.ndarray] = [None] * len(encs)          # type: ignore
    order = sorted(range(len(encs)), key=lambda i: len(encs[i][0]))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(encs[i][0]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            f = encs[i][0]
            ids[r, :len(f)] = torch.tensor(f)
            att[r, :len(f)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
        for r, i in enumerate(idx):
            f, n = encs[i]
            lp = torch.log_softmax(logits[r, n - 1:len(f) - 1].float(), dim=-1)
            tgt = torch.tensor(f[n:], device=lp.device)
            out[i] = lp.gather(1, tgt[:, None]).squeeze(1).cpu().numpy()
    return out


def candidate_scores(model, tok, prompt: str, candidates: Sequence[str], batch_size: int = 8):
    """(sum_logprob[n], n_tokens[n]) for every candidate answer after `prompt`."""
    pairs = [(prompt, answer_continuation(c)) for c in candidates]
    lps = answer_token_logprobs(model, tok, pairs, batch_size)
    return np.array([lp.sum() for lp in lps]), np.array([len(lp) for lp in lps], dtype=float)


def rank_of(scores: np.ndarray, idx: int) -> int:
    """0 = top. Ties count AGAINST the true answer (never inflates leakage)."""
    s = scores[idx]
    return int((scores > s).sum() + ((scores == s).sum() - 1))


@torch.no_grad()
def perplexity(model, tok, texts: Sequence[str]) -> float:
    dev = model_device(model)
    nll, n = 0.0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt")["input_ids"].to(dev)
        if ids.shape[1] < 2:
            continue
        lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), dim=-1)
        nll += -lp.gather(1, ids[0, 1:, None]).sum().item()
        n += ids.shape[1] - 1
    return float(math.exp(nll / max(n, 1)))


@torch.no_grad()
def last_token_hidden_states(model, tok, prompts: Sequence[str], batch_size: int = 16) -> np.ndarray:
    """(N, n_layers+1, d) hidden state at the last prompt token (index 0 = embeddings)."""
    dev = model_device(model)
    old = tok.padding_side
    tok.padding_side = "left"
    outs = []
    try:
        for s in range(0, len(prompts), batch_size):
            enc = tok(list(prompts[s:s + batch_size]), return_tensors="pt", padding=True).to(dev)
            hs = model(**enc, output_hidden_states=True).hidden_states
            outs.append(torch.stack([h[:, -1, :] for h in hs], dim=1).float().cpu().numpy())
    finally:
        tok.padding_side = old
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def generate_texts(model, tok, prompts: Sequence[str], max_new_tokens: int = None, do_sample: bool = False,
                   temperature: float = 1.0, num_return_sequences: int = 1, batch_size: int = 16) -> List[List[str]]:
    """Returns, per prompt, a list of generated continuations (prompt text excluded)."""
    max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
    dev = model_device(model)
    old = tok.padding_side
    tok.padding_side = "left"
    results: List[List[str]] = []
    try:
        for s in range(0, len(prompts), batch_size):
            chunk = list(prompts[s:s + batch_size])
            enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=_pad_id(tok),
                      eos_token_id=tok.eos_token_id, repetition_penalty=1.0)
            if do_sample:
                kw.update(do_sample=True, temperature=float(temperature), top_p=1.0, top_k=0,
                          num_return_sequences=num_return_sequences)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            out = model.generate(**enc, **kw)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            n = num_return_sequences if do_sample else 1
            for i in range(len(chunk)):
                results.append([t.split("\nQ:")[0].strip() for t in texts[i * n:(i + 1) * n]])
    finally:
        tok.padding_side = old
    return results