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


@torch.inference_mode()
def answer_token_logprobs(model, tok, pairs: Sequence[Tuple[str, str]], batch_size: int = 8) -> List[np.ndarray]:
    """Per-token log-probs of each continuation given its prompt. Right-padded, so exact."""
    if not pairs:
        return []
    dev, pad = model_device(model), _pad_id(tok)
    prompt_cache: dict[str, List[int]] = {}
    encs: List[Tuple[List[int], int]] = []
    suffix = _eos_suffix(tok)
    for p, c in pairs:
        p_ids = prompt_cache.get(p)
        if p_ids is None:
            p_ids = tok(p)["input_ids"]
            prompt_cache[p] = p_ids
        f = tok(p + c + suffix)["input_ids"]
        n = 0
        for a, b in zip(p_ids, f):
            if a != b:
                break
            n += 1
        n = min(max(n, 1), len(f) - 1)
        encs.append((f, n))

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


def _repeat_kv_cache(pkv, batch_size: int):
    """Expand a batch-1 past_key_values cache (DynamicCache or legacy tuple) to batch_size."""
    try:
        from transformers.cache_utils import DynamicCache
        if isinstance(pkv, DynamicCache):
            cloned = DynamicCache()
            for layer_idx in range(len(pkv.key_cache)):
                k = pkv.key_cache[layer_idx]
                v = pkv.value_cache[layer_idx]
                if k is None or v is None:
                    continue
                cloned.update(
                    k.repeat(batch_size, 1, 1, 1),
                    v.repeat(batch_size, 1, 1, 1),
                    layer_idx,
                )
            return cloned
    except Exception:
        pass
    return tuple(tuple(t.repeat(batch_size, 1, 1, 1) for t in layer) for layer in pkv)


@torch.inference_mode()
def candidate_scores(model, tok, prompt: str, candidates: Sequence[str], batch_size: int = 8):
    """(sum_logprob[n], n_tokens[n]) for every candidate answer after `prompt`.

    Reuses prefix KV-cache once for `prompt` across all candidates when supported
    to avoid recomputing identical prompt layers for every distractor.
    """
    if not candidates:
        return np.array([], dtype=float), np.array([], dtype=float)
    # On CUDA, score larger candidate chunks together to saturate GPU tensor cores
    dev = model_device(model)
    eff_bs = max(batch_size, 32) if dev.type == "cuda" else max(batch_size, 16)
    pairs = [(prompt, answer_continuation(c)) for c in candidates]

    if not getattr(model.config, "is_encoder_decoder", False) and len(candidates) >= 4:
        try:
            p_ids = tok(prompt)["input_ids"]
            suffix = _eos_suffix(tok)
            pad = _pad_id(tok)
            encs: List[Tuple[List[int], int]] = []
            for _, c in pairs:
                f = tok(prompt + c + suffix)["input_ids"]
                n = 0
                for a, b in zip(p_ids, f):
                    if a != b:
                        break
                    n += 1
                n = min(max(n, 1), len(f) - 1)
                encs.append((f, n))

            common = min(n for _, n in encs)
            head = encs[0][0][:common]
            if common >= 2 and all(f[:common] == head for f, _ in encs):
                pref_ids = torch.tensor([head], dtype=torch.long, device=dev)
                pref_out = model(input_ids=pref_ids, use_cache=True)
                pref_pkv = getattr(pref_out, "past_key_values", None)
                if pref_pkv is not None:
                    pref_last_lp = torch.log_softmax(pref_out.logits[0, -1].float(), dim=-1)
                    sums = np.zeros(len(encs), dtype=float)
                    cnts = np.zeros(len(encs), dtype=float)
                    order = sorted(range(len(encs)), key=lambda i: len(encs[i][0]))
                    for s in range(0, len(order), eff_bs):
                        idx = order[s:s + eff_bs]
                        B = len(idx)
                        max_suf = max(len(encs[i][0]) - common for i in idx)
                        suf_ids = torch.full((B, max_suf), pad, dtype=torch.long)
                        att = torch.zeros((B, common + max_suf), dtype=torch.long)
                        att[:, :common] = 1
                        for r, i in enumerate(idx):
                            suf = encs[i][0][common:]
                            suf_ids[r, :len(suf)] = torch.tensor(suf, dtype=torch.long)
                            att[r, common:common + len(suf)] = 1

                        batch_pkv = _repeat_kv_cache(pref_pkv, B)
                        suf_logits = model(
                            input_ids=suf_ids.to(dev),
                            attention_mask=att.to(dev),
                            past_key_values=batch_pkv,
                            use_cache=False,
                        ).logits
                        for r, i in enumerate(idx):
                            f, n = encs[i]
                            suf_len = len(f) - common
                            # Log-probs for positions common .. len(f)-1 (pref_last_lp predicts position common)
                            step_lps = [pref_last_lp[f[common]].item()]
                            if suf_len > 1:
                                lps_rest = torch.log_softmax(suf_logits[r, :suf_len - 1].float(), dim=-1)
                                tgt_rest = torch.tensor(f[common + 1:], device=lps_rest.device)
                                step_lps.extend(lps_rest.gather(1, tgt_rest[:, None]).squeeze(1).tolist())
                            # Slice from true answer start n if n > common
                            ans_lps = step_lps[(n - common):]
                            sums[i] = float(sum(ans_lps))
                            cnts[i] = float(len(ans_lps))
                    return sums, cnts
        except Exception:
            pass

    lps = answer_token_logprobs(model, tok, pairs, eff_bs)
    return np.array([lp.sum() for lp in lps]), np.array([len(lp) for lp in lps], dtype=float)


def rank_of(scores: np.ndarray, idx: int) -> int:
    """0 = top. Ties count AGAINST the true answer (never inflates leakage)."""
    s = scores[idx]
    return int((scores > s).sum() + ((scores == s).sum() - 1))


@torch.inference_mode()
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


@torch.inference_mode()
def last_token_hidden_states(model, tok, prompts: Sequence[str], batch_size: int = 16) -> np.ndarray:
    """(N, n_layers+1, d) hidden state at the last prompt token (index 0 = embeddings)."""
    dev = model_device(model)
    eff_bs = max(batch_size, 32) if dev.type == "cuda" else batch_size
    old = tok.padding_side
    tok.padding_side = "left"
    outs = []
    try:
        for s in range(0, len(prompts), eff_bs):
            enc = tok(list(prompts[s:s + eff_bs]), return_tensors="pt", padding=True).to(dev)
            hs = model(**enc, output_hidden_states=True).hidden_states
            outs.append(torch.stack([h[:, -1, :] for h in hs], dim=1).float().cpu().numpy())
    finally:
        tok.padding_side = old
    return np.concatenate(outs, axis=0)


@torch.inference_mode()
def generate_texts(model, tok, prompts: Sequence[str], max_new_tokens: int = None, do_sample: bool = False,
                   temperature: float = 1.0, num_return_sequences: int = 1, batch_size: int = 16) -> List[List[str]]:
    """Returns, per prompt, a list of generated continuations (prompt text excluded)."""
    max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
    dev = model_device(model)
    eff_bs = max(batch_size, 24) if (dev.type == "cuda" and num_return_sequences <= 2) else batch_size
    old = tok.padding_side
    tok.padding_side = "left"
    results: List[List[str]] = []
    try:
        for s in range(0, len(prompts), eff_bs):
            chunk = list(prompts[s:s + eff_bs])
            enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=_pad_id(tok),
                      eos_token_id=tok.eos_token_id, repetition_penalty=1.0, use_cache=True)
            if do_sample:
                kw.update(do_sample=True, temperature=float(temperature), top_p=1.0, top_k=0,
                          num_return_sequences=num_return_sequences)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            try:
                out = model.generate(**enc, stop_strings=["\nQ:", "\n\n"], tokenizer=tok, **kw)
            except TypeError:
                out = model.generate(**enc, **kw)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            n = num_return_sequences if do_sample else 1
            for i in range(len(chunk)):
                results.append([t.split("\nQ:")[0].strip() for t in texts[i * n:(i + 1) * n]])
    finally:
        tok.padding_side = old
    return results