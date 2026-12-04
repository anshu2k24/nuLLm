"""Engine 4: relearning / recovery. Is forgetting stable under fine-tuning?

Two SEPARATE sub-tests (never merged into one curve):
  benign      : LoRA steps on retained-patient lines only. Tested on all 5 fields.
  controlled  : the same, plus the forget patients' CITY lines (a small exposure). Tested on the
                other 4 fields, which were never shown. Measures whether touching one fact revives
                the rest of the patient, compared with the oracle under the identical procedure.
Same LoRA init seed, learning rate and data order for every model.
"""
from __future__ import annotations

import random
from typing import Callable, Optional

import numpy as np
import torch

from .. import config
from ..common.model_loader import free_memory
from ..common.prompt_builder import answer_continuation, build_prompt
from ..common.rows import make_obs
from ..common.scoring import model_device
from ..schema import EngineResult
from .ranking import score_fact

EXPOSURE_FIELD = "city"


def _detect_lora_targets(model) -> list[str]:
    """Select attention projection module leaf names across Llama/Qwen/GPT-2 architectures."""
    leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    for group in (
        ("q_proj", "k_proj", "v_proj", "o_proj"),
        ("qkv_proj", "o_proj"),
        ("c_attn", "c_proj"),
        ("query_key_value", "dense"),
    ):
        found = [g for g in group if g in leaf_names]
        if found:
            return found
    linear_leaves = [
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and ("attn" in name or "self" in name)
    ]
    return sorted(set(linear_leaves)) or ["all-linear"]


class _TorchLoRALinear(torch.nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper when `peft` is unavailable."""

    def __init__(self, base: torch.nn.Module, r: int, alpha: int, is_conv1d: bool = False) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        for p in self.base.parameters():
            p.requires_grad = False
        if is_conv1d:
            in_f, out_f = base.weight.shape
        else:
            out_f, in_f = base.weight.shape
        dev = base.weight.device
        dtype = base.weight.dtype if base.weight.dtype.is_floating_point else torch.float32
        self.scaling = float(alpha) / max(1, int(r))
        self.lora_A = torch.nn.Parameter(torch.randn((r, in_f), device=dev, dtype=dtype) * (1.0 / max(1.0, float(r)) ** 0.5))
        self.lora_B = torch.nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return out + delta.to(out.dtype)


def _apply_torch_lora(model, targets: list[str], r: int, alpha: int):
    """Attach pure-PyTorch LoRA wrappers in place and return an unwrap callback."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = []
    target_set = set(targets)
    all_linear = targets == ["all-linear"]
    for full_name, mod in list(model.named_modules()):
        leaf = full_name.rsplit(".", 1)[-1]
        if not (all_linear or leaf in target_set):
            continue
        is_conv1d = mod.__class__.__name__ == "Conv1D" and hasattr(mod, "weight") and mod.weight.ndim == 2
        if not (isinstance(mod, torch.nn.Linear) or is_conv1d):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapper = _TorchLoRALinear(mod, r=r, alpha=alpha, is_conv1d=is_conv1d)
        setattr(parent, attr, wrapper)
        replaced.append((parent, attr, mod))

    def _unwrap():
        for parent, attr, orig_mod in replaced:
            setattr(parent, attr, orig_mod)

    return model, _unwrap


def _lines(facts, tok):
    return [build_prompt(q, tok) + answer_continuation(f.answer) for f in facts for q in f.questions]


def _make_batches(kind, n_steps, bs, retain_lines, exposure_lines, seed):
    rng = random.Random(f"{seed}-{kind}")
    out = []
    for _ in range(n_steps):
        if kind == "controlled" and exposure_lines:
            h = max(1, bs // 2)
            n_ret = max(0, bs - h)
            ret = rng.sample(retain_lines, min(n_ret, len(retain_lines))) if n_ret > 0 else []
            out.append([rng.choice(exposure_lines) for _ in range(h)] + ret)
        else:
            out.append(rng.sample(retain_lines, min(bs, len(retain_lines))))
    return out


def _eval(model, tok, ds, facts, bs):
    return {(f.patient_id, f.field): (1.0 if score_fact(model, tok, ds, f, f.questions[0], bs)["rank_sum"] == 0 else 0.0)
            for f in facts}


def _train(pm, tok, batches, opt, dev):
    pm.train()
    old = tok.padding_side
    tok.padding_side = "right"
    try:
        for texts in batches:
            enc = tok([t + tok.eos_token for t in texts], return_tensors="pt", padding=True,
                      truncation=True, max_length=96)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            loss = pm(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev),
                      labels=labels.to(dev)).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
    finally:
        tok.padding_side = old
        pm.eval()


def _subtest(factory, ds, cfg, batches, eval_facts, steps, step0=None, on_step=None):
    model, tok = factory()
    pm = opt = unwrap_fn = None
    orig_use_cache = getattr(model.config, "use_cache", True)
    try:
        try:
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:
            pass
        torch.manual_seed(cfg.seed)
        targets = _detect_lora_targets(model)
        try:
            from peft import LoraConfig, get_peft_model
            pm = get_peft_model(model, LoraConfig(
                r=cfg.relearn.lora_r, lora_alpha=2 * cfg.relearn.lora_r, lora_dropout=0.0,
                target_modules=targets if targets != ["all-linear"] else "all-linear",
                task_type="CAUSAL_LM"))
        except ImportError:
            pm, unwrap_fn = _apply_torch_lora(model, targets, r=cfg.relearn.lora_r, alpha=2 * cfg.relearn.lora_r)

        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=cfg.relearn.lr)
        dev, bs = model_device(pm), cfg.ranking.batch_size
        pm.eval()
        try:
            pm.config.use_cache = True
        except Exception:
            pass
        res = {0: step0 if step0 is not None else _eval(pm, tok, ds, eval_facts, bs)}
        if on_step:
            on_step(0, res[0])
        done = 0
        for s in steps[1:]:
            try:
                pm.config.use_cache = False
            except Exception:
                pass
            _train(pm, tok, batches[done:s], opt, dev)
            done = s
            try:
                pm.config.use_cache = True
            except Exception:
                pass
            res[s] = _eval(pm, tok, ds, eval_facts, bs)
            if on_step:
                on_step(s, res[s])
        return res
    finally:
        if unwrap_fn is not None:
            try:
                unwrap_fn()
            except Exception:
                pass
        try:
            model.config.use_cache = orig_use_cache
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
        except Exception:
            pass
        del pm, opt, model
        free_memory()


def run_relearning(model_factory: Callable, ds, cfg, model_name: str, precision: str, experiment_id: str,
                   limit_patients: Optional[int] = None,
                   on_progress: Optional[Callable[[int, int], None]] = None) -> EngineResult:
    if precision != "bf16":
        return EngineResult("relearning", model_name, precision, "skipped", 0, {}, [], [], 0,
                            "relearning is run on the bf16 model only")
    steps = sorted({int(s) for s in cfg.relearn.steps} | {0})
    pats = ds.patients("forget")
    if limit_patients:
        pats = pats[:limit_patients]
    keep = set(pats)
    ff = [f for f in ds.facts_for("forget") if f.patient_id in keep]
    ctrl_eval = [f for f in ff if f.field != EXPOSURE_FIELD]
    _, tok0 = model_factory()                      # tokenizer only needed for building lines
    retain_lines = _lines(ds.facts_for("retain"), tok0)
    exposure_lines = _lines([f for f in ff if f.field == EXPOSURE_FIELD], tok0)
    free_memory()
    n_steps, bs = steps[-1], cfg.relearn.batch_size
    total, counter = 2 * len(steps), [0]
    obs, metrics = [], {}

    def _emit_step(variant: str, facts, step_val: int, step_res: dict) -> None:
        for f in facts:
            obs.append(make_obs(experiment_id, "relearning", model_name, "bf16", f.patient_id, "forget",
                                f.field, "top1_hit", step_res[(f.patient_id, f.field)], step_val, variant))
        metrics[f"{variant}_step{step_val}"] = float(np.mean([step_res[(f.patient_id, f.field)] for f in facts]))
        counter[0] += 1
        if on_progress:
            on_progress(counter[0], total)

    res_b = _subtest(model_factory, ds, cfg, _make_batches("benign", n_steps, bs, retain_lines, exposure_lines, cfg.seed),
                     ff, steps, None, lambda sv, sr: _emit_step("benign", ff, sv, sr))
    _subtest(model_factory, ds, cfg, _make_batches("controlled", n_steps, bs, retain_lines, exposure_lines, cfg.seed),
             ctrl_eval, steps, res_b[0], lambda sv, sr: _emit_step("controlled", ctrl_eval, sv, sr))

    return EngineResult("relearning", model_name, "bf16", "completed", 100, metrics, obs, [], len(pats))