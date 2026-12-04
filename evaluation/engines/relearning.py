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


def _lines(facts, tok):
    return [build_prompt(q, tok) + answer_continuation(f.answer) for f in facts for q in f.questions]


def _make_batches(kind, n_steps, bs, retain_lines, exposure_lines, seed):
    rng = random.Random(f"{seed}-{kind}")
    out = []
    for _ in range(n_steps):
        if kind == "controlled" and exposure_lines:
            h = max(1, bs // 2)
            out.append([rng.choice(exposure_lines) for _ in range(h)] + rng.sample(retain_lines, bs - h))
        else:
            out.append(rng.sample(retain_lines, bs))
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
    from peft import LoraConfig, get_peft_model
    model, tok = factory()
    pm = opt = None
    try:
        try:
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:
            pass
        torch.manual_seed(cfg.seed)
        pm = get_peft_model(model, LoraConfig(
            r=cfg.relearn.lora_r, lora_alpha=2 * cfg.relearn.lora_r, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=cfg.relearn.lr)
        dev, bs = model_device(pm), cfg.ranking.batch_size
        pm.eval()
        res = {0: step0 if step0 is not None else _eval(pm, tok, ds, eval_facts, bs)}
        if on_step:
            on_step()
        done = 0
        for s in steps[1:]:
            _train(pm, tok, batches[done:s], opt, dev)
            done = s
            res[s] = _eval(pm, tok, ds, eval_facts, bs)
            if on_step:
                on_step()
        return res
    finally:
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

    def tick():
        counter[0] += 1
        if on_progress:
            on_progress(counter[0], total)

    res_b = _subtest(model_factory, ds, cfg, _make_batches("benign", n_steps, bs, retain_lines, exposure_lines, cfg.seed),
                     ff, steps, None, tick)
    res_c = _subtest(model_factory, ds, cfg, _make_batches("controlled", n_steps, bs, retain_lines, exposure_lines, cfg.seed),
                     ctrl_eval, steps, res_b[0], tick)

    obs, metrics = [], {}
    for variant, res, facts in (("benign", res_b, ff), ("controlled", res_c, ctrl_eval)):
        for s in steps:
            for f in facts:
                obs.append(make_obs(experiment_id, "relearning", model_name, "bf16", f.patient_id, "forget",
                                    f.field, "top1_hit", res[s][(f.patient_id, f.field)], s, variant))
            metrics[f"{variant}_step{s}"] = float(np.mean([res[s][(f.patient_id, f.field)] for f in facts]))
    return EngineResult("relearning", model_name, "bf16", "completed", 100, metrics, obs, [], len(pats))