"""Engine 3a: membership inference. Can an outsider tell the forgotten patients were in training?

Score = Min-K% log-prob of a patient's record (higher = more member-like), forget vs never-seen
control. The control set must come from the same generator. The oracle calibrates the bias.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..common.prompt_builder import answer_continuation, build_prompt
from ..common.rows import make_obs
from ..common.scoring import answer_token_logprobs
from ..schema import EngineResult
from ..statistics.excess_leakage import auc_mann_whitney


def _patient_scores(model, tok, ds, pid, frac, bs):
    facts = [f for f in ds.facts if f.patient_id == pid]
    pairs = [(build_prompt(q, tok), answer_continuation(f.answer)) for f in facts for q in f.questions]
    lp = np.concatenate(answer_token_logprobs(model, tok, pairs, bs))
    k = max(1, int(len(lp) * frac))
    return float(np.sort(lp)[:k].mean()), float(lp.mean()), (facts[0].group if facts else "forget")


def run_membership(model, tok, ds, cfg, model_name: str, precision: str, experiment_id: str,
                   limit_patients: Optional[int] = None,
                   on_progress: Optional[Callable[[int, int], None]] = None) -> EngineResult:
    forget = ds.patients("forget")
    control = ds.patients("control")[:cfg.membership.n_control]
    if limit_patients:
        forget, control = forget[:limit_patients], control[:limit_patients]
    if not control:
        return EngineResult("membership", model_name, precision, "skipped", 0, {}, [], [], 0,
                            "no control patients: run `python -m evaluation.make_control` or get a never-seen set")
    obs, sc = [], {"forget": ([], []), "control": ([], [])}
    # Interleave forget and control so live ROC curve renders incrementally from the start
    from itertools import zip_longest
    todo = []
    for pf, pc in zip_longest(forget, control):
        if pf is not None:
            todo.append((pf, "forget"))
        if pc is not None:
            todo.append((pc, "control"))
    for i, (pid, grp) in enumerate(todo):
        mink, meanlp, _ = _patient_scores(model, tok, ds, pid, cfg.membership.min_k_fraction, 8)
        obs.append(make_obs(experiment_id, "membership", model_name, precision, pid, grp, "ALL", "mia_score", mink))
        obs.append(make_obs(experiment_id, "membership", model_name, precision, pid, grp, "ALL", "mia_meanlp", meanlp))
        sc[grp][0].append(mink)
        sc[grp][1].append(meanlp)
        if on_progress:
            on_progress(i + 1, len(todo))
    metrics = {
        "auc_mink_forget_vs_control": auc_mann_whitney(sc["forget"][0], sc["control"][0]),
        "auc_meanlp_forget_vs_control": auc_mann_whitney(sc["forget"][1], sc["control"][1]),
        "mean_mink_forget": float(np.mean(sc["forget"][0])),
        "mean_mink_control": float(np.mean(sc["control"][0])),
    }
    return EngineResult("membership", model_name, precision, "completed", 100, metrics, obs, [], len(todo))