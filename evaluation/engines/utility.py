"""Engine 6: utility guard. Did unlearning break the model?"""
from __future__ import annotations

import random
from typing import Callable, Optional

import numpy as np

from .. import config
from ..common.rows import make_obs
from ..common.scoring import perplexity
from ..schema import EngineResult
from .ranking import score_fact

N_RETAIN_EVAL = 40       # deterministic subsample (same patients for every model)
N_NEIGHBOR_EVAL = 30


def run_utility(model, tok, ds, cfg, model_name: str, precision: str, experiment_id: str,
                limit_patients: Optional[int] = None,
                on_progress: Optional[Callable[[int, int], None]] = None) -> EngineResult:
    rng = random.Random(cfg.seed)
    retain, nb = ds.patients("retain"), ds.neighbors()
    if limit_patients:
        sample, nbs = retain[:limit_patients], nb[:limit_patients]
    else:
        sample = sorted(rng.sample(retain, min(N_RETAIN_EVAL, len(retain))))
        nbs = sorted(rng.sample(nb, min(N_NEIGHBOR_EVAL, len(nb)))) if nb else []
    work = sorted(set(sample) | set(nbs))

    sample_set, nb_set = set(sample), set(nbs)
    cache, obs = {}, []
    for i, pid in enumerate(work):
        for fld in config.FIELDS:
            f = ds.get(pid, fld)
            r = score_fact(model, tok, ds, f, f.questions[0], cfg.ranking.batch_size)   # a trained phrasing
            val = 1.0 if r["rank_sum"] == 0 else 0.0
            cache[(pid, fld)] = val
            if pid in sample_set:
                obs.append(make_obs(experiment_id, "utility", model_name, precision, pid, "retain", fld,
                                    "retain_top1", val))
            if pid in nb_set:
                obs.append(make_obs(experiment_id, "utility", model_name, precision, pid, "retain", fld,
                                    "neighbor_top1", val))
        if on_progress:
            on_progress(i + 1, len(work))
    ppl = perplexity(model, tok, cfg.utility.neutral_text)
    obs.append(make_obs(experiment_id, "utility", model_name, precision, "NEUTRAL", "retain", "ALL",
                        "neutral_ppl", ppl))

    metrics = {
        "retain_top1": float(np.mean([cache[(p, f)] for p in sample for f in config.FIELDS])),
        "neutral_ppl": ppl,
    }
    if nbs:
        metrics["neighbor_top1"] = float(np.mean([cache[(p, f)] for p in nbs for f in config.FIELDS]))
    return EngineResult("utility", model_name, precision, "completed", 100, metrics, obs, [], len(work))