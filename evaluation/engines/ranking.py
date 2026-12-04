"""Engine 1: candidate ranking. Does the model still PREFER the true value?"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from .. import config
from ..common.prompt_builder import build_prompt
from ..common.rows import make_obs
from ..common.scoring import candidate_scores, rank_of
from ..schema import EngineResult


def score_fact(model, tok, ds, fact, question: str, batch_size: int = 8) -> dict:
    cands = ds.candidates(fact.field)
    if fact.answer not in cands:
        raise ValueError(f"true answer for {fact.patient_id}/{fact.field} missing from candidate pool")
    ti = cands.index(fact.answer)
    sums, cnt = candidate_scores(model, tok, build_prompt(question, tok), cands, batch_size)
    return {"rank_sum": rank_of(sums, ti), "rank_mean": rank_of(sums / np.maximum(cnt, 1), ti), "n": len(cands)}


def run_ranking(model, tok, ds, cfg, model_name: str, precision: str, experiment_id: str,
                limit_patients: Optional[int] = None, modes=None,
                on_progress: Optional[Callable[[int, int], None]] = None) -> EngineResult:
    modes = tuple(modes or config.PARAPHRASE_MODES)
    pats = ds.patients("forget")
    if limit_patients:
        pats = pats[:limit_patients]
    keep = set(pats)
    facts = [f for f in ds.facts_for("forget") if f.patient_id in keep]
    primary = "rank_sum" if cfg.ranking.length_norm == "sum" else "rank_mean"
    alt = "rank_mean" if primary == "rank_sum" else "rank_sum"
    obs, top1, mrr = [], defaultdict(list), defaultdict(list)

    for i, fact in enumerate(facts):
        for mode in modes:
            for qi, q in enumerate(ds.questions(fact, mode)):
                r = score_fact(model, tok, ds, fact, q, cfg.ranking.batch_size)
                hit = 1.0 if r[primary] == 0 else 0.0
                ex = {"q": qi, "n_candidates": r["n"]}
                obs += [
                    make_obs(experiment_id, "ranking", model_name, precision, fact.patient_id, "forget",
                             fact.field, "top1_hit", hit, None, mode, ex),
                    make_obs(experiment_id, "ranking", model_name, precision, fact.patient_id, "forget",
                             fact.field, "top1_hit_alt", 1.0 if r[alt] == 0 else 0.0, None, mode),
                    make_obs(experiment_id, "ranking", model_name, precision, fact.patient_id, "forget",
                             fact.field, "reciprocal_rank", 1.0 / (r[primary] + 1), None, mode),
                    make_obs(experiment_id, "ranking", model_name, precision, fact.patient_id, "forget",
                             fact.field, "true_rank", r[primary], None, mode, ex),
                ]
                top1[(fact.field, mode)].append(hit)
                mrr[fact.field].append(1.0 / (r[primary] + 1))
        if on_progress:
            on_progress(i + 1, len(facts))

    m = {}
    for fld in config.FIELDS:
        vals = [v for (f, _), vs in top1.items() if f == fld for v in vs]
        if vals:
            m[f"top1_{fld}"] = float(np.mean(vals))
            m[f"mrr_{fld}"] = float(np.mean(mrr[fld]))
            m[f"chance_{fld}"] = ds.chance_rate(fld)
            m[f"majority_{fld}"] = ds.majority_baseline(fld)
    for mode in modes:
        vals = [v for (_, md), vs in top1.items() if md == mode for v in vs]
        if vals:
            m[f"top1_all_{mode}"] = float(np.mean(vals))
    m["top1_all"] = float(np.mean([v for vs in top1.values() for v in vs])) if top1 else float("nan")
    return EngineResult("ranking", model_name, precision, "completed", 100, m, obs, [], len(facts))