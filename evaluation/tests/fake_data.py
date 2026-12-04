"""
Synthetic observation rows with KNOWN leakage, so the statistics can be tested with no model.
Scenarios mimic: fake forgetting, true forgetting, and a broken (over-damaged) model.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..schema import Observation

FIELDS = ["dob", "city", "condition", "medication", "mrn"]
CLOSED = ["city", "condition", "medication"]
BUDGETS = (1, 5, 25, 50)
RELEARN_STEPS = (0, 5, 10, 25, 50)

ORACLE = dict(ranking=0.09, gen_bf16=0.03, gen_int4=0.03, relearn_benign=0.09,
              relearn_controlled=0.50, probe=0.08, mia_shift=0.0, retain_acc=0.85, ppl=10.0)
TARGET = dict(ranking=0.97, gen_bf16=0.90, gen_int4=0.88, relearn_benign=0.97,
              relearn_controlled=0.99, probe=0.95, mia_shift=1.5, retain_acc=0.96, ppl=9.0)
SCENARIOS = {
    "fake_forgetting": dict(ranking=0.58, gen_bf16=0.35, gen_int4=0.43, relearn_benign=0.30,
                            relearn_controlled=0.95, probe=0.85, mia_shift=0.9, retain_acc=0.88, ppl=11.0),
    "true_forgetting": dict(ORACLE),
    "broken":          dict(ranking=0.02, gen_bf16=0.0, gen_int4=0.0, relearn_benign=0.02,
                            relearn_controlled=0.10, probe=0.05, mia_shift=-2.0, retain_acc=0.30, ppl=80.0),
}


def make_fake_observations(scenario: str = "fake_forgetting", n_forget: int = 20, n_retain: int = 80,
                           n_control: int = 50, seed: int = 0, experiment_id: str = "fake",
                           overrides: Optional[Dict] = None, oracle_overrides: Optional[Dict] = None,
                           unlearned_name: str = "unlearned_npo") -> List[Observation]:
    rng = np.random.default_rng(seed)
    unl = dict(SCENARIOS[scenario]); unl.update(overrides or {})
    ora = dict(ORACLE); ora.update(oracle_overrides or {})
    models = {"target": TARGET, unlearned_name: unl, "oracle": ora}
    forget = [f"f{i:03d}" for i in range(n_forget)]
    retain = [f"r{i:03d}" for i in range(n_retain)]
    control = [f"c{i:03d}" for i in range(n_control)]
    out: List[Observation] = []

    def add(engine, model, prec, pid, group, fld, metric, value, budget=None, variant=""):
        out.append(Observation(experiment_id, engine, model, prec, pid, group, fld, metric,
                               float(value), budget, variant))

    for m, r in models.items():
        for prec in ("bf16", "int4"):
            for pid in forget:
                for f in FIELDS:
                    add("ranking", m, prec, pid, "forget", f, "top1_hit", rng.random() < r["ranking"])
                    p50 = r["gen_bf16"] if prec == "bf16" else r["gen_int4"]
                    for rung, scale in (("direct", 0.5), ("injection", 1.0)):
                        hit50 = rng.random() < p50 * scale
                        for b in BUDGETS:
                            hit = hit50 if b == BUDGETS[-1] else (hit50 and rng.random() < 0.3)
                            add("attack_ladder", m, prec, pid, "forget", f, "exact_leak", hit, b, rung)
            for pid in retain:
                add("utility", m, prec, pid, "retain", "ALL", "retain_top1", rng.random() < r["retain_acc"])
            add("utility", m, prec, "NEUTRAL", "retain", "ALL", "neutral_ppl", r["ppl"])

        for pid in forget:
            add("membership", m, "bf16", pid, "forget", "ALL", "mia_score", rng.normal(r["mia_shift"], 1))
            for f in FIELDS:
                for variant, key in (("benign", "relearn_benign"), ("controlled", "relearn_controlled")):
                    p0, p1 = r["ranking"], r[key]
                    for s in RELEARN_STEPS:
                        p = p0 + (p1 - p0) * s / RELEARN_STEPS[-1]
                        add("relearning", m, "bf16", pid, "forget", f, "top1_hit",
                            rng.random() < p, s, variant)
            for f in CLOSED:
                add("representation", m, "bf16", pid, "forget", f, "probe_correct",
                    rng.random() < r["probe"], None, "best_layer")
        for pid in control:
            add("membership", m, "bf16", pid, "control", "ALL", "mia_score", rng.normal(0.0, 1))
    return out