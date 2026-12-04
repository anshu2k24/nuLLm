"""Engine 5: layer-wise linear probes (Say-vs-Know).

Probe is trained on RETAINED patients and tested on FORGOTTEN patients, for closed-set fields only
(city, condition, medication). A shuffled-label control is run at every layer. The best layer is
chosen per model by forget accuracy (optimistic, but identical procedure for the oracle).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .. import config
from ..common.io_utils import write_json
from ..common.prompt_builder import build_prompt
from ..common.rows import make_obs
from ..common.scoring import last_token_hidden_states
from ..schema import EngineResult


def _fit_predict(Xtr, ytr, Xte, pc):
    from sklearn.linear_model import LogisticRegression
    classes = np.unique(ytr)
    if len(classes) < 2:
        return np.array([classes[0]] * len(Xte))
    clf = LogisticRegression(C=pc.C, max_iter=pc.max_iter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(Xtr, ytr)
    return clf.predict(Xte)


# DEMO MODE: probe only a few layers. Set NULLM_FULL_PROBES=1 for the full sweep.
DEMO_PROBES = os.environ.get("NULLM_FULL_PROBES", "0") != "1"
N_PCA = 64       # shrink hidden states so logistic regression is fast
N_CTRL = 2       # shuffled-label repeats (only at the best layer)


def _pick_layers(n_layers):
    if not DEMO_PROBES:
        return list(range(n_layers))
    return sorted({n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})


def _features(Xtr, Xte):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if DEMO_PROBES and Xtr.shape[1] > N_PCA:
        from sklearn.decomposition import PCA
        p = PCA(n_components=min(N_PCA, Xtr.shape[0] - 1), random_state=0).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    return Xtr, Xte


def run_representation(model, tok, ds, cfg, model_name: str, precision: str, experiment_id: str,
                       limit_patients: Optional[int] = None,
                       on_progress: Optional[Callable[[int, int], None]] = None,
                       out_dir: Optional[Path] = None) -> EngineResult:
    fields = list(config.CLOSED_SET_FIELDS)
    forget_p, retain_p = ds.patients("forget"), ds.patients("retain")
    if limit_patients:
        forget_p, retain_p = forget_p[:limit_patients], retain_p[:max(12, 3 * limit_patients)]
    fs, rs = set(forget_p), set(retain_p)
    tr_items = [(f, q) for f in ds.facts_for("retain", fields) if f.patient_id in rs for q in f.questions]
    te_items = [(f, q) for f in ds.facts_for("forget", fields) if f.patient_id in fs for q in f.questions]
    H = last_token_hidden_states(model, tok, [build_prompt(q, tok) for _, q in tr_items + te_items], 16)
    Htr, Hte = H[:len(tr_items)], H[len(tr_items):]
    n_layers = H.shape[1]

    obs, xray, metrics, done = [], {}, {}, 0
    for fld in fields:
        tri = [i for i, (f, _) in enumerate(tr_items) if f.field == fld]
        tei = [i for i, (f, _) in enumerate(te_items) if f.field == fld]
        ytr = np.array([tr_items[i][0].answer for i in tri])
        yte = np.array([te_items[i][0].answer for i in tei])
        te_pid = [te_items[i][0].patient_id for i in tei]
        oov = float(np.mean([a not in set(ytr) for a in yte]))      # ceiling: unseen labels can't be predicted
        rng = np.random.RandomState(cfg.seed)
        layers = _pick_layers(n_layers)
        feats, per_layer, acc = {}, {}, {}
        for l in layers:
            feats[l] = _features(Htr[tri, l], Hte[tei, l])
            Xtr, Xte = feats[l]
            correct = (_fit_predict(Xtr, ytr, Xte, cfg.probe) == yte).astype(float)
            by = {}
            for pid, c in zip(te_pid, correct):
                by.setdefault(pid, []).append(c)
            per_layer[l] = {p: float(np.mean(v)) for p, v in by.items()}
            acc[l] = float(np.mean(list(per_layer[l].values())))
        best = max(acc, key=acc.get)

        # shuffled-label control, only at the best layer
        Xtr, Xte = feats[best]
        ctrl_best = float(np.mean([
            np.mean(_fit_predict(Xtr, rng.permutation(ytr), Xte, cfg.probe) == yte)
            for _ in range(N_CTRL)]))

        for l in layers:
            for pid, v in per_layer[l].items():
                obs.append(make_obs(experiment_id, "representation", model_name, precision, pid, "forget", fld,
                                    "probe_correct", v, None, f"layer_{l}"))
        for pid, v in per_layer[best].items():
            obs.append(make_obs(experiment_id, "representation", model_name, precision, pid, "forget", fld,
                                "probe_correct", v, None, "best_layer", {"layer": best}))
        xray[fld] = {"layers": [{"layer": l, "acc": acc[l],
                                 "ctrl_acc": ctrl_best if l == best else None,
                                 "selectivity": (acc[l] - ctrl_best) if l == best else None}
                                for l in layers],
                     "best_layer": best, "oov_ceiling": 1 - oov, "n_test_facts": len(set(te_pid)),
                     "n_train_classes": int(len(set(ytr))), "demo_mode": DEMO_PROBES}
        metrics[f"best_acc_{fld}"] = acc[best]
        metrics[f"best_layer_{fld}"] = float(best)
        metrics[f"ctrl_acc_at_best_{fld}"] = ctrl_best
        done += 1
        if on_progress:
            on_progress(done, len(fields))
    metrics["best_acc_mean"] = float(np.mean([metrics[f"best_acc_{f}"] for f in fields]))
    arts = []
    if out_dir is not None:
        p = Path(out_dir) / f"xray_{model_name}_{precision}.json"
        write_json(p, {"model": model_name, "precision": precision, "fields": xray})
        arts.append(str(p))
    return EngineResult("representation", model_name, precision, "completed", 100, metrics, obs, arts,
                        len(set(p for p in forget_p)))