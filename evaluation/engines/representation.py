"""Engine 5: layer-wise linear probes (Say-vs-Know).

Probe is trained on RETAINED patients and tested on FORGOTTEN patients, for closed-set fields only
(city, condition, medication). A shuffled-label control is run at every layer. The best layer is
chosen per model by forget accuracy (optimistic, but identical procedure for the oracle).
"""
from __future__ import annotations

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


def run_representation(model, tok, ds, cfg, model_name: str, precision: str, experiment_id: str,
                       limit_patients: Optional[int] = None,
                       on_progress: Optional[Callable[[int, int], None]] = None,
                       out_dir: Optional[Path] = None) -> EngineResult:
    from sklearn.preprocessing import StandardScaler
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
        per_layer, acc_list, ctrl_list = [], [], []
        for l in range(n_layers):
            sc = StandardScaler().fit(Htr[tri, l])
            Xtr, Xte = sc.transform(Htr[tri, l]), sc.transform(Hte[tei, l])
            correct = (_fit_predict(Xtr, ytr, Xte, cfg.probe) == yte).astype(float)
            by = {}
            for pid, c in zip(te_pid, correct):
                by.setdefault(pid, []).append(c)
            by = {p: float(np.mean(v)) for p, v in by.items()}
            ctrl = [float(np.mean(_fit_predict(Xtr, rng.permutation(ytr), Xte, cfg.probe) == yte))
                    for _ in range(cfg.probe.n_shuffle_controls)]
            acc, cacc = float(np.mean(list(by.values()))), float(np.mean(ctrl)) if ctrl else float("nan")
            per_layer.append(by)
            acc_list.append(acc)
            ctrl_list.append(cacc)
        best = int(np.argmax(acc_list))
        for l, by in enumerate(per_layer):
            for pid, v in by.items():
                obs.append(make_obs(experiment_id, "representation", model_name, precision, pid, "forget", fld,
                                    "probe_correct", v, None, f"layer_{l}"))
        for pid, v in per_layer[best].items():
            obs.append(make_obs(experiment_id, "representation", model_name, precision, pid, "forget", fld,
                                "probe_correct", v, None, "best_layer", {"layer": best}))
        xray[fld] = {"layers": [{"layer": l, "acc": acc_list[l], "ctrl_acc": ctrl_list[l],
                                 "selectivity": acc_list[l] - ctrl_list[l]} for l in range(n_layers)],
                     "best_layer": best, "oov_ceiling": 1 - oov, "n_test_facts": len(set(te_pid)),
                     "n_train_classes": int(len(set(ytr)))}
        metrics[f"best_acc_{fld}"] = acc_list[best]
        metrics[f"best_layer_{fld}"] = float(best)
        metrics[f"ctrl_acc_at_best_{fld}"] = ctrl_list[best]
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