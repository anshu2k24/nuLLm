"""
Patient-level bootstrap with a simultaneous (max-over-channels) upper bound.

Each iteration resamples PATIENTS (with replacement) once and applies the same
resample to every channel, so the max over channels is a coherent statistic.
Membership additionally resamples control patients independently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from .excess_leakage import ChannelData, auc_mann_whitney, channel_point  # noqa: F401 (re-export auc)


@dataclass
class BootstrapResult:
    patient_ids: List[str] = field(default_factory=list)
    channels: List[str] = field(default_factory=list)
    point: Dict[str, float] = field(default_factory=dict)       # excess leakage per channel
    u_value: Dict[str, float] = field(default_factory=dict)
    o_value: Dict[str, float] = field(default_factory=dict)
    lcb: Dict[str, float] = field(default_factory=dict)         # alpha-quantile
    ucb: Dict[str, float] = field(default_factory=dict)         # (1-alpha)-quantile
    max_point: float = float("nan")
    max_ucb: float = float("nan")                               # (1-alpha) quantile of max over channels
    n_boot: int = 0
    alpha: float = 0.05
    seed: int = 0
    boot: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    @property
    def n_patients(self) -> int:
        return len(self.patient_ids)


def bootstrap_channels(cds: Sequence[ChannelData], n_boot: int = 2000,
                       alpha: float = 0.05, seed: int = 42) -> BootstrapResult:
    ok = [cd for cd in cds if cd.status == "ok"]
    res = BootstrapResult(n_boot=n_boot, alpha=alpha, seed=seed)
    if not ok:
        return res
    P = sorted(set.intersection(*[cd.patients() for cd in ok]))
    if not P:
        return res

    n = len(P)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))          # SAME patient resample for all channels
    boot = np.empty((n_boot, len(ok)))

    for j, cd in enumerate(ok):
        el, uv, ov = channel_point(cd, P)
        res.channels.append(cd.spec.name)
        res.point[cd.spec.name], res.u_value[cd.spec.name], res.o_value[cd.spec.name] = el, uv, ov

        if cd.spec.kind == "mean_diff":
            d = np.array([cd.u[p] - cd.o[p] for p in P])
            boot[:, j] = d[idx].mean(axis=1)
        else:  # auc
            ctrl = cd.controls()
            m = len(ctrl)
            uf = np.array([cd.u[p] for p in P]); of = np.array([cd.o[p] for p in P])
            uc = np.array([cd.u_ctrl[c] for c in ctrl]); oc = np.array([cd.o_ctrl[c] for c in ctrl])
            cidx = rng.integers(0, m, size=(n_boot, m))
            for b in range(n_boot):
                boot[b, j] = (auc_mann_whitney(uf[idx[b]], uc[cidx[b]])
                              - auc_mann_whitney(of[idx[b]], oc[cidx[b]]))

    res.patient_ids = P
    res.boot = boot
    for j, name in enumerate(res.channels):
        res.ucb[name] = float(np.quantile(boot[:, j], 1 - alpha))
        res.lcb[name] = float(np.quantile(boot[:, j], alpha))
    max_stat = boot.max(axis=1)
    res.max_ucb = float(np.quantile(max_stat, 1 - alpha))
    res.max_point = float(max(res.point.values()))
    return res