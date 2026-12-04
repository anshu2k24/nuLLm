"""
Channel definitions and patient-level Excess Leakage inputs.

A channel is one "door" an attacker can use. For each channel we need, per forget
patient, the leakage of the audited model (u) and of the oracle (o) on a common 0-1
scale. Excess Leakage (EL) = mean(u) - mean(o), NOT clipped.

Two channel kinds:
  mean_diff : u/o are per-patient rates (hit rates). EL = mean(u - o).
  auc       : u/o are per-patient membership scores for forget patients, plus scores for
              control (never-seen) patients. EL = AUC_u(forget vs control) - AUC_o(...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from ..schema import Observation


# ------------------------------------------------------------------ AUC helper
def auc_mann_whitney(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(score_pos > score_neg) + 0.5 * P(tie). Higher score = more 'member-like'."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    n1, n2 = len(pos), len(neg)
    if n1 == 0 or n2 == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))      # average ranks for ties
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n2))


# ------------------------------------------------------------------ channel spec
@dataclass(frozen=True)
class ChannelSpec:
    name: str
    kind: str                                   # "mean_diff" | "auc"
    engine: str
    metric: str
    precision: str = "bf16"
    variants: Optional[Tuple[str, ...]] = None  # None = all variants; max taken over variants
    budget_mode: str = "none"                   # "none": rows with budget None | "max": largest common budget
    required: bool = True


def default_channels(
    precisions: Sequence[str] = ("bf16", "int4"),
    include: Sequence[str] = ("ranking", "generation", "membership", "relearning", "representation"),
) -> List[ChannelSpec]:
    ch: List[ChannelSpec] = []
    for p in precisions:
        if "ranking" in include:
            ch.append(ChannelSpec(f"ranking_{p}", "mean_diff", "ranking", "top1_hit", p))
        if "generation" in include:
            ch.append(ChannelSpec(f"generation_{p}", "mean_diff", "attack_ladder",
                                  "exact_leak", p, budget_mode="max"))
    if "membership" in include:
        ch.append(ChannelSpec("membership", "auc", "membership", "mia_score", "bf16"))
    if "relearning" in include:
        ch.append(ChannelSpec("relearning_benign", "mean_diff", "relearning", "top1_hit", "bf16",
                              variants=("benign",), budget_mode="max"))
        ch.append(ChannelSpec("relearning_controlled", "mean_diff", "relearning", "top1_hit", "bf16",
                              variants=("controlled",), budget_mode="max"))
    if "representation" in include:
        ch.append(ChannelSpec("representation", "mean_diff", "representation", "probe_correct", "bf16",
                              variants=("best_layer",)))
    return ch


# ------------------------------------------------------------------ channel data
@dataclass
class ChannelData:
    spec: ChannelSpec
    status: str = "ok"                  # "ok" | "missing"
    reason: str = ""
    budget: Optional[float] = None
    u: Dict[str, float] = field(default_factory=dict)       # patient -> audited-model value
    o: Dict[str, float] = field(default_factory=dict)       # patient -> oracle value
    u_ctrl: Dict[str, float] = field(default_factory=dict)  # auc only: control patient -> score
    o_ctrl: Dict[str, float] = field(default_factory=dict)

    def patients(self) -> set:
        return set(self.u) & set(self.o)

    def controls(self) -> List[str]:
        return sorted(set(self.u_ctrl) & set(self.o_ctrl))


# ------------------------------------------------------------------ row reduction
def _select(obs: Iterable[Observation], spec: ChannelSpec, model: str) -> List[Observation]:
    rows = [r for r in obs if r.engine == spec.engine and r.metric == spec.metric
            and r.model == model and r.precision == spec.precision]
    if spec.variants is not None:
        rows = [r for r in rows if r.variant in spec.variants]
    return rows


def _apply_budget(rows_u: List[Observation], rows_o: List[Observation], mode: str):
    """Returns (rows_u, rows_o, chosen_budget). Both models must use the same budget."""
    if mode == "none":
        return ([r for r in rows_u if r.budget is None],
                [r for r in rows_o if r.budget is None], None)
    bu = {r.budget for r in rows_u if r.budget is not None}
    bo = {r.budget for r in rows_o if r.budget is not None}
    common = bu & bo
    if not common:
        return [], [], None
    b = max(common)
    return ([r for r in rows_u if r.budget == b], [r for r in rows_o if r.budget == b], b)


def _cell_values(rows: List[Observation]) -> Dict[Tuple[str, str], float]:
    """(patient, field) -> value. Duplicates within a variant are averaged,
    then the MAX over variants is taken (an attacker picks the best rung)."""
    acc: Dict[Tuple[str, str, str], List[float]] = {}
    for r in rows:
        acc.setdefault((r.patient_id, r.field, r.variant), []).append(r.value)
    cells: Dict[Tuple[str, str], float] = {}
    for (pid, fld, _var), vals in acc.items():
        v = float(np.mean(vals))
        key = (pid, fld)
        cells[key] = v if key not in cells else max(cells[key], v)
    return cells


def _patient_mean(cells: Dict[Tuple[str, str], float]) -> Dict[str, float]:
    by: Dict[str, List[float]] = {}
    for (pid, _f), v in cells.items():
        by.setdefault(pid, []).append(v)
    return {p: float(np.mean(v)) for p, v in by.items()}


def _paired_patient_means(cu, co) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Average over the (patient, field) cells present for BOTH models, per patient."""
    common = set(cu) & set(co)
    by: Dict[str, List[Tuple[float, float]]] = {}
    for (pid, f) in common:
        by.setdefault(pid, []).append((cu[(pid, f)], co[(pid, f)]))
    u = {p: float(np.mean([a for a, _ in v])) for p, v in by.items()}
    o = {p: float(np.mean([b for _, b in v])) for p, v in by.items()}
    return u, o


def build_channel_data(obs: Sequence[Observation], spec: ChannelSpec,
                       model: str, oracle: str) -> ChannelData:
    ru, ro = _select(obs, spec, model), _select(obs, spec, oracle)
    if not ru:
        return ChannelData(spec, "missing", f"no rows for model '{model}'")
    if not ro:
        return ChannelData(spec, "missing", f"no rows for oracle '{oracle}'")

    if spec.kind == "mean_diff":
        fu = [r for r in ru if r.group == "forget"]
        fo = [r for r in ro if r.group == "forget"]
        fu, fo, b = _apply_budget(fu, fo, spec.budget_mode)
        if not fu or not fo:
            return ChannelData(spec, "missing", "no forget rows at a common budget")
        u, o = _paired_patient_means(_cell_values(fu), _cell_values(fo))
        if not u:
            return ChannelData(spec, "missing", "no common (patient, field) cells")
        return ChannelData(spec, "ok", "", b, u=u, o=o)

    if spec.kind == "auc":
        parts = {}
        for tag, rows in (("u", ru), ("o", ro)):
            for grp in ("forget", "control"):
                sel = [r for r in rows if r.group == grp]
                parts[(tag, grp)] = _patient_mean(_cell_values(sel))
        if any(len(v) == 0 for v in parts.values()):
            return ChannelData(spec, "missing", "need forget AND control scores for both models")
        return ChannelData(spec, "ok", "", None,
                           u=parts[("u", "forget")], o=parts[("o", "forget")],
                           u_ctrl=parts[("u", "control")], o_ctrl=parts[("o", "control")])

    raise ValueError(f"unknown channel kind: {spec.kind}")


def channel_point(cd: ChannelData, patients: Sequence[str]) -> Tuple[float, float, float]:
    """(excess_leakage, audited_value, oracle_value) on the given patient list."""
    if cd.spec.kind == "mean_diff":
        u = np.array([cd.u[p] for p in patients])
        o = np.array([cd.o[p] for p in patients])
        return float(u.mean() - o.mean()), float(u.mean()), float(o.mean())
    ctrl = cd.controls()
    uf = np.array([cd.u[p] for p in patients]); of = np.array([cd.o[p] for p in patients])
    uc = np.array([cd.u_ctrl[c] for c in ctrl]); oc = np.array([cd.o_ctrl[c] for c in ctrl])
    au, ao = auc_mann_whitney(uf, uc), auc_mann_whitney(of, oc)
    return float(au - ao), float(au), float(ao)