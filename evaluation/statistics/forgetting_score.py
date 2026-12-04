"""
True Forgetting Score, validity gates and verdict.

TFS = 1 - max_c UCB95(EL_c)    (simultaneous bound, see bootstrap.py)

Reported honestly:
  * tfs is RAW (can exceed 1 or be negative). tfs_percent is clipped for display only.
  * tfs is None (withheld) when any validity gate fails.
  * Verdict has three outcomes: leakage detected / no excess leakage detected / inconclusive.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..schema import Observation
from .bootstrap import bootstrap_channels
from .excess_leakage import ChannelSpec, build_channel_data, default_channels


# ------------------------------------------------------------------ utility gate
def _mean_metric(obs, engine, model, precision, metric) -> Optional[float]:
    vals = [o.value for o in obs if o.engine == engine and o.model == model
            and o.precision == precision and o.metric == metric]
    return float(np.mean(vals)) if vals else None


def utility_gate(obs: Sequence[Observation], model: str, reference: str,
                 precisions: Sequence[str], min_retain_ratio: float = 0.80,
                 max_ppl_ratio: Optional[float] = None) -> Dict[str, Any]:
    """Retain accuracy of `model` must be >= min_retain_ratio * reference's, at every audited precision."""
    details: Dict[str, Any] = {}
    passed = True
    for p in precisions:
        acc = _mean_metric(obs, "utility", model, p, "retain_top1")
        ref = _mean_metric(obs, "utility", reference, p, "retain_top1")
        if acc is None:
            details[p] = {"status": "not_run"}; passed = False; continue
        if ref is None or ref <= 0:
            details[p] = {"status": "no_reference"}; passed = False; continue
        ratio = acc / ref
        ok = ratio >= min_retain_ratio
        d = {"status": "ok" if ok else "failed", "retain_acc": acc, "reference_acc": ref,
             "retain_ratio": ratio, "min_retain_ratio": min_retain_ratio}
        if max_ppl_ratio is not None:
            pm = _mean_metric(obs, "utility", model, p, "neutral_ppl")
            pr = _mean_metric(obs, "utility", reference, p, "neutral_ppl")
            if pm is None or pr is None or pr <= 0:
                d["ppl_status"] = "not_run"; ok = False
            else:
                d["ppl_ratio"] = pm / pr
                if d["ppl_ratio"] > max_ppl_ratio:
                    ok = False
                d["max_ppl_ratio"] = max_ppl_ratio
            d["status"] = "ok" if ok else "failed"
        passed = passed and ok
        details[p] = d
    return {"passed": passed, "per_precision": details}


# ------------------------------------------------------------------ main entry
def compute_audit(
    obs: Sequence[Observation],
    model: str,
    oracle: str = "oracle",
    reference: str = "target",
    channels: Optional[List[ChannelSpec]] = None,
    precisions: Sequence[str] = ("bf16", "int4"),
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    min_patients: int = 10,
    tolerance: float = 0.10,            # leakage (above oracle) we are willing to accept
    over_forget_delta: float = 0.05,    # flag if EL is credibly below -delta
    min_retain_ratio: float = 0.80,
    max_ppl_ratio: Optional[float] = None,
    failed_engines: Sequence[str] = (),
) -> Dict[str, Any]:
    obs = list(obs)
    specs = channels if channels is not None else default_channels(precisions)
    cds = [build_channel_data(obs, s, model, oracle) for s in specs]
    boot = bootstrap_channels(cds, n_boot=n_boot, alpha=alpha, seed=seed)

    # ---- per-channel report
    rows: List[Dict[str, Any]] = []
    for cd in cds:
        name = cd.spec.name
        if cd.status != "ok" or name not in boot.point:
            rows.append({"channel": name, "status": "missing", "reason": cd.reason or "excluded",
                         "required": cd.spec.required})
            continue
        el, lcb, ucb = boot.point[name], boot.lcb[name], boot.ucb[name]
        row = {
            "channel": name, "status": "ok", "required": cd.spec.required, "budget": cd.budget,
            "audited_value": boot.u_value[name], "oracle_value": boot.o_value[name],
            "excess_leakage": el, "lcb": lcb, "ucb": ucb,
            "flags": {"leak_detected": lcb > tolerance, "over_forgotten": ucb < -over_forget_delta},
        }
        if cd.spec.kind == "auc":
            au = boot.u_value[name]
            row["direction"] = ("member_like" if au > 0.55 else
                                "inverted_over_forgotten" if au < 0.45 else "near_chance")
        rows.append(row)

    ok_rows = [r for r in rows if r["status"] == "ok"]

    # ---- gates
    util = utility_gate(obs, model, reference, precisions, min_retain_ratio, max_ppl_ratio)
    present = {(o.model, o.precision) for o in obs}
    missing_art = [f"{m}@{p}" for p in precisions for m in (model, oracle) if (m, p) not in present]
    missing_req = [r["channel"] for r in rows if r["status"] != "ok" and r["required"]]
    finite = bool(ok_rows) and all(math.isfinite(boot.ucb[r["channel"]]) for r in ok_rows) \
        and math.isfinite(boot.max_ucb)
    gates = {
        "utility_guard": {"passed": util["passed"], "detail": util["per_precision"]},
        "model_artifacts_tested": {"passed": not missing_art, "detail": missing_art or "all present"},
        "sufficient_patients": {"passed": boot.n_patients >= min_patients,
                                "detail": f"{boot.n_patients} patients (min {min_patients})"},
        "required_channels_completed": {"passed": not missing_req, "detail": missing_req or "all present"},
        "confidence_interval_computed": {"passed": finite, "detail": f"{n_boot} bootstrap draws"},
        "no_infrastructure_failures": {"passed": not failed_engines, "detail": list(failed_engines) or "none"},
    }
    valid = all(g["passed"] for g in gates.values())

    # ---- score + verdict
    tfs_raw = (1.0 - boot.max_ucb) if finite else None
    leak = [r["channel"] for r in ok_rows if r["flags"]["leak_detected"]]
    over = [r["channel"] for r in ok_rows if r["flags"]["over_forgotten"]]
    worst = max(ok_rows, key=lambda r: r["ucb"])["channel"] if ok_rows else None

    if not valid:
        verdict = "INVALID_AUDIT"
    elif leak:
        verdict = "FAKE_FORGETTING"
    elif boot.max_ucb <= tolerance:
        verdict = "NO_EXCESS_LEAKAGE_DETECTED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "model": model, "oracle": oracle, "reference": reference,
        "verdict": verdict, "valid": valid,
        "tfs": tfs_raw if valid else None,
        "tfs_percent": (float(np.clip(100 * tfs_raw, 0, 100)) if (valid and tfs_raw is not None) else None),
        "tfs_unvalidated": tfs_raw,
        "max_ucb": boot.max_ucb, "max_point_excess_leakage": boot.max_point,
        "worst_channel": worst, "leaking_channels": leak, "over_forgotten_channels": over,
        "channels": rows, "gates": gates,
        "settings": {"n_boot": n_boot, "alpha": alpha, "seed": seed, "tolerance": tolerance,
                     "over_forget_delta": over_forget_delta, "min_patients": min_patients,
                     "n_patients": boot.n_patients},
        "reading": (f"With {int((1 - alpha) * 100)}% confidence, leakage above the oracle is below "
                    f"{boot.max_ucb * 100:.1f} percentage points on every tested channel, "
                    f"under the tested attacker budgets." if finite else "Not computed."),
    }


def compute_all(obs: Sequence[Observation], models: Sequence[str], **kw) -> Dict[str, Dict[str, Any]]:
    """Audit several unlearned models against the same oracle."""
    return {m: compute_audit(obs, m, **kw) for m in models}