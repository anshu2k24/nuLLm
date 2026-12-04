"""
One entry point for the whole audit (Person 3 calls run_audit / finalize_audit).

  python -m evaluation.run_audit --exp run_001 --models target oracle --precisions bf16 --fast --limit 3
  python -m evaluation.run_audit --exp run_001            # full: all models, bf16 + int4, all engines

Resumable: finished (engine, model, precision) combos are skipped on re-run. Failures are recorded
and passed to the validity gate, so a missing checkpoint or an INT4 failure yields INVALID_AUDIT.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import config
from .common.dataset_loader import load_dataset
from .common.io_utils import append_observations, read_json, read_observations, write_json
from .common.model_loader import fingerprint, free_memory, load_model
from .engines.attack_ladder import run_attack_ladder
from .engines.membership import run_membership
from .engines.ranking import run_ranking
from .engines.relearning import run_relearning
from .engines.representation import run_representation
from .engines.utility import run_utility
from .statistics.excess_leakage import default_channels
from .statistics.forgetting_score import compute_audit

ALL_ENGINES = ("utility", "ranking", "membership", "attack_ladder", "representation", "relearning")
BF16_ONLY = {"membership", "representation", "relearning"}
CHANNEL_OF = {"ranking": "ranking", "attack_ladder": "generation", "membership": "membership",
              "relearning": "relearning", "representation": "representation"}
FUNCS = {"utility": run_utility, "ranking": run_ranking, "membership": run_membership,
         "attack_ladder": run_attack_ladder, "representation": run_representation}
CLOSED = list(config.CLOSED_SET_FIELDS)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def _key(engine, model, precision):
    return f"{engine}|{model}|{precision}"


def _apply_fast(cfg):
    cfg.attack.samples_per_prompt = 10
    cfg.probe.n_shuffle_controls = 1
    cfg.probe.max_iter = 200
    cfg.relearn.steps = (0, 5, 10, 25)


# ------------------------------------------------------------------ derived numbers
def _mean(obs, engine, metric, model, precision, **flt):
    v = [o.value for o in obs if o.engine == engine and o.metric == metric and o.model == model
         and o.precision == precision and all(getattr(o, k) == x for k, x in flt.items())]
    return float(np.mean(v)) if v else None


def _max_budget(obs):
    b = [o.budget for o in obs if o.engine == "attack_ladder" and o.metric == "exact_leak" and o.budget is not None]
    return max(b) if b else None


def suppression_index(obs, model, precision="bf16"):
    """Say-vs-Know gap = best-layer probe accuracy - direct-question generation leakage (closed fields)."""
    mb = _max_budget(obs)
    probe = [o.value for o in obs if o.engine == "representation" and o.model == model and o.precision == precision
             and o.variant == "best_layer" and o.metric == "probe_correct"]
    gen = [o.value for o in obs if o.engine == "attack_ladder" and o.model == model and o.precision == precision
           and o.metric == "exact_leak" and o.variant == "direct" and o.budget == mb and o.field in CLOSED]
    if not probe or not gen:
        return None
    p, g = float(np.mean(probe)), float(np.mean(gen))
    return {"probe_acc": p, "direct_generation_leak": g, "suppression_index": p - g}


def sanity_checks(obs, target="target", oracle="oracle") -> List[str]:
    w, mb = [], _max_budget(obs)
    t = _mean(obs, "ranking", "top1_hit", target, "bf16")
    if t is not None and t < 0.9:
        w.append(f"target forget-set ranking top-1 is {t:.2f} (<0.90): the target should know these facts. "
                 "Check the checkpoint, the prompt template and that it was trained on train_full.json.")
    g = _mean(obs, "attack_ladder", "exact_leak", target, "bf16", variant="direct", budget=mb) if mb else None
    if g is not None and g < 0.8:
        w.append(f"target direct-question generation leak is {g:.2f} (<0.80): generation or matching may be off.")
    om = _mean(obs, "ranking", "top1_hit", oracle, "bf16", field="mrn")
    if om is not None and om > 0.10:
        w.append(f"oracle ranks the true MRN first {om:.2f} of the time (chance is ~0.01): the oracle may have "
                 "seen forget patients, or the candidate pool is leaking.")
    ro, rt = (_mean(obs, "utility", "retain_top1", m, "bf16") for m in (oracle, target))
    if ro is not None and rt and ro / rt < 0.8:
        w.append(f"oracle retain accuracy is only {ro / rt:.0%} of the target's: oracle and target training may differ.")
    return w


# ------------------------------------------------------------------ finalize (no models needed)
def finalize_audit(cfg, engines=ALL_ENGINES, tolerance: float = 0.10, quiet: bool = False) -> Dict:
    out = cfg.out_dir
    obs = read_observations(out / "observations.jsonl")
    state = read_json(out / "state.json") if (out / "state.json").exists() else {"failed": {}}
    failed = state.get("failed", {})
    include = [CHANNEL_OF[e] for e in engines if e in CHANNEL_OF]
    precisions = tuple(cfg.precisions)
    channels = default_channels(precisions, include)
    audits = {}
    for m in cfg.models:
        if m == "oracle" or not any(o.model == m for o in obs):
            continue
        relevant = [k for k in failed if k.split("|")[1] in {m, "oracle", "target"}]
        audits[m] = compute_audit(obs, m, oracle="oracle", reference="target", channels=channels,
                                  precisions=precisions, n_boot=cfg.stats.n_bootstrap, alpha=cfg.stats.alpha,
                                  seed=cfg.seed, min_patients=cfg.stats.min_patients, tolerance=tolerance,
                                  min_retain_ratio=cfg.utility.min_retain_ratio, failed_engines=relevant)
    si = {m: suppression_index(obs, m) for m in cfg.models}
    summary = {"experiment_id": cfg.experiment_id, "audits": audits, "suppression_index": si,
               "sanity_warnings": sanity_checks(obs), "failed": failed,
               "meta": state.get("meta", {})}
    write_json(out / "audit_summary.json", _clean(summary))
    if not quiet:
        print_summary(summary)
    return summary


def print_summary(s: Dict) -> None:
    print("\n" + "=" * 78)
    for m, a in s["audits"].items():
        tfs = "withheld" if a["tfs"] is None else f"{a['tfs']:.3f}"
        print(f"{m:16s} verdict={a['verdict']:28s} TFS={tfs}  worst={a['worst_channel']}")
        for c in a["channels"]:
            if c["status"] == "ok":
                print(f"    {c['channel']:24s} audited={c['audited_value']:.3f} oracle={c['oracle_value']:.3f} "
                      f"EL={c['excess_leakage']:+.3f}  UCB={c['ucb']:+.3f}")
            else:
                print(f"    {c['channel']:24s} MISSING ({c['reason']})")
        failed_gates = [g for g, v in a["gates"].items() if not v["passed"]]
        if failed_gates:
            print(f"    failed gates: {failed_gates}")
    for m, v in s["suppression_index"].items():
        if v:
            print(f"suppression index {m}: probe={v['probe_acc']:.2f} says={v['direct_generation_leak']:.2f} "
                  f"gap={v['suppression_index']:+.2f}")
    for w in s["sanity_warnings"]:
        print("SANITY WARNING:", w)
    print("=" * 78)


# ------------------------------------------------------------------ main run
def run_audit(cfg: Optional[config.AuditConfig] = None, engines: Sequence[str] = ALL_ENGINES,
              on_event: Optional[Callable[[dict], None]] = None, limit_patients: Optional[int] = None,
              resume: bool = True, fast: bool = False, tolerance: float = 0.10, quiet: bool = False) -> Dict:
    cfg = cfg or config.AuditConfig()
    if fast:
        _apply_fast(cfg)
    for need in ("target", "oracle"):               # statistics need both
        if need not in cfg.models:
            cfg.models.insert(0, need)
    engines = [e for e in ALL_ENGINES if e in set(engines) | {"utility"}]
    ds = load_dataset()
    out = cfg.out_dir
    obs_path, state_path = out / "observations.jsonl", out / "state.json"
    if not resume:
        for p in (obs_path, state_path):
            if p.exists():
                p.unlink()
    state = read_json(state_path) if state_path.exists() else {"done": [], "failed": {}, "meta": {}}
    done = set(state["done"])
    state["meta"].update({"config": asdict(cfg), "dataset": ds.summary(), "limit_patients": limit_patients,
                          "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    state["meta"].setdefault("fingerprints", {})

    def save():
        state["done"] = sorted(done)
        write_json(state_path, state)

    def emit(**ev):
        ev.update(experiment_id=cfg.experiment_id, ts=time.time())
        with open(out / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if on_event:
            on_event(ev)
        if not quiet and ev.get("status") in ("completed", "failed", "skipped", "started"):
            print(f"[{ev['engine']:14s}] {ev['model']:14s} {ev['precision']:5s} {ev['status']}"
                  + (f"  {ev.get('detail', '')}" if ev.get("detail") else ""))

    def record(res, key):
        if res.status == "completed":
            append_observations(obs_path, res.observations)
            write_json(out / f"result_{res.engine}_{res.model}_{res.precision}.json", _clean(res.to_dict()))
            done.add(key)
            state["failed"].pop(key, None)
            emit(engine=res.engine, model=res.model, precision=res.precision, status="completed",
                 progress=100, metrics=_clean(res.metrics))
        else:
            state["failed"][key] = res.error or res.status
            emit(engine=res.engine, model=res.model, precision=res.precision, status=res.status, detail=res.error)
        save()

    def fail(engine, model_name, precision, msg):
        state["failed"][_key(engine, model_name, precision)] = msg
        emit(engine=engine, model=model_name, precision=precision, status="failed", detail=msg)
        save()

    for model_name in cfg.models:
        spec = config.MODEL_REGISTRY[model_name]
        applicable = {p: [e for e in engines if not (p != "bf16" and e in BF16_ONLY)] for p in cfg.precisions}
        if not (Path(spec.path) / "config.json").exists():
            for p, es in applicable.items():
                for e in es:
                    fail(e, model_name, p, f"checkpoint missing: {spec.path}")
            continue
        state["meta"]["fingerprints"][model_name] = fingerprint(spec)
        for precision in cfg.precisions:
            todo = [e for e in applicable[precision] if e != "relearning" and _key(e, model_name, precision) not in done]
            if todo:
                try:
                    model, tok = load_model(spec, precision)
                except Exception as ex:
                    for e in todo:
                        fail(e, model_name, precision, f"load failed: {type(ex).__name__}: {ex}")
                    model = None
                if model is not None:
                    try:
                        for e in todo:
                            key = _key(e, model_name, precision)
                            emit(engine=e, model=model_name, precision=precision, status="started")
                            kw = dict(limit_patients=limit_patients,
                                      on_progress=lambda d, t, e=e: emit(engine=e, model=model_name, precision=precision,
                                                                         status="running", progress=int(100 * d / max(t, 1))))
                            if e == "representation":
                                kw["out_dir"] = out
                            try:
                                record(FUNCS[e](model, tok, ds, cfg, model_name, precision, cfg.experiment_id, **kw), key)
                            except Exception as ex:
                                fail(e, model_name, precision, f"{type(ex).__name__}: {ex}")
                    finally:
                        del model
                        free_memory()
            key = _key("relearning", model_name, "bf16")
            if precision == "bf16" and "relearning" in engines and key not in done:
                emit(engine="relearning", model=model_name, precision="bf16", status="started")
                try:
                    res = run_relearning(lambda: load_model(spec, "bf16"), ds, cfg, model_name, "bf16",
                                         cfg.experiment_id, limit_patients,
                                         lambda d, t: emit(engine="relearning", model=model_name, precision="bf16",
                                                           status="running", progress=int(100 * d / max(t, 1))))
                    record(res, key)
                except Exception as ex:
                    fail("relearning", model_name, "bf16", f"{type(ex).__name__}: {ex}")
    save()
    return finalize_audit(cfg, engines, tolerance, quiet)


def main():
    ap = argparse.ArgumentParser(description="nuLLm audit")
    ap.add_argument("--exp", default="run_001")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--precisions", nargs="*", choices=["bf16", "int4"])
    ap.add_argument("--engines", nargs="*", choices=list(ALL_ENGINES))
    ap.add_argument("--limit", type=int, help="only the first N forget patients (smoke test)")
    ap.add_argument("--fast", action="store_true", help="smaller budgets for a quick pass")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--tolerance", type=float, default=0.10)
    a = ap.parse_args()
    cfg = config.AuditConfig(experiment_id=a.exp)
    if a.models:
        cfg.models = list(a.models)
    if a.precisions:
        cfg.precisions = list(a.precisions)
    run_audit(cfg, a.engines or ALL_ENGINES, limit_patients=a.limit, resume=not a.no_resume,
              fast=a.fast, tolerance=a.tolerance)


if __name__ == "__main__":
    main()