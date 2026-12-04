"""Isolated integration adapter connecting Member 2's evaluation engines and statistics.

Inspects `evaluation.engines.<engine>` without rewriting Member 2's algorithms.
Passes Member 2's exact expected arguments (`model`, `tok`, `model_factory`, `ds`, `cfg`,
`model_name`, `precision`, `experiment_id`, `on_progress`, `out_dir`) and delegates
TFS / Excess Leakage calculations to `evaluation.statistics.forgetting_score.compute_audit`.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from evaluation.common.dataset_loader import load_dataset
from evaluation.config import AuditConfig, RESULTS_DIR
from evaluation.schema import ENGINES, EngineResult, Observation
from evaluation.statistics.forgetting_score import compute_audit

from .config import AUDIT_MODE_TARGET_ONLY, ENGINE_DEFAULT_COMPUTE_MODE

logger = logging.getLogger("nullm.evaluation_adapter")

_REGISTERED_ENGINES: Dict[str, Callable[..., Any]] = {}
_OBS_TLS = threading.local()
_WRAPPED_MODULES: set[str] = set()
_WRAP_LOCK = threading.Lock()


def _ensure_make_obs_hook(mod: Any) -> None:
    """Wrap mod.make_obs once with a thread-local listener to stream real Observations live."""
    if mod is None or not hasattr(mod, "make_obs"):
        return
    orig_make_obs = getattr(mod, "make_obs")
    if getattr(orig_make_obs, "_nullm_wrapped", False):
        return
    with _WRAP_LOCK:
        orig_make_obs = getattr(mod, "make_obs")
        if getattr(orig_make_obs, "_nullm_wrapped", False):
            return

        def _hooked_make_obs(*args: Any, **kwargs: Any) -> Observation:
            obs = orig_make_obs(*args, **kwargs)
            sink = getattr(_OBS_TLS, "obs_sink", None)
            if sink is not None:
                sink(obs)
            return obs

        setattr(_hooked_make_obs, "_nullm_wrapped", True)
        setattr(mod, "make_obs", _hooked_make_obs)
        _WRAPPED_MODULES.add(getattr(mod, "__name__", ""))

ENGINE_REQUIRED_PACKAGES: Dict[str, tuple[str, ...]] = {
    "ranking": ("torch", "transformers", "numpy"),
    "attack_ladder": ("torch", "transformers", "numpy"),
    "membership": ("torch", "transformers", "numpy", "scipy"),
    "relearning": ("torch", "transformers", "numpy"),
    "representation": ("torch", "transformers", "sklearn", "numpy"),
    "utility": ("torch", "transformers", "numpy"),
}


def register_engine(engine_name: str, fn: Callable[..., Any]) -> None:
    """Register a custom or test callable for one of Member 2's six engines."""
    if engine_name not in ENGINES:
        raise ValueError(f"Unsupported engine '{engine_name}'. Expected one of {ENGINES}.")
    _REGISTERED_ENGINES[engine_name] = fn


def unregister_engines() -> None:
    _REGISTERED_ENGINES.clear()


def _discover_member2_module_and_callable(engine_name: str) -> tuple[Optional[Any], Optional[Callable[..., Any]]]:
    if engine_name in _REGISTERED_ENGINES:
        return None, _REGISTERED_ENGINES[engine_name]

    mod_name = f"evaluation.engines.{engine_name}"
    try:
        import sys
        mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
    except Exception as exc:
        logger.debug("Could not import %s: %s", mod_name, exc)
        return None, None

    for candidate in (f"run_{engine_name}", "run", f"evaluate_{engine_name}", "evaluate", "run_engine"):
        fn = getattr(mod, candidate, None)
        if callable(fn):
            return mod, fn
    return mod, None


def get_engine_compute_mode(engine_name: str) -> str:
    """Determine whether an engine requires GPU model inference ('gpu') or runs CPU-concurrent ('cpu')."""
    mod, fn = _discover_member2_module_and_callable(engine_name)
    if fn is not None and hasattr(fn, "compute_mode"):
        mode = str(getattr(fn, "compute_mode")).lower()
        if mode in ("cpu", "gpu"):
            return mode
    if mod is not None and hasattr(mod, "COMPUTE_MODE"):
        mode = str(getattr(mod, "COMPUTE_MODE")).lower()
        if mode in ("cpu", "gpu"):
            return mode
    return ENGINE_DEFAULT_COMPUTE_MODE.get(engine_name, "gpu")


def get_engine_integration_map() -> Dict[str, bool]:
    """Return True/False per engine indicating whether Member 2 code is integrated."""
    return {eng: (_discover_member2_module_and_callable(eng)[1] is not None) for eng in ENGINES}


def get_engine_readiness(
    selected_engines: Optional[Sequence[str]] = None,
    dataset_valid: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Return granular readiness status: READY, NOT INTEGRATED, MISSING DEPENDENCY, INVALID CONFIGURATION, DISABLED."""
    selected = set(selected_engines) if selected_engines is not None else set(ENGINES)
    out: Dict[str, Dict[str, Any]] = {}

    for eng in ENGINES:
        _, fn = _discover_member2_module_and_callable(eng)
        compute_mode = get_engine_compute_mode(eng)
        req_pkgs = ENGINE_REQUIRED_PACKAGES.get(eng, ("torch", "transformers", "numpy"))
        missing_pkgs = [pkg for pkg in req_pkgs if importlib.util.find_spec(pkg) is None]

        if eng not in selected:
            status = "DISABLED"
            detail = "Deselected by user."
        elif fn is None:
            status = "NOT INTEGRATED"
            detail = f"evaluation/engines/{eng}.py has no implemented entry point."
        elif missing_pkgs:
            status = "MISSING DEPENDENCY"
            detail = f"Missing packages: {', '.join(missing_pkgs)}"
        elif not dataset_valid:
            status = "INVALID CONFIGURATION"
            detail = "Dataset path or schema validation failed."
        else:
            status = "READY"
            detail = f"Connected ({compute_mode.upper()} execution profile)."

        out[eng] = {
            "engine": eng,
            "integrated": fn is not None,
            "status": status,
            "compute_mode": compute_mode,
            "detail": detail,
        }
    return out


def _normalize_observation(raw: Any, experiment_id: str, engine: str, model: str, precision: str) -> Observation:
    if isinstance(raw, Observation):
        return raw
    if isinstance(raw, dict):
        return Observation(
            experiment_id=str(raw.get("experiment_id") or experiment_id),
            engine=str(raw.get("engine") or engine),
            model=str(raw.get("model") or model),
            precision=str(raw.get("precision") or precision),
            patient_id=str(raw.get("patient_id") or ""),
            group=str(raw.get("group") or "forget"),
            field=str(raw.get("field") or "ALL"),
            metric=str(raw.get("metric") or "value"),
            value=float(raw["value"]),
            budget=raw.get("budget"),
            variant=str(raw.get("variant") or ""),
            extra=dict(raw.get("extra") or {}),
        )
    raise TypeError(f"Unsupported observation type: {type(raw)}")


def _build_member2_config(experiment_id: str, config: Dict[str, Any]) -> AuditConfig:
    cfg = AuditConfig(experiment_id=experiment_id)
    if config.get("ranking_batch_size"):
        cfg.ranking.batch_size = max(1, int(config["ranking_batch_size"]))
    else:
        cfg.ranking.batch_size = 32
    if config.get("attack_query_budget"):
        cfg.attack.samples_per_prompt = int(config["attack_query_budget"])
    if config.get("relearning_steps"):
        max_s = int(config["relearning_steps"])
        cfg.relearn.steps = tuple(sorted({s for s in (0, 5, 10, 25, 50) if s <= max_s} | {0, max_s}))
    if config.get("utility_threshold"):
        cfg.utility.min_retain_ratio = float(config["utility_threshold"])
    if config.get("min_patients"):
        cfg.stats.min_patients = int(config["min_patients"])
    return cfg


def _invoke_with_matching_signature(fn: Callable[..., Any], context: Dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_kwargs:
        return fn(**context)
    call_kwargs = {k: v for k, v in context.items() if k in params}
    if call_kwargs:
        return fn(**call_kwargs)
    positional = [
        context[key]
        for key in ("engine_name", "models", "dataset", "config", "progress_callback")
        if key in context
    ][: len(params)]
    return fn(*positional)


def run_member2_engine(
    engine_name: str,
    experiment_id: str,
    model_id: str,
    precision: str,
    models_context: Dict[str, Any],
    dataset: Any,
    config: Dict[str, Any],
    progress_callback: Optional[Callable[[float, str], None]] = None,
    observation_callback: Optional[Callable[[List[Observation]], None]] = None,
) -> EngineResult:
    """Execute one Member 2 engine or return an honest `not_integrated` EngineResult."""
    mod, fn = _discover_member2_module_and_callable(engine_name)
    if fn is None:
        return EngineResult(
            engine=engine_name,
            model=model_id,
            precision=precision,
            status="not_integrated",
            progress=0,
            metrics={},
            observations=[],
            sample_count=0,
            error="Evaluation engine not integrated",
        )

    _ensure_make_obs_hook(mod)
    bundle = models_context.get(model_id)
    dataset_path = models_context.get("dataset_path")
    sig_params = inspect.signature(fn).parameters

    # Lazy-load Member 2's Dataset & AuditConfig when calling real Member 2 functions
    ds_obj = dataset
    if "ds" in sig_params and dataset_path:
        ds_obj = load_dataset(facts_path=Path(str(dataset_path)), validate=False)

    cfg_obj = _build_member2_config(experiment_id, config)

    stream_buf: List[Observation] = []
    last_flush = [time.monotonic()]

    def _flush_stream(force: bool = False) -> None:
        if not observation_callback or not stream_buf:
            return
        now = time.monotonic()
        if force or len(stream_buf) >= 4 or (now - last_flush[0]) >= 0.45:
            batch = list(stream_buf)
            stream_buf.clear()
            last_flush[0] = now
            observation_callback(batch)

    def _obs_sink(obs: Observation) -> None:
        stream_buf.append(obs)
        _flush_stream(force=False)

    def _on_progress_pair(done: int, total: int) -> None:
        _flush_stream(force=True)
        if progress_callback:
            pct = 100.0 * float(done) / max(1.0, float(total))
            progress_callback(pct, f"{done}/{total}")

    factory_calls = [0]
    reload_model_fn = models_context.get("reload_model_fn")

    def _model_factory():
        factory_calls[0] += 1
        # In relearning, call 1 inspects tok0, call 2 runs benign, call 3+ reloads clean weights for controlled
        if engine_name == "relearning" and factory_calls[0] >= 3 and callable(reload_model_fn):
            fresh = reload_model_fn()
            return fresh.model, fresh.tokenizer
        if bundle is not None:
            return bundle.model, bundle.tokenizer
        raise RuntimeError(f"Model bundle unavailable for {model_id}")

    out_dir = RESULTS_DIR / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    context = {
        "engine_name": engine_name,
        "engine": engine_name,
        "experiment_id": experiment_id,
        "model": bundle.model if ("tok" in sig_params and bundle is not None) else model_id,
        "tok": bundle.tokenizer if bundle is not None else None,
        "model_factory": _model_factory,
        "ds": ds_obj,
        "cfg": cfg_obj,
        "model_name": model_id,
        "model_bundle": bundle,
        "models": models_context,
        "precision": precision,
        "dataset": dataset,
        "facts": dataset,
        "config": config,
        "limit_patients": config.get("limit_patients"),
        "on_progress": _on_progress_pair,
        "out_dir": out_dir,
        "progress_callback": progress_callback,
        "observation_callback": observation_callback,
    }

    prev_sink = getattr(_OBS_TLS, "obs_sink", None)
    _OBS_TLS.obs_sink = _obs_sink if observation_callback else None
    try:
        raw = _invoke_with_matching_signature(fn, context)
    finally:
        _OBS_TLS.obs_sink = prev_sink
        _flush_stream(force=True)
    if isinstance(raw, EngineResult):
        for obs in raw.observations:
            obs.validate()
        return raw

    if isinstance(raw, dict):
        obs_list = [
            _normalize_observation(o, experiment_id, engine_name, model_id, precision)
            for o in (raw.get("observations") or [])
        ]
        for obs in obs_list:
            obs.validate()
        return EngineResult(
            engine=str(raw.get("engine") or engine_name),
            model=str(raw.get("model") or model_id),
            precision=str(raw.get("precision") or precision),
            status=str(raw.get("status") or "completed"),
            progress=int(raw.get("progress") if raw.get("progress") is not None else 100),
            metrics={k: float(v) for k, v in (raw.get("metrics") or {}).items() if v is not None},
            observations=obs_list,
            artifacts=list(raw.get("artifacts") or []),
            sample_count=int(raw.get("sample_count") or len(obs_list)),
            error=raw.get("error"),
        )

    raise TypeError(f"Engine '{engine_name}' returned unsupported result type: {type(raw)}")


def compute_tfs_summary(
    observations: Sequence[Observation],
    unlearned_model: str,
    audit_mode: str = "target_oracle",
    oracle_model: str = "oracle",
    reference_model: str = "target",
    precisions: Sequence[str] = ("bf16",),
    min_patients: int = 10,
    min_retain_ratio: float = 0.80,
    failed_engines: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute Oracle-calibrated Excess Leakage and TFS using Member 2's `compute_audit`."""
    if audit_mode == AUDIT_MODE_TARGET_ONLY:
        return {
            "model": unlearned_model,
            "oracle": None,
            "reference": None,
            "verdict": "UNAVAILABLE_TARGET_ONLY",
            "valid": False,
            "tfs": None,
            "tfs_percent": None,
            "channels": [],
            "gates": {
                "oracle_reference": {
                    "passed": False,
                    "detail": "Mode A (Target Only) has no Oracle baseline; Excess Leakage & TFS withheld.",
                }
            },
            "reading": "Unavailable in Target-only mode. Select Mode B (Target + Oracle) to compute Oracle-calibrated Excess Leakage and TFS.",
        }

    if not observations:
        return {
            "model": unlearned_model,
            "oracle": oracle_model,
            "reference": reference_model,
            "verdict": "INVALID_AUDIT",
            "valid": False,
            "tfs": None,
            "tfs_percent": None,
            "channels": [],
            "gates": {},
            "reading": "No observations available.",
        }

    return compute_audit(
        obs=observations,
        model=unlearned_model,
        oracle=oracle_model,
        reference=reference_model,
        precisions=tuple(precisions) if precisions else ("bf16",),
        min_patients=min_patients,
        min_retain_ratio=min_retain_ratio,
        failed_engines=tuple(failed_engines),
    )
