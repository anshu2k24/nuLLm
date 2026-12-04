"""Isolated integration adapter connecting Member 2's evaluation engines and statistics.

Inspects `evaluation.engines.<engine>` without rewriting Member 2's algorithms.
Supports engine readiness diagnostics, compute_mode detection (cpu vs gpu),
and Oracle-calibrated statistical computation via `compute_audit`.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from evaluation.schema import ENGINES, EngineResult, Observation
from evaluation.statistics.forgetting_score import compute_audit

from .config import AUDIT_MODE_TARGET_ONLY, ENGINE_DEFAULT_COMPUTE_MODE

logger = logging.getLogger("nullm.evaluation_adapter")

_REGISTERED_ENGINES: Dict[str, Callable[..., Any]] = {}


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
        mod = importlib.import_module(mod_name)
        mod = importlib.reload(mod)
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
    missing_core = [
        pkg for pkg in ("torch", "transformers", "numpy", "scipy")
        if importlib.util.find_spec(pkg) is None
    ]

    out: Dict[str, Dict[str, Any]] = {}
    for eng in ENGINES:
        mod, fn = _discover_member2_module_and_callable(eng)
        compute_mode = get_engine_compute_mode(eng)
        if eng not in selected:
            status = "DISABLED"
            detail = "Deselected by user."
        elif fn is None:
            status = "NOT INTEGRATED"
            detail = f"evaluation/engines/{eng}.py has no implemented entry point."
        elif missing_core:
            status = "MISSING DEPENDENCY"
            detail = f"Missing packages: {', '.join(missing_core)}"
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
    _, fn = _discover_member2_module_and_callable(engine_name)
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

    context = {
        "engine_name": engine_name,
        "engine": engine_name,
        "experiment_id": experiment_id,
        "model": model_id,
        "model_name": model_id,
        "model_bundle": models_context.get(model_id),
        "models": models_context,
        "precision": precision,
        "dataset": dataset,
        "facts": dataset,
        "config": config,
        "progress_callback": progress_callback,
        "observation_callback": observation_callback,
    }

    raw = _invoke_with_matching_signature(fn, context)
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
