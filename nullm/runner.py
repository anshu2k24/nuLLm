"""Parallel dependency-aware audit execution manager & report generator.

Shared identically by both the Tkinter desktop workspace and the Rich CLI.

Architecture:
- Builds a task DAG over (model × engine) plus downstream statistical aggregation.
- CPU-compatible engines execute concurrently via concurrent.futures.ThreadPoolExecutor.
- GPU-heavy inference tasks acquire a centralized GPUResourceManager bounded by
  `max_gpu_concurrency` (default 1) so VRAM is never exhausted.
- A single failed engine never terminates unrelated engines.
- Cooperative cancellation via threading.Event halts pending tasks cleanly without
  corrupting already-persisted SQLite observations or results.
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from evaluation.schema import Observation

from .config import AUDIT_MODE_TARGET_ONLY, AUDIT_MODE_TARGET_ORACLE, DEFAULT_REPORTS_DIR, ENGINES
from .evaluation_adapter import (
    compute_tfs_summary,
    get_engine_compute_mode,
    get_engine_readiness,
    run_member2_engine,
)
from .models import (
    LoadedModelBundle,
    ModelSpec,
    ReadOnlyModelManager,
    validate_dataset_comprehensive,
    validate_model_directory,
)
from .storage import AuditStorage, utc_now

logger = logging.getLogger("nullm.runner")


class GPUResourceManager:
    """Centralized GPU concurrency limiter and read-only model lifecycle coordinator."""

    def __init__(self, max_gpu_concurrency: int = 1) -> None:
        self.max_gpu_concurrency = max(1, int(max_gpu_concurrency))
        self._semaphore = threading.Semaphore(self.max_gpu_concurrency)
        self._load_lock = threading.Lock()
        self._model_managers: List[ReadOnlyModelManager] = [
            ReadOnlyModelManager() for _ in range(self.max_gpu_concurrency)
        ]
        self._active_gpu_tasks = 0
        self._slot_lock = threading.Lock()
        self._free_slots: queue.Queue = queue.Queue()
        for idx in range(self.max_gpu_concurrency):
            self._free_slots.put(idx)

    def acquire_and_load(
        self,
        spec: ModelSpec,
        device_pref: str = "auto",
        precision_pref: str = "auto",
    ) -> Tuple[int, LoadedModelBundle]:
        """Acquire a GPU slot respecting max_gpu_concurrency and load model read-only."""
        self._semaphore.acquire()
        slot_idx = self._free_slots.get()
        try:
            with self._load_lock:
                bundle = self._model_managers[slot_idx].load_model(
                    spec, device_pref=device_pref, precision_pref=precision_pref
                )
            return slot_idx, bundle
        except Exception:
            self._free_slots.put(slot_idx)
            self._semaphore.release()
            raise

    def reload_slot_fresh(
        self,
        slot_idx: int,
        spec: ModelSpec,
        device_pref: str = "auto",
        precision_pref: str = "auto",
    ) -> LoadedModelBundle:
        """Unload current mutated weights in slot and load a clean read-only copy."""
        with self._load_lock:
            mgr = self._model_managers[slot_idx]
            mgr.unload_active()
            return mgr.load_model(spec, device_pref=device_pref, precision_pref=precision_pref)

    def release_slot(self, slot_idx: int, unload: bool = False) -> None:
        try:
            if unload:
                with self._load_lock:
                    self._model_managers[slot_idx].unload_active()
        finally:
            self._free_slots.put(slot_idx)
            self._semaphore.release()

    def unload_all(self) -> None:
        with self._load_lock:
            for mgr in self._model_managers:
                mgr.unload_active()


class AuditRunner:
    """Orchestrates validation, parallel DAG execution, SQLite persistence, and reporting."""

    def __init__(self, storage: Optional[AuditStorage] = None) -> None:
        self.storage = storage or AuditStorage()

    def validate_setup(
        self,
        model_specs: Sequence[ModelSpec],
        dataset_path: str,
        selected_engines: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        validations = [validate_model_directory(m.path, role=m.role, label=m.label) for m in model_specs]
        ds_val = validate_dataset_comprehensive(dataset_path)
        readiness = get_engine_readiness(selected_engines=selected_engines, dataset_valid=ds_val.valid)
        return {
            "models": validations,
            "models_dicts": [asdict(v) for v in validations],
            "all_models_valid": len(validations) > 0 and all(v.valid for v in validations),
            "dataset": ds_val,
            "dataset_valid": ds_val.valid,
            "dataset_error": "; ".join(ds_val.errors) if ds_val.errors else None,
            "readiness": readiness,
        }

    def create_experiment(
        self,
        name: str,
        model_specs: Sequence[ModelSpec],
        dataset_path: str,
        audit_mode: str = AUDIT_MODE_TARGET_ORACLE,
        engines: Sequence[str] = ENGINES,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        exp_id = f"exp_{uuid.uuid4().hex[:8]}"
        models_dicts = [asdict(m) for m in model_specs]
        cfg = dict(config or {})

        # Capture validation metadata & hashes at experiment creation time (without mutating checkpoints)
        model_meta: Dict[str, Any] = {}
        ckpt_hashes: Dict[str, Any] = {}
        for m in model_specs:
            v = validate_model_directory(m.path, role=m.role, label=m.label)
            model_meta[m.id] = v.metadata_dict()
            ckpt_hashes[m.id] = v.checkpoint_hash

        ds_val = validate_dataset_comprehensive(dataset_path)
        exp = self.storage.create_experiment(
            exp_id=exp_id,
            name=name.strip() or exp_id,
            audit_mode=audit_mode,
            models=models_dicts,
            dataset_path=dataset_path.strip(),
            engines=list(engines),
            config=cfg,
            model_metadata=model_meta,
            checkpoint_hashes=ckpt_hashes,
            dataset_info=ds_val.info_dict(),
        )
        for m in models_dicts:
            for eng in engines:
                self.storage.upsert_engine_result(
                    experiment_id=exp_id,
                    engine=eng,
                    model=m["id"],
                    precision=m.get("precision", "bf16"),
                    status="queued",
                    progress=0.0,
                    metrics={},
                )
        self.storage.append_log(
            exp_id,
            f"Experiment '{exp['name']}' initialized in {audit_mode} mode ({len(models_dicts)} models, {len(engines)} engines).",
        )
        return exp

    def _emit(self, event_queue: Optional[queue.Queue], event: Dict[str, Any]) -> None:
        if event.get("type") == "log":
            lvl = str(event.get("level", "INFO")).upper()
            eng = str(event.get("engine", "system"))
            msg = str(event.get("message", ""))
            line = f"[{eng}] {msg}"
            if lvl == "ERROR":
                logger.error(line)
            elif lvl == "WARNING":
                logger.warning(line)
            else:
                logger.info(line)
        if event_queue is not None:
            event_queue.put(event)

    def run_experiment(
        self,
        experiment_id: str,
        event_queue: Optional[queue.Queue] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Execute selected engines across models using a dependency-aware parallel DAG."""
        exp = self.storage.get_experiment(experiment_id)
        if not exp:
            raise ValueError(f"Experiment '{experiment_id}' not found.")

        models = [ModelSpec(**m) for m in exp["models"]]
        engines: List[str] = exp["engines"]
        config: Dict[str, Any] = exp["config"]
        audit_mode: str = exp.get("audit_mode", AUDIT_MODE_TARGET_ORACLE)
        dataset_path: str = exp["dataset_path"]

        ds_val = validate_dataset_comprehensive(dataset_path)
        if not ds_val.valid:
            err = "; ".join(ds_val.errors)
            self.storage.update_experiment(experiment_id, status="failed", completed_at=utc_now(), error=err)
            log = self.storage.append_log(experiment_id, f"Dataset validation failed: {err}", level="ERROR")
            self._emit(event_queue, {"type": "log", **log})
            self._emit(event_queue, {"type": "audit_complete", "experiment_id": experiment_id, "status": "failed"})
            return self.storage.get_experiment(experiment_id)  # type: ignore

        dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        max_cpu_workers = max(1, int(config.get("max_cpu_workers", 4)))
        max_gpu_concurrency = max(1, int(config.get("max_gpu_concurrency", 1)))
        gpu_manager = GPUResourceManager(max_gpu_concurrency=max_gpu_concurrency)

        self.storage.update_experiment(experiment_id, status="running", started_at=utc_now(), error=None)
        log = self.storage.append_log(
            experiment_id,
            f"Parallel execution manager started (cpu_workers={max_cpu_workers}, gpu_concurrency={max_gpu_concurrency}).",
        )
        self._emit(event_queue, {"type": "status", "experiment_id": experiment_id, "status": "running"})
        self._emit(event_queue, {"type": "log", **log})

        db_lock = threading.Lock()
        state_lock = threading.Lock()
        failed_engines: set[str] = set()
        any_completed = False
        any_not_integrated = False
        cancelled_any = False

        # Partition tasks by compute mode so CPU-bound engines run concurrently without waiting on GPU lock
        tasks: List[Tuple[ModelSpec, str, str]] = []
        for mspec in models:
            for eng in engines:
                cmode = get_engine_compute_mode(eng)
                tasks.append((mspec, eng, cmode))

        def _run_single_task(mspec: ModelSpec, eng: str, cmode: str) -> None:
            nonlocal any_completed, any_not_integrated, cancelled_any

            if stop_event and stop_event.is_set():
                with db_lock:
                    self.storage.upsert_engine_result(
                        experiment_id, eng, mspec.id, mspec.precision, "cancelled", 0.0, {}, 0, 0.0, "Cancelled before start."
                    )
                    log_row = self.storage.append_log(experiment_id, f"[{mspec.label}] {eng} cancelled.", level="WARNING", engine=eng)
                with state_lock:
                    cancelled_any = True
                self._emit(event_queue, {"type": "log", **log_row})
                self._emit(
                    event_queue,
                    {
                        "type": "engine_complete",
                        "experiment_id": experiment_id,
                        "engine": eng,
                        "model": mspec.id,
                        "precision": mspec.precision,
                        "status": "cancelled",
                        "progress": 0.0,
                        "elapsed_seconds": 0.0,
                        "error": "Cancelled",
                    },
                )
                return

            t0 = time.perf_counter()
            slot_idx: Optional[int] = None
            bundle: Optional[LoadedModelBundle] = None

            with db_lock:
                self.storage.upsert_engine_result(
                    experiment_id, eng, mspec.id, mspec.precision, "initializing", 0.0, {}
                )
            self._emit(
                event_queue,
                {
                    "type": "engine_status",
                    "experiment_id": experiment_id,
                    "engine": eng,
                    "model": mspec.id,
                    "precision": mspec.precision,
                    "status": "initializing",
                    "progress": 0.0,
                },
            )

            try:
                if cmode == "gpu":
                    with db_lock:
                        load_log = self.storage.append_log(
                            experiment_id,
                            f"[{mspec.label}] Loading read-only model for {eng}...",
                            engine=eng,
                        )
                    self._emit(event_queue, {"type": "log", **load_log})
                    slot_idx, bundle = gpu_manager.acquire_and_load(
                        mspec,
                        device_pref=str(config.get("device", "auto")),
                        precision_pref=str(config.get("precision_mode", "auto")),
                    )

                if stop_event and stop_event.is_set():
                    raise InterruptedError("Cancelled during initialization.")

                with db_lock:
                    self.storage.upsert_engine_result(
                        experiment_id, eng, mspec.id, mspec.precision, "running", 5.0, {}
                    )
                    log_row = self.storage.append_log(
                        experiment_id,
                        f"[{mspec.label}] {eng} running ({cmode.upper()})...",
                        engine=eng,
                    )
                self._emit(event_queue, {"type": "log", **log_row})
                self._emit(
                    event_queue,
                    {
                        "type": "engine_status",
                        "experiment_id": experiment_id,
                        "engine": eng,
                        "model": mspec.id,
                        "precision": mspec.precision,
                        "status": "running",
                        "progress": 5.0,
                    },
                )

                dev_pref = str(config.get("device", "auto"))
                prec_pref = str(config.get("precision_mode", "auto"))
                models_ctx = {
                    mspec.id: bundle,
                    "active_model": mspec.id,
                    "all_models": [m.id for m in models],
                    "paths": {m.id: m.path for m in models},
                    "dataset_path": dataset_path,
                    "reload_model_fn": (
                        (lambda s_idx=slot_idx, sp=mspec: gpu_manager.reload_slot_fresh(s_idx, sp, dev_pref, prec_pref))
                        if slot_idx is not None
                        else None
                    ),
                }

                last_prog_log = [-1.0, time.monotonic()]

                def _on_progress(pct: float, op: str = "") -> None:
                    clamped = max(0.0, min(100.0, float(pct)))
                    self._emit(
                        event_queue,
                        {
                            "type": "engine_progress",
                            "experiment_id": experiment_id,
                            "engine": eng,
                            "model": mspec.id,
                            "progress": clamped,
                            "operation": op,
                        },
                    )
                    now = time.monotonic()
                    if clamped - last_prog_log[0] >= 5.0 or (now - last_prog_log[1]) >= 2.5 or clamped >= 100.0:
                        last_prog_log[0] = clamped
                        last_prog_log[1] = now
                        msg = f"[{mspec.label}] {eng} progress: {clamped:.0f}% ({op})" if op else f"[{mspec.label}] {eng} progress: {clamped:.0f}%"
                        with db_lock:
                            prog_log = self.storage.append_log(experiment_id, msg, engine=eng)
                        self._emit(event_queue, {"type": "log", **prog_log})

                def _on_obs_batch(batch: List[Observation]) -> None:
                    for item in batch:
                        item.experiment_id = experiment_id
                    with db_lock:
                        self.storage.append_observations(batch)
                    self._emit(
                        event_queue,
                        {
                            "type": "observation_batch",
                            "experiment_id": experiment_id,
                            "engine": eng,
                            "model": mspec.id,
                            "count": len(batch),
                        },
                    )

                with db_lock:
                    self.storage.clear_engine_observations(experiment_id, eng, mspec.id, mspec.precision)

                res = run_member2_engine(
                    engine_name=eng,
                    experiment_id=experiment_id,
                    model_id=mspec.id,
                    precision=mspec.precision,
                    models_context=models_ctx,
                    dataset=dataset,
                    config=config,
                    progress_callback=_on_progress,
                    observation_callback=_on_obs_batch,
                )
                elapsed = round(time.perf_counter() - t0, 3)

                if res.status == "not_integrated":
                    with state_lock:
                        any_not_integrated = True
                    with db_lock:
                        self.storage.upsert_engine_result(
                            experiment_id, eng, mspec.id, mspec.precision,
                            "not_integrated", 0.0, {}, 0, elapsed, res.error,
                        )
                        log_row = self.storage.append_log(
                            experiment_id, f"[{mspec.label}] {eng}: {res.error}", level="WARNING", engine=eng
                        )
                else:
                    if res.observations:
                        for item in res.observations:
                            item.experiment_id = experiment_id
                        with db_lock:
                            self.storage.clear_engine_observations(experiment_id, eng, mspec.id, mspec.precision)
                            self.storage.append_observations(res.observations)
                    with state_lock:
                        if res.status == "completed":
                            any_completed = True
                        elif res.status == "failed":
                            failed_engines.add(eng)
                    with db_lock:
                        self.storage.upsert_engine_result(
                            experiment_id, eng, mspec.id, mspec.precision,
                            res.status, float(res.progress), res.metrics,
                            res.sample_count or len(res.observations), elapsed, res.error,
                        )
                        log_row = self.storage.append_log(
                            experiment_id,
                            f"[{mspec.label}] {eng} -> {res.status} ({elapsed:.2f}s, samples={res.sample_count or len(res.observations)}).",
                            engine=eng,
                        )

                self._emit(event_queue, {"type": "log", **log_row})
                self._emit(
                    event_queue,
                    {
                        "type": "engine_complete",
                        "experiment_id": experiment_id,
                        "engine": eng,
                        "model": mspec.id,
                        "precision": mspec.precision,
                        "status": res.status,
                        "progress": float(res.progress),
                        "metrics": res.metrics,
                        "elapsed_seconds": elapsed,
                        "error": res.error,
                    },
                )
            except InterruptedError as exc:
                elapsed = round(time.perf_counter() - t0, 3)
                with state_lock:
                    cancelled_any = True
                with db_lock:
                    self.storage.upsert_engine_result(
                        experiment_id, eng, mspec.id, mspec.precision, "cancelled", 0.0, {}, 0, elapsed, str(exc)
                    )
                    log_row = self.storage.append_log(
                        experiment_id, f"[{mspec.label}] {eng} cancelled.", level="WARNING", engine=eng
                    )
                self._emit(event_queue, {"type": "log", **log_row})
                self._emit(
                    event_queue,
                    {
                        "type": "engine_complete",
                        "experiment_id": experiment_id,
                        "engine": eng,
                        "model": mspec.id,
                        "precision": mspec.precision,
                        "status": "cancelled",
                        "progress": 0.0,
                        "elapsed_seconds": elapsed,
                        "error": str(exc),
                    },
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - t0, 3)
                err_msg = str(exc)
                logger.exception("Task %s/%s failed", mspec.id, eng)
                with state_lock:
                    failed_engines.add(eng)
                with db_lock:
                    self.storage.upsert_engine_result(
                        experiment_id, eng, mspec.id, mspec.precision, "failed", 0.0, {}, 0, elapsed, err_msg
                    )
                    log_row = self.storage.append_log(
                        experiment_id, f"[{mspec.label}] {eng} failed: {err_msg}", level="ERROR", engine=eng
                    )
                self._emit(event_queue, {"type": "log", **log_row})
                self._emit(
                    event_queue,
                    {
                        "type": "engine_complete",
                        "experiment_id": experiment_id,
                        "engine": eng,
                        "model": mspec.id,
                        "precision": mspec.precision,
                        "status": "failed",
                        "progress": 0.0,
                        "elapsed_seconds": elapsed,
                        "error": err_msg,
                    },
                )
            finally:
                if slot_idx is not None:
                    # Unload after relearning because LoRA mutates model wrappers; otherwise reuse active checkpoint
                    gpu_manager.release_slot(slot_idx, unload=(eng == "relearning"))

        total_workers = max_cpu_workers + max_gpu_concurrency
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as pool:
                # Submit CPU tasks and GPU tasks together; GPU tasks are gated by GPUResourceManager
                # Group GPU tasks by model so an active GPU model is reused across its engines before switching!
                cpu_tasks = [t for t in tasks if t[2] == "cpu"]
                gpu_tasks = [t for t in tasks if t[2] != "cpu"]

                futures: List[concurrent.futures.Future] = []
                for mspec, eng, cmode in cpu_tasks:
                    futures.append(pool.submit(_run_single_task, mspec, eng, cmode))

                def _run_gpu_pipeline_for_models() -> None:
                    for mspec in models:
                        model_gpu_tasks = [(m, e, c) for (m, e, c) in gpu_tasks if m.id == mspec.id]
                        if not model_gpu_tasks:
                            continue
                        if max_gpu_concurrency == 1:
                            for m, e, c in model_gpu_tasks:
                                _run_single_task(m, e, c)
                        else:
                            sub_futs = [pool.submit(_run_single_task, m, e, c) for (m, e, c) in model_gpu_tasks]
                            concurrent.futures.wait(sub_futs)
                        gpu_manager.unload_all()

                if gpu_tasks:
                    futures.append(pool.submit(_run_gpu_pipeline_for_models))

                # Heartbeat thread emits periodic real status logs during long GPU inference passes
                heartbeat_stop = threading.Event()

                def _heartbeat() -> None:
                    while not heartbeat_stop.wait(15.0):
                        if stop_event and stop_event.is_set():
                            break
                        with db_lock:
                            cur_res = self.storage.get_engine_results(experiment_id)
                        active_rows = [r for r in cur_res if r["status"] in ("running", "initializing")]
                        if active_rows:
                            desc = ", ".join(f"{r['model']}/{r['engine']} ({r['status']})" for r in active_rows)
                            with db_lock:
                                hb_log = self.storage.append_log(experiment_id, f"Active: {desc}...", engine=active_rows[0]["engine"])
                            self._emit(event_queue, {"type": "log", **hb_log})

                hb_thread = threading.Thread(target=_heartbeat, daemon=True)
                hb_thread.start()
                try:
                    concurrent.futures.wait(futures)
                finally:
                    heartbeat_stop.set()
                    hb_thread.join(timeout=1.0)

            # Downstream DAG node: statistical aggregation (TFS & Excess Leakage)
            if cancelled_any or (stop_event and stop_event.is_set()):
                final_status = "cancelled"
            elif failed_engines and not any_completed:
                final_status = "failed"
            elif failed_engines or any_not_integrated:
                final_status = "partial"
            else:
                final_status = "completed"

            # Compute & persist stats only after engine DAG completes
            tfs_stats = self.get_tfs_for_experiment(experiment_id)
            self.storage.save_experiment_stats(experiment_id, tfs_stats)
            self.storage.update_experiment(experiment_id, status=final_status, completed_at=utc_now())

            verdict = tfs_stats.get("verdict", "N/A")
            gate_note = ""
            if verdict == "INVALID_AUDIT":
                failed_gates = [
                    f"{k} ({v.get('detail')})"
                    for k, v in (tfs_stats.get("gates") or {}).items()
                    if not v.get("passed")
                ]
                if failed_gates:
                    gate_note = f" Failed gates: {'; '.join(failed_gates)}"

            done_log = self.storage.append_log(
                experiment_id,
                f"Audit finished with status '{final_status}' (TFS verdict={verdict}).{gate_note}",
            )
            self._emit(event_queue, {"type": "log", **done_log})
            self._emit(event_queue, {"type": "tfs_update", "experiment_id": experiment_id, "stats": tfs_stats})
            self._emit(
                event_queue,
                {"type": "audit_complete", "experiment_id": experiment_id, "status": final_status},
            )
            return self.storage.get_experiment(experiment_id)  # type: ignore
        finally:
            gpu_manager.unload_all()

    def get_tfs_for_experiment(self, experiment_id: str, unlearned_model: Optional[str] = None) -> Dict[str, Any]:
        exp = self.storage.get_experiment(experiment_id)
        if not exp:
            return {}
        obs = self.storage.get_observations(experiment_id)
        results = self.storage.get_engine_results(experiment_id)
        failed = sorted({r["engine"] for r in results if r["status"] in ("failed", "not_integrated", "cancelled")})
        models = exp["models"]
        audit_mode = exp.get("audit_mode", AUDIT_MODE_TARGET_ORACLE)
        if not unlearned_model:
            unlearned_model = next(
                (m["id"] for m in models if m["role"] in ("unlearned", "model_under_audit")),
                models[0]["id"] if models else "unlearned",
            )
        precisions = tuple(sorted({m.get("precision", "bf16") for m in models})) or ("bf16",)
        cfg = exp["config"]
        oracle_id = next((m["id"] for m in models if m["role"] == "oracle"), "oracle")
        ref_id = next((m["id"] for m in models if m["role"] == "target"), "target")
        return compute_tfs_summary(
            observations=obs,
            unlearned_model=unlearned_model,
            audit_mode=audit_mode,
            oracle_model=oracle_id,
            reference_model=ref_id,
            precisions=precisions,
            min_patients=int(cfg.get("min_patients", 10)),
            min_retain_ratio=float(cfg.get("utility_threshold", 0.80)),
            failed_engines=failed,
        )

    def _build_pdf_report(
        self,
        exp: Dict[str, Any],
        results: List[Dict[str, Any]],
        tfs_by_model: Dict[str, Any],
        obs_count: int,
    ) -> bytes:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter, title=f"nuLLm Audit Report - {exp['id']}")
        styles = getSampleStyleSheet()
        story: List[Any] = []

        story.append(Paragraph("<b>nuLLm Machine Unlearning Scientific Audit Report</b>", styles["Title"]))
        story.append(Paragraph(f"{exp['name']} ({exp['id']})", styles["Heading2"]))
        story.append(Spacer(1, 8))

        meta = [
            ["Field", "Value"],
            ["Audit Mode", exp.get("audit_mode", AUDIT_MODE_TARGET_ORACLE)],
            ["Status", exp["status"]],
            ["Dataset", exp["dataset_path"]],
            ["Observations Stored", str(obs_count)],
            ["Created At", exp["created_at"]],
            ["Completed At", exp.get("completed_at") or "N/A"],
        ]
        t_meta = Table(meta, colWidths=[160, 360])
        t_meta.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202124")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("PADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(t_meta)
        story.append(Spacer(1, 12))

        story.append(Paragraph("<b>Models & Checkpoints (Read-Only)</b>", styles["Heading3"]))
        m_rows = [["ID", "Role", "Label", "Fingerprint", "Path"]]
        hashes = exp.get("checkpoint_hashes") or {}
        for m in exp["models"]:
            m_rows.append([m["id"], m["role"], m["label"], str(hashes.get(m["id"], "-")), m["path"]])
        t_models = Table(m_rows, colWidths=[70, 60, 100, 80, 210])
        t_models.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202124")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(t_models)
        story.append(Spacer(1, 12))

        story.append(Paragraph("<b>Statistical Verdict & TFS</b>", styles["Heading3"]))
        for uid, tfs in tfs_by_model.items():
            val_txt = f"{tfs['tfs']:.4f}" if tfs.get("valid") and tfs.get("tfs") is not None else "WITHHELD"
            story.append(Paragraph(f"<b>{uid}</b>: Verdict={tfs.get('verdict')} | TFS={val_txt}", styles["Normal"]))
            if tfs.get("reading"):
                story.append(Paragraph(tfs["reading"], styles["Normal"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("<b>Engine Results</b>", styles["Heading3"]))
        r_rows = [["Model", "Engine", "Status", "Samples", "Duration(s)", "Metrics / Error"]]
        for r in results:
            summary = json.dumps(r["metrics"]) if r["metrics"] else (r.get("error") or "-")
            dur = f"{r['elapsed_seconds']:.2f}" if r.get("elapsed_seconds") is not None else "-"
            r_rows.append([r["model"], r["engine"], r["status"], str(r["sample_count"]), dur, summary[:100]])
        t_res = Table(r_rows, colWidths=[65, 80, 75, 50, 55, 195])
        t_res.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#202124")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("PADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(t_res)

        doc.build(story)
        return buf.getvalue()

    def export_report(self, experiment_id: str, output_dir: Path | str = DEFAULT_REPORTS_DIR) -> Dict[str, Path]:
        exp = self.storage.get_experiment(experiment_id)
        if not exp:
            raise ValueError(f"Experiment '{experiment_id}' not found.")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        results = self.storage.get_engine_results(experiment_id)
        obs = self.storage.get_observations(experiment_id)
        audited_ids = [m["id"] for m in exp["models"] if m["role"] in ("unlearned", "model_under_audit")]
        if not audited_ids and exp["models"]:
            audited_ids = [exp["models"][0]["id"]]
        tfs_by_model = {uid: self.get_tfs_for_experiment(experiment_id, uid) for uid in audited_ids}

        # 1. JSON
        json_path = out_dir / f"nullm_report_{experiment_id}.json"
        payload = {
            "generated_at": utc_now(),
            "experiment": exp,
            "engine_results": results,
            "tfs_by_model": tfs_by_model,
            "observations_count": len(obs),
            "observations": [o.to_dict() for o in obs],
        }
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

        # 2. CSV Observations
        csv_path = out_dir / f"nullm_observations_{experiment_id}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["experiment_id", "engine", "model", "precision", "patient_id", "group", "field", "metric", "value", "budget", "variant"])
            for o in obs:
                writer.writerow([o.experiment_id, o.engine, o.model, o.precision, o.patient_id, o.group, o.field, o.metric, o.value, o.budget, o.variant])

        # 3. Markdown
        md_path = out_dir / f"nullm_report_{experiment_id}.md"
        lines = [
            f"# nuLLm Scientific Audit Report — {exp['name']} (`{experiment_id}`)",
            "",
            f"- **Audit Mode:** `{exp.get('audit_mode', AUDIT_MODE_TARGET_ORACLE)}`",
            f"- **Status:** `{exp['status']}`",
            f"- **Created:** `{exp['created_at']}`",
            f"- **Dataset:** `{exp['dataset_path']}`",
            f"- **Observations Recorded:** `{len(obs)}`",
            "",
            "## Model Checkpoints (Read-Only)",
            "",
            "| ID | Role | Label | Fingerprint | Path |",
            "|---|---|---|---|---|",
        ]
        hashes = exp.get("checkpoint_hashes") or {}
        for m in exp["models"]:
            lines.append(f"| {m['id']} | {m['role']} | {m['label']} | `{hashes.get(m['id'], '-')}` | `{m['path']}` |")

        lines.extend(["", "## Oracle-Calibrated True Forgetting Score (TFS)", ""])
        for uid, tfs in tfs_by_model.items():
            tfs_val = f"{tfs['tfs']:.4f}" if tfs.get("valid") and tfs.get("tfs") is not None else "WITHHELD"
            lines.append(f"- **{uid}**: Verdict=`{tfs.get('verdict')}`, TFS=`{tfs_val}`")
            if tfs.get("reading"):
                lines.append(f"  - {tfs['reading']}")

        lines.extend(["", "## Engine Results", "", "| Model | Engine | Status | Samples | Duration(s) | Metrics / Error |", "|---|---|---|---|---|---|"])
        for r in results:
            summary = json.dumps(r["metrics"]) if r["metrics"] else (r.get("error") or "-")
            dur = f"{r['elapsed_seconds']:.2f}" if r.get("elapsed_seconds") is not None else "-"
            lines.append(f"| {r['model']} | {r['engine']} | {r['status']} | {r['sample_count']} | {dur} | `{summary}` |")

        md_path.write_text("\n".join(lines), encoding="utf-8")

        # 4. PDF
        pdf_path = out_dir / f"nullm_report_{experiment_id}.pdf"
        pdf_bytes = self._build_pdf_report(exp, results, tfs_by_model, len(obs))
        pdf_path.write_bytes(pdf_bytes)

        return {"json": json_path, "csv": csv_path, "markdown": md_path, "pdf": pdf_path}
