"""Acceptance tests A-L for the nuLLm scientific desktop audit platform."""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from evaluation.schema import ENGINES, EngineResult
from evaluation.tests.fake_data import make_fake_observations
from nullm.app import _ensure_matching_tcltk
from nullm.charts import AuditPlotter
from nullm.config import AUDIT_MODE_TARGET_ONLY, AUDIT_MODE_TARGET_ORACLE, LAYOUT_CHOICES
from nullm.evaluation_adapter import (
    get_engine_readiness,
    register_engine,
    unregister_engines,
)
from nullm.models import ModelSpec, validate_dataset_comprehensive, validate_model_directory
from nullm.runner import AuditRunner
from nullm.storage import AuditStorage
from nullm.terminal import main_cli


def _create_tiny_hf_checkpoint(folder: Path) -> dict[str, str]:
    from tokenizers import ByteLevelBPETokenizer

    folder.mkdir(parents=True, exist_ok=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        ["Q: What is the date of birth?\nA: 2018-05-20"],
        vocab_size=320,
        min_frequency=1,
        special_tokens=["<|endoftext|>"],
    )
    bpe.save_model(str(folder))
    tok = GPT2TokenizerFast(
        vocab_file=str(folder / "vocab.json"),
        merges_file=str(folder / "merges.txt"),
        eos_token="<|endoftext|>",
        bos_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    tok.save_pretrained(folder)

    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=256,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    GPT2LMHeadModel(cfg).save_pretrained(folder)

    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


def test_a_and_l_target_only_and_honest_unintegrated(tmp_path: Path, monkeypatch):
    """TEST A & TEST L: Target-only mode + Member 2 readiness detection + honest not_integrated handling."""
    unregister_engines()
    model_dir = tmp_path / "target_only"
    hashes = _create_tiny_hf_checkpoint(model_dir)
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

    runner = AuditRunner(AuditStorage(tmp_path / "a.db"))
    specs = [ModelSpec(id="target", role="target", label="Model Under Audit", path=str(model_dir), precision="bf16")]

    # Real Member 2 engine discovery: ranking & utility are READY; relearning checks peft dependency
    val_real = runner.validate_setup(specs, facts_path, selected_engines=("ranking", "utility", "relearning"))
    assert val_real["all_models_valid"] is True
    assert val_real["dataset_valid"] is True
    assert val_real["readiness"]["ranking"]["status"] == "READY"
    assert val_real["readiness"]["utility"]["status"] == "READY"
    assert val_real["readiness"]["relearning"]["status"] in ("READY", "MISSING DEPENDENCY")

    # Simulate unintegrated engine stubs -> must report not_integrated and withhold TFS
    import nullm.evaluation_adapter as ea
    monkeypatch.setattr(ea, "_discover_member2_module_and_callable", lambda _name: (None, None))

    val = runner.validate_setup(specs, facts_path, selected_engines=("ranking", "utility"))
    assert val["readiness"]["ranking"]["status"] == "NOT INTEGRATED"

    exp = runner.create_experiment(
        "target_only_unintegrated", specs, facts_path,
        audit_mode=AUDIT_MODE_TARGET_ONLY, engines=("ranking", "utility"),
    )
    final_exp = runner.run_experiment(exp["id"])
    assert final_exp["status"] == "partial"

    results = runner.storage.get_engine_results(exp["id"])
    assert all(r["status"] == "not_integrated" for r in results)

    tfs = runner.get_tfs_for_experiment(exp["id"])
    assert tfs["valid"] is False
    assert tfs["tfs"] is None
    assert tfs["verdict"] == "UNAVAILABLE_TARGET_ONLY"

    for fname, old_hash in hashes.items():
        assert hashlib.sha256((model_dir / fname).read_bytes()).hexdigest() == old_hash


def test_b_f_g_i_target_oracle_live_tfs_and_history(tmp_path: Path):
    """TEST B, F, G, I: Target+Oracle mode, withheld TFS without 3rd reference, full TFS with 3 models, live charts, reopening."""
    unregister_engines()
    try:
        unlearned_dir = tmp_path / "unlearned"
        oracle_dir = tmp_path / "oracle"
        target_dir = tmp_path / "target"
        _create_tiny_hf_checkpoint(unlearned_dir)
        _create_tiny_hf_checkpoint(oracle_dir)
        _create_tiny_hf_checkpoint(target_dir)

        fake_obs = [
            o for o in make_fake_observations(
                "fake_forgetting", n_forget=15, n_retain=30, n_control=25, unlearned_name="unlearned"
            )
            if o.precision == "bf16"
        ]

        def _make_eng(eng_name: str):
            def _run(model_bundle, model, precision, progress_callback=None, observation_callback=None, **kwargs):
                if progress_callback:
                    progress_callback(40.0, f"{eng_name} batch 1")
                subset = [o for o in fake_obs if o.engine == eng_name and o.model == model]
                if observation_callback and subset:
                    observation_callback(subset[:5])
                return EngineResult(
                    engine=eng_name, model=model, precision=precision, status="completed", progress=100,
                    metrics={"mean": float(sum(o.value for o in subset) / max(1, len(subset)))},
                    observations=subset, sample_count=len(subset),
                )
            return _run

        for eng in ENGINES:
            register_engine(eng, _make_eng(eng))

        db_path = tmp_path / "b.db"
        runner = AuditRunner(AuditStorage(db_path))
        facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

        # 1) 2-model Target+Oracle (no Original Target reference) -> TFS withheld (TEST G)
        specs_2 = [
            ModelSpec(id="unlearned", role="unlearned", label="Model Under Audit", path=str(unlearned_dir), precision="bf16"),
            ModelSpec(id="oracle", role="oracle", label="Oracle Reference", path=str(oracle_dir), precision="bf16"),
        ]
        exp_2 = runner.create_experiment("two_model_oracle", specs_2, facts_path, audit_mode=AUDIT_MODE_TARGET_ORACLE, engines=ENGINES)
        runner.run_experiment(exp_2["id"])
        tfs_2 = runner.get_tfs_for_experiment(exp_2["id"], "unlearned")
        assert tfs_2["valid"] is False
        assert tfs_2["tfs"] is None
        assert len(tfs_2["channels"]) > 0  # Channel comparisons still available

        # 2) 3-model Target+Oracle+Target -> Full TFS valid (TEST B)
        specs_3 = specs_2 + [
            ModelSpec(id="target", role="target", label="Original Target Checkpoint", path=str(target_dir), precision="bf16")
        ]
        exp_3 = runner.create_experiment("three_model_full", specs_3, facts_path, audit_mode=AUDIT_MODE_TARGET_ORACLE, engines=ENGINES)
        ev_q: queue.Queue = queue.Queue()
        final_3 = runner.run_experiment(exp_3["id"], event_queue=ev_q)
        assert final_3["status"] == "completed"

        events = []
        while not ev_q.empty():
            events.append(ev_q.get_nowait())
        assert any(e["type"] == "observation_batch" for e in events)
        assert any(e["type"] == "tfs_update" for e in events)

        tfs_3 = runner.get_tfs_for_experiment(exp_3["id"], "unlearned")
        assert tfs_3["valid"] is True
        assert tfs_3["tfs"] is not None

        # TEST F: Plot all layouts & graphs from real observations
        obs = runner.storage.get_observations(exp_3["id"])
        res = runner.storage.get_engine_results(exp_3["id"])
        plotter = AuditPlotter()
        for layout in LAYOUT_CHOICES:
            for gkey in ("ranking", "attack_recovery", "membership", "relearning", "layer_probes", "utility", "comparison", "tfs"):
                plotter.render(layout, gkey, obs, res, tfs_summary=tfs_3, audit_mode=AUDIT_MODE_TARGET_ORACLE)

        # TEST I: Reopen previous experiments & export JSON/CSV/MD/PDF
        exps = runner.storage.list_experiments()
        assert len(exps) == 2
        reopened = runner.storage.get_experiment(exp_2["id"])
        assert reopened is not None and reopened["name"] == "two_model_oracle"

        reports = runner.export_report(exp_3["id"], tmp_path / "reports")
        assert reports["json"].exists()
        assert reports["csv"].exists()
        assert reports["markdown"].exists()
        assert reports["pdf"].exists() and reports["pdf"].read_bytes().startswith(b"%PDF")
    finally:
        unregister_engines()


def test_c_d_e_parallel_cpu_gpu_limit_and_fault_isolation(tmp_path: Path):
    """TEST C, D, E: CPU engines run concurrently, GPU tasks respect concurrency limit, failed engine doesn't stop others."""
    unregister_engines()
    try:
        m_dir = tmp_path / "model"
        _create_tiny_hf_checkpoint(m_dir)
        facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

        # Two CPU engines meet at a barrier -> proves true parallel execution (TEST C)
        barrier = threading.Barrier(2, timeout=5.0)
        gpu_active = 0
        gpu_peak = 0
        lock = threading.Lock()

        def _cpu_eng_1(model, precision, **kwargs):
            barrier.wait()
            return EngineResult(engine="ranking", model=model, precision=precision, status="completed", metrics={"ok": 1.0})

        def _cpu_eng_2(model, precision, **kwargs):
            barrier.wait()
            return EngineResult(engine="utility", model=model, precision=precision, status="completed", metrics={"ok": 1.0})

        def _gpu_eng(model, precision, **kwargs):
            nonlocal gpu_active, gpu_peak
            with lock:
                gpu_active += 1
                gpu_peak = max(gpu_peak, gpu_active)
            time.sleep(0.05)
            with lock:
                gpu_active -= 1
            return EngineResult(engine="membership", model=model, precision=precision, status="completed", metrics={"ok": 1.0})

        def _failing_eng(**kwargs):
            raise RuntimeError("simulated single-engine crash")

        _cpu_eng_1.compute_mode = "cpu"
        _cpu_eng_2.compute_mode = "cpu"
        _gpu_eng.compute_mode = "gpu"
        _failing_eng.compute_mode = "cpu"

        register_engine("ranking", _cpu_eng_1)
        register_engine("utility", _cpu_eng_2)
        register_engine("membership", _gpu_eng)
        register_engine("attack_ladder", _failing_eng)

        runner = AuditRunner(AuditStorage(tmp_path / "cde.db"))
        specs = [ModelSpec(id="target", role="target", label="Target", path=str(m_dir), precision="bf16")]
        exp = runner.create_experiment(
            "parallel_test", specs, facts_path, audit_mode=AUDIT_MODE_TARGET_ONLY,
            engines=("ranking", "utility", "membership", "attack_ladder"),
            config={"max_cpu_workers": 4, "max_gpu_concurrency": 1},
        )
        final = runner.run_experiment(exp["id"])
        assert gpu_peak <= 1  # TEST D
        assert final["status"] == "partial"

        by_eng = {r["engine"]: r["status"] for r in runner.storage.get_engine_results(exp["id"])}
        assert by_eng["ranking"] == "completed"
        assert by_eng["utility"] == "completed"
        assert by_eng["membership"] == "completed"
        assert by_eng["attack_ladder"] == "failed"  # TEST E: unrelated engines finished
    finally:
        unregister_engines()


def test_h_cancellation_preserves_integrity(tmp_path: Path):
    """TEST H: Stop event cancels pending tasks without corrupting stored SQLite results."""
    unregister_engines()
    try:
        m_dir = tmp_path / "model"
        _create_tiny_hf_checkpoint(m_dir)
        facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")
        stop_evt = threading.Event()

        def _eng_first(model, precision, **kwargs):
            stop_evt.set()
            return EngineResult(engine="ranking", model=model, precision=precision, status="completed", metrics={"ok": 1.0})

        def _eng_second(model, precision, **kwargs):
            return EngineResult(engine="utility", model=model, precision=precision, status="completed", metrics={"ok": 1.0})

        register_engine("ranking", _eng_first)
        register_engine("utility", _eng_second)

        runner = AuditRunner(AuditStorage(tmp_path / "h.db"))
        specs = [ModelSpec(id="target", role="target", label="Target", path=str(m_dir), precision="bf16")]
        exp = runner.create_experiment(
            "cancel_test", specs, facts_path, audit_mode=AUDIT_MODE_TARGET_ONLY,
            engines=("ranking", "utility"), config={"max_gpu_concurrency": 1},
        )
        final = runner.run_experiment(exp["id"], stop_event=stop_evt)
        assert final["status"] == "cancelled"
        by_eng = {r["engine"]: r["status"] for r in runner.storage.get_engine_results(exp["id"])}
        assert by_eng["ranking"] == "completed"
        assert by_eng["utility"] == "cancelled"
    finally:
        unregister_engines()


def test_j_gui_workflow_and_responsiveness(tmp_path: Path):
    """TEST J: Tkinter GUI launches, switches modes, validates paths, unlocks Start Audit, switches pages & layouts."""
    _ensure_matching_tcltk()
    from nullm.ui import NuLLMDesktopApp

    m_dir = tmp_path / "model"
    _create_tiny_hf_checkpoint(m_dir)
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

    app = NuLLMDesktopApp(runner=AuditRunner(AuditStorage(tmp_path / "gui.db")))
    try:
        app.root.update()
        assert app._logo_photo is not None
        assert app._icon_photo is not None
        # Mode A -> enter valid model & dataset -> validate
        app.var_audit_mode_label.set("Target Only")
        app._on_mode_combo_selected()
        assert app.var_audit_mode.get() == AUDIT_MODE_TARGET_ONLY
        assert app.root.option_get("background", "Listbox") in ("#FFFFFF", "")
        app.var_audit_model_path.set(str(m_dir))
        app.var_dataset_path.set(facts_path)
        app._on_validate_setup()
        assert app.validated_ok is True
        assert str(app.btn_start_audit["state"]) == "normal"

        # Mode B -> enter valid Model Under Audit + Oracle Reference -> validate
        app.var_audit_mode_label.set("Target + Oracle")
        app._on_mode_combo_selected()
        assert app.var_audit_mode.get() == AUDIT_MODE_TARGET_ORACLE
        app.var_oracle_path.set(str(m_dir))
        app._on_validate_setup()
        assert app.validated_ok is True

        # Switch pages & layouts smoothly
        for page in ("config", "workspace", "history", "setup"):
            app.show_page(page)
            app.root.update()
        app.show_page("workspace")
        for layout in LAYOUT_CHOICES:
            app.var_layout.set(layout)
            app._refresh_plot()
            app.root.update()
    finally:
        app.root.destroy()


def test_k_cli_commands_and_dataset_schema(tmp_path: Path, monkeypatch):
    """TEST K: CLI status command works and dataset validator parses facts.json."""
    monkeypatch.setenv("NULLM_DB_PATH", str(tmp_path / "cli_local_test.db"))
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")
    ds = validate_dataset_comprehensive(facts_path)
    assert ds.valid is True
    assert ds.patient_count == 100
    assert ds.forget_count == 20
    assert main_cli(["status"]) == 0
    assert (tmp_path / "cli_local_test.db").exists()


def test_live_streaming_with_real_member2_ranking(tmp_path: Path):
    """Verify Member 2's unmodified run_ranking streams live observations and progress logs."""
    unregister_engines()
    m_dir = tmp_path / "model"
    _create_tiny_hf_checkpoint(m_dir)
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

    runner = AuditRunner(AuditStorage(tmp_path / "live_m2.db"))
    specs = [ModelSpec(id="target", role="target", label="Model Under Audit", path=str(m_dir), precision="bf16")]
    exp = runner.create_experiment(
        "live_m2_ranking",
        specs,
        facts_path,
        audit_mode=AUDIT_MODE_TARGET_ONLY,
        engines=("ranking",),
        config={"limit_patients": 1, "device": "cpu"},
    )
    ev_q: queue.Queue = queue.Queue()
    final_exp = runner.run_experiment(exp["id"], event_queue=ev_q)
    assert final_exp["status"] == "completed"

    events = []
    while not ev_q.empty():
        events.append(ev_q.get_nowait())

    obs_events = [e for e in events if e.get("type") == "observation_batch"]
    prog_events = [e for e in events if e.get("type") == "engine_progress"]
    log_events = [e for e in events if e.get("type") == "log"]

    assert len(obs_events) >= 1
    assert len(prog_events) >= 1
    assert any("progress:" in e.get("message", "") for e in log_events)

    obs = runner.storage.get_observations(exp["id"])
    res = runner.storage.get_engine_results(exp["id"])
    assert len(obs) > 0
    plotter = AuditPlotter()
    plotter.render("2x2 (4 Graphs)", "ranking", obs, res, audit_mode=AUDIT_MODE_TARGET_ONLY)
    # Verify running progress bar & skipped states render cleanly
    mock_res = [
        {"engine": "ranking", "model": "target", "status": "completed", "progress": 100.0},
        {"engine": "attack_ladder", "model": "target", "status": "running", "progress": 40.0},
        {"engine": "membership", "model": "target", "status": "skipped", "progress": 0.0, "error": "no control patients"},
    ]
    plotter.render(
        "2x2 (4 Graphs)", "attack_recovery", obs, mock_res,
        audit_mode=AUDIT_MODE_TARGET_ONLY, live_progress={"attack_ladder": "40% 2/5"},
    )


def test_relearning_with_torch_lora_fallback_and_isolation(tmp_path: Path):
    """Verify Relearning succeeds without `peft` (pure-PyTorch LoRA) and leaves subsequent engines clean."""
    unregister_engines()
    m_dir = tmp_path / "model"
    _create_tiny_hf_checkpoint(m_dir)
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

    runner = AuditRunner(AuditStorage(tmp_path / "relearn_m2.db"))
    specs = [ModelSpec(id="target", role="target", label="Model Under Audit", path=str(m_dir), precision="bf16")]
    exp = runner.create_experiment(
        "relearn_fallback",
        specs,
        facts_path,
        audit_mode=AUDIT_MODE_TARGET_ONLY,
        engines=("relearning", "utility"),
        config={"limit_patients": 1, "relearning_steps": 2, "device": "cpu"},
    )
    final_exp = runner.run_experiment(exp["id"])
    assert final_exp["status"] == "completed"
    res = {r["engine"]: r for r in runner.storage.get_engine_results(exp["id"])}
    assert res["relearning"]["status"] == "completed"
    assert res["utility"]["status"] == "completed"
    obs = runner.storage.get_observations(exp["id"])
    assert any(o.engine == "relearning" and o.variant == "benign" for o in obs)
    assert any(o.engine == "relearning" and o.variant == "controlled" for o in obs)


def test_incremental_live_streaming_all_engines_and_two_model_ref(tmp_path: Path):
    """Verify attack_ladder, membership, relearning, and utility emit observation_batch events mid-run and use oracle utility reference when target is omitted."""
    unregister_engines()
    m_dir = tmp_path / "model"
    _create_tiny_hf_checkpoint(m_dir)
    facts_path = str(Path(__file__).resolve().parent.parent / "facts.json")

    runner = AuditRunner(AuditStorage(tmp_path / "live_multi.db"))
    specs = [
        ModelSpec(id="unlearned", role="unlearned", label="Unlearned", path=str(m_dir), precision="bf16"),
        ModelSpec(id="oracle", role="oracle", label="Oracle", path=str(m_dir), precision="bf16"),
    ]
    exp = runner.create_experiment(
        "live_stream_multi",
        specs,
        facts_path,
        audit_mode=AUDIT_MODE_TARGET_ORACLE,
        engines=("attack_ladder", "membership", "relearning", "utility"),
        config={"limit_patients": 1, "attack_query_budget": 1, "relearning_steps": 1, "device": "cpu"},
    )
    ev_q: queue.Queue = queue.Queue()
    final_exp = runner.run_experiment(exp["id"], event_queue=ev_q)
    assert final_exp["status"] == "completed"

    events = []
    while not ev_q.empty():
        events.append(ev_q.get_nowait())

    for eng in ("attack_ladder", "membership", "relearning", "utility"):
        batches = [e for e in events if e.get("type") == "observation_batch" and e.get("engine") == eng]
        assert len(batches) >= 2, f"Expected live batches for {eng}, got {len(batches)}"

    tfs = final_exp["stats"]
    assert tfs["verdict"] == "INVALID_AUDIT"
    assert tfs["gates"]["utility_guard"]["passed"] is False
    assert tfs["gates"]["sufficient_patients"]["passed"] is False
