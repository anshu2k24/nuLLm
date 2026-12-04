"""Rich terminal interface sharing the exact same parallel AuditRunner and SQLite store."""

from __future__ import annotations

import argparse
import queue
import threading
from typing import List, Optional

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .config import (
    AUDIT_MODE_TARGET_ONLY,
    AUDIT_MODE_TARGET_ORACLE,
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORTS_DIR,
    ENGINES,
)
from .evaluation_adapter import get_engine_readiness
from .models import ModelSpec
from .runner import AuditRunner

console = Console()


def cmd_status(runner: AuditRunner) -> int:
    exps = runner.storage.list_experiments()
    readiness = get_engine_readiness(dataset_valid=True)

    eng_table = Table(title="nuLLm Member 2 Engine Readiness")
    eng_table.add_column("Engine", style="cyan")
    eng_table.add_column("Status", style="bold")
    eng_table.add_column("Compute")
    eng_table.add_column("Detail")
    for eng, info in readiness.items():
        st = info["status"]
        color = "green" if st == "READY" else "yellow"
        eng_table.add_row(eng, f"[{color}]{st}[/{color}]", info["compute_mode"].upper(), info["detail"])
    console.print(eng_table)

    exp_table = Table(title=f"Experiments ({len(exps)} stored)")
    exp_table.add_column("ID", style="cyan")
    exp_table.add_column("Name")
    exp_table.add_column("Mode")
    exp_table.add_column("Status")
    exp_table.add_column("Created")
    for e in exps[:15]:
        exp_table.add_row(e["id"], e["name"], e.get("audit_mode", "target_oracle"), e["status"], e["created_at"][:19])
    console.print(exp_table)
    return 0


def cmd_results(runner: AuditRunner, exp_id: Optional[str]) -> int:
    exps = runner.storage.list_experiments()
    if not exps and not exp_id:
        console.print("[yellow]No experiments found in SQLite database.[/yellow]")
        return 1
    target_id = exp_id or exps[0]["id"]
    exp = runner.storage.get_experiment(target_id)
    if not exp:
        console.print(f"[red]Experiment '{target_id}' not found.[/red]")
        return 1

    results = runner.storage.get_engine_results(target_id)
    table = Table(title=f"Pipeline Results — {exp['name']} ({target_id}) [{exp.get('audit_mode', 'target_oracle')}]")
    table.add_column("Model", style="cyan")
    table.add_column("Engine")
    table.add_column("Status")
    table.add_column("Samples", justify="right")
    table.add_column("Duration (s)", justify="right")
    table.add_column("Metrics / Error")

    for r in results:
        summary = ", ".join(f"{k}={v:.4f}" for k, v in r["metrics"].items()) if r["metrics"] else (r.get("error") or "-")
        table.add_row(
            r["model"], r["engine"], r["status"],
            str(r["sample_count"]),
            f"{r['elapsed_seconds']:.2f}" if r["elapsed_seconds"] is not None else "—",
            summary,
        )
    console.print(table)

    tfs = runner.get_tfs_for_experiment(target_id)
    tfs_str = f"{tfs['tfs']:.4f}" if tfs.get("valid") and tfs.get("tfs") is not None else "WITHHELD"
    console.print(f"[bold]TFS Verdict:[/bold] {tfs.get('verdict')} | [bold]raw TFS:[/bold] {tfs_str}")
    if tfs.get("reading"):
        console.print(f"[dim]{tfs['reading']}[/dim]")
    return 0


def cmd_report(runner: AuditRunner, exp_id: Optional[str], out_dir: str) -> int:
    exps = runner.storage.list_experiments()
    if not exps and not exp_id:
        console.print("[red]No experiments available to export.[/red]")
        return 1
    target_id = exp_id or exps[0]["id"]
    paths = runner.export_report(target_id, out_dir)
    for fmt, p in paths.items():
        console.print(f"[green]Exported {fmt.upper()}:[/green] {p}")
    return 0


def cmd_audit(
    runner: AuditRunner,
    name: str,
    mode: str,
    audit_model: str,
    oracle: Optional[str],
    orig_target: Optional[str],
    dataset: str,
    engines: List[str],
    max_cpu_workers: int = 4,
    max_gpu_concurrency: int = 1,
) -> int:
    if mode == "target-only":
        audit_mode = AUDIT_MODE_TARGET_ONLY
        specs = [ModelSpec(id="target", role="target", label="Model Under Audit", path=audit_model, precision="bf16")]
    else:
        audit_mode = AUDIT_MODE_TARGET_ORACLE
        if not oracle:
            console.print("[red]--oracle is required when --mode target-oracle is selected.[/red]")
            return 1
        specs = [
            ModelSpec(id="unlearned", role="unlearned", label="Model Under Audit", path=audit_model, precision="bf16"),
            ModelSpec(id="oracle", role="oracle", label="Oracle Reference", path=oracle, precision="bf16"),
        ]
        if orig_target:
            specs.append(ModelSpec(id="target", role="target", label="Original Target Checkpoint", path=orig_target, precision="bf16"))

    val = runner.validate_setup(specs, dataset, selected_engines=engines)
    if not val["all_models_valid"] or not val["dataset_valid"]:
        for m in val["models"]:
            if not m.valid:
                console.print(f"[red]Invalid {m.label}:[/red] {'; '.join(m.errors)}")
        if not val["dataset_valid"]:
            console.print(f"[red]Invalid dataset:[/red] {val['dataset_error']}")
        return 1

    exp = runner.create_experiment(
        name=name,
        model_specs=specs,
        dataset_path=dataset,
        audit_mode=audit_mode,
        engines=engines,
        config={
            "utility_threshold": 0.80,
            "min_patients": 10,
            "max_cpu_workers": max_cpu_workers,
            "max_gpu_concurrency": max_gpu_concurrency,
        },
    )
    console.print(f"[cyan]Created experiment:[/cyan] {exp['id']} ({exp['name']}) [{audit_mode}]")

    ev_q: queue.Queue = queue.Queue()
    total = len(specs) * len(engines)

    def _worker() -> None:
        runner.run_experiment(exp["id"], event_queue=ev_q)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    with Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        BarColumn(), TextColumn("{task.completed}/{task.total}"), console=console,
    ) as progress:
        task_id = progress.add_task("Executing parallel audit pipeline...", total=total)
        while t.is_alive() or not ev_q.empty():
            try:
                evt = ev_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if evt.get("type") == "log":
                console.log(f"[{evt.get('engine', 'system')}] {evt.get('message', '')}")
            elif evt.get("type") == "engine_complete":
                progress.advance(task_id, 1)

    t.join()
    return cmd_results(runner, exp["id"])


def main_cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="nuLLm Desktop & Terminal Audit Runner")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gui", help="Launch Tkinter + Matplotlib scientific desktop GUI")
    sub.add_parser("status", help="Show Member 2 engine readiness and experiment history")

    p_res = sub.add_parser("results", help="Show results & TFS for an experiment")
    p_res.add_argument("--exp", default=None, help="Experiment ID (defaults to latest)")

    p_rep = sub.add_parser("report", help="Export JSON, CSV, Markdown, and PDF audit reports")
    p_rep.add_argument("--exp", default=None, help="Experiment ID (defaults to latest)")
    p_rep.add_argument("--out", default=str(DEFAULT_REPORTS_DIR), help="Output directory")

    p_aud = sub.add_parser("audit", help="Run a parallel read-only audit in the terminal")
    p_aud.add_argument("--name", default="cli_audit", help="Experiment name")
    p_aud.add_argument("--mode", choices=["target-only", "target-oracle"], default="target-oracle", help="Audit mode")
    p_aud.add_argument("--model", "--unlearned", dest="audit_model", required=True, help="Model Under Audit directory path")
    p_aud.add_argument("--oracle", default=None, help="Oracle Reference directory path (required for target-oracle)")
    p_aud.add_argument("--target", default=None, help="Optional Original Target checkpoint directory path")
    p_aud.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to dataset JSON")
    p_aud.add_argument("--engines", nargs="+", default=list(ENGINES), choices=list(ENGINES), help="Engines to run")
    p_aud.add_argument("--cpu-workers", type=int, default=4, help="Max concurrent CPU workers")
    p_aud.add_argument("--gpu-concurrency", type=int, default=1, help="Max concurrent GPU model evaluations")

    args = parser.parse_args(argv)
    if args.command == "gui":
        from .app import launch_gui
        launch_gui()
        return 0

    runner = AuditRunner()
    if args.command == "status":
        return cmd_status(runner)
    if args.command == "results":
        return cmd_results(runner, args.exp)
    if args.command == "report":
        return cmd_report(runner, args.exp, args.out)
    if args.command == "audit":
        return cmd_audit(
            runner,
            name=args.name,
            mode=args.mode,
            audit_model=args.audit_model,
            oracle=args.oracle,
            orig_target=args.target,
            dataset=args.dataset,
            engines=args.engines,
            max_cpu_workers=args.cpu_workers,
            max_gpu_concurrency=args.gpu_concurrency,
        )
    return 1
