# Implementation Report — `nuLLm` Desktop Scientific Audit Platform

## 1. Repository Inspection & Preservation
- **Preserved untouched:** Member 1 scripts (`build_data.py`, `train.py`, `unlearn.py`, `attack.py`, `eval.py`), datasets (`facts.json`, `forget.json`, `train_full.json`, `train_retain.json`), `results/attack_*.json`, and Member 2's `evaluation/` package (`schema.py`, `common/io_utils.py`, `statistics/{bootstrap,excess_leakage,forgetting_score}.py`, `tests/`).
- **Verified engine state:** Member 2's six evaluation engines (`evaluation/engines/{ranking,attack_ladder,membership,relearning,representation,utility}.py`) and `evaluation/common/*.py` are implemented and connected directly via `nullm/evaluation_adapter.py` (with per-engine package dependency checks such as `peft` for `relearning` and `sklearn` for `representation`).
- **UI styling:** Strict 2-color Black & White low-level instrument shell (`#000000` / `#FFFFFF`), compact **Audit Mode** dropdown, dark `TCombobox` + popup `Listbox` styling, and colored series reserved strictly for Matplotlib graph lines/bars.
- **Removed previous web implementation:** `nullmfrontend/` and `nullmbackend/` remain removed.

## 2. Upgraded Desktop Architecture (`nullm/` + `run.py`)
- **Audit Modes & Onboarding (`nullm/ui.py`, `nullm/config.py`):**
  - **Mode A — Target Model Only:** Evaluates a single Model Under Audit independently and explicitly marks Oracle-calibrated Excess Leakage and TFS unavailable.
  - **Mode B — Target + Oracle:** Compares Model Under Audit against Oracle Reference, with an optional Advanced toggle for the Original Target Checkpoint required by Member 2's 3-model `utility_gate` and full TFS calculation.
- **Comprehensive Read-Only Validation (`nullm/models.py`):**
  - Validates directory existence, `config.json`/`adapter_config.json`, `AutoConfig` compatibility, tokenizer availability, weight files, checkpoint fingerprint hash, `facts.json`/QA dataset schema, and CPU/RAM/GPU resources without loading weights into VRAM.
  - `Start Audit` remains disabled until all required checks pass.
- **Parallel DAG Execution & GPU Resource Manager (`nullm/runner.py`):**
  - Independent CPU-compatible engines execute concurrently via `concurrent.futures.ThreadPoolExecutor`.
  - GPU-heavy model inference obeys `GPUResourceManager(max_gpu_concurrency)` and releases VRAM cleanly between models.
  - Tracks `queued`, `initializing`, `running`, `completed`, `failed`, `cancelled`, `skipped`, `blocked_by_dependency`, and `not_integrated`; a failed engine never terminates unrelated engines.
  - Cooperative `threading.Event` cancellation halts pending tasks safely without corrupting SQLite rows.
- **Real-Time Workspace & Scientific Plots (`nullm/ui.py`, `nullm/charts.py`):**
  - Live top telemetry bar, compact 6-engine pipeline rows, `2x2` default (and `1x1`, `1x2`, `2x3`) `#050505` Matplotlib canvas reusing `Figure`/`Axes` objects, and timestamped event logs filterable by engine and severity.
- **History & Reports (`nullm/storage.py`, `nullm/runner.py`, `nullm/terminal.py`):**
  - Reopen and compare previous SQLite experiments, and export **JSON**, **CSV observations**, **Markdown**, and **PDF** reports from both GUI and Rich CLI (`python run.py gui|audit|status|results|report`).
