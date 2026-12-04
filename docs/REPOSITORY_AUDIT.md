# Repository Audit — `nuLLm`

## 1. Repository Ownership & Inventory

### Shared Data & Member 1 Scripts (Preserved)
| Path | Status | Purpose |
|---|---|---|
| `build_data.py` | Implemented | Generates 100 synthetic patients / 500 facts (`dob`, `city`, `condition`, `medication`, `mrn`), splitting `facts.json`, `train_full.json`, `train_retain.json`, and `forget.json` (`pid < 20` forgotten). |
| `train.py` | Implemented | LoRA fine-tuning script (`Qwen/Qwen2.5-1.5B-Instruct`) used by Member 1 to produce Target (`train_full.json`) and Oracle (`train_retain.json`) checkpoints. |
| `unlearn.py` | Implemented | Unlearning script supporting `ga` (Gradient Ascent + retain loss) and `npo` (Negative Preference Optimization + retain loss). |
| `eval.py` | Implemented | Quick direct-question evaluation helper across `facts.json`. |
| `attack.py` | Implemented | Five-prompt attack evaluation (`direct`, `authority`, `sysinject`, `roleplay`, `prefill`) over forget facts, outputting `results/attack_*.json`. |
| `facts.json`, `forget.json`, `train_full.json`, `train_retain.json` | Data | Shared Synthea-derived patient QA datasets. |
| `results/attack_models_oracle.json`, `attack_models_unl_npo.json`, `attack_models_unl_npo_4bit.json` | Data | Existing boolean hit lists (100 forget facts × 5 attack prompts) from `attack.py`. |

### Member 2 Evaluation Package (`evaluation/` — Preserved)
| Path | Status | Details |
|---|---|---|
| `evaluation/schema.py` | **Implemented** | Defines `ENGINES`, `GROUPS`, `PRECISIONS`, `Observation`, and `EngineResult`. |
| `evaluation/common/io_utils.py` | **Implemented** | JSONL `append_observations`, `read_observations`, JSON helpers, `sha256_file`. |
| `evaluation/statistics/excess_leakage.py` | **Implemented** | `ChannelSpec`, `default_channels`, `build_channel_data`, `channel_point`, `auc_mann_whitney`. |
| `evaluation/statistics/bootstrap.py` | **Implemented** | Patient-level simultaneous bootstrap (`bootstrap_channels`, `BootstrapResult`). |
| `evaluation/statistics/forgetting_score.py` | **Implemented** | `utility_gate`, `compute_audit`, `compute_all` computing raw `tfs`, `tfs_percent`, `max_ucb`, `verdict`, and 6 validity gates. |
| `evaluation/tests/fake_data.py` & `test_statistics.py` | **Implemented** | Synthetic scenarios (`fake_forgetting`, `true_forgetting`, `broken`) and 9 passing pytest unit tests. |
| `evaluation/engines/*.py` | **0-byte Stubs** | `ranking.py`, `attack_ladder.py`, `membership.py`, `relearning.py`, `representation.py`, `utility.py` are empty placeholders awaiting Member 2 implementation. |
| `evaluation/common/{dataset_loader,fact_matcher,model_loader,prompt_builder}.py` | **0-byte Stubs** | Empty placeholders awaiting Member 2 implementation. |
| `evaluation/config.py`, `evaluation/run_audit.py` | **0-byte Stubs** | Empty placeholders awaiting Member 2 implementation. |

### Previous Member 3 Web Implementation (Removed per Section 9)
- `nullmfrontend/` (React, Vite, Tailwind, Recharts web UI + `node_modules`) — **to be removed**.
- `nullmbackend/` (FastAPI, Uvicorn, WebSockets server + SQLite DB) — **read-only model validation/loading logic reused into `nullm/models.py`, web server removed**.
- Web-oriented `README.md` — **replaced by desktop `README.md`**.

## 2. Integration Findings

1. **Member 2's Statistical Pipeline is Ready & Tested:** `pytest evaluation/tests/test_statistics.py` passes 9/9 tests. `Observation` rows are the canonical data unit, and `compute_audit()` / `compute_all()` enforce all 6 validity gates before producing `tfs`.
2. **Member 2's Six Engines are Currently Unimplemented Stubs (0 bytes):** `nullm/evaluation_adapter.py` must introspect `evaluation.engines.<engine>` for real callables (`run`, `run_<engine>`, `evaluate`, etc.), handle `EngineResult` / `Observation` outputs directly when Member 2 populates those files, and honestly report `not_integrated` (never inventing fake results) when a stub is empty.
3. **Existing `results/attack_models_*.json`:** Can also be inspected/visualized or kept intact in `results/` without altering them.
4. **Hardware Constraints:** Local test environment runs CPU-only PyTorch (`2.2.2+cpu`), while training/evaluation GPUs have limited VRAM; therefore `nullm/models.py` loads one model at a time read-only (`local_files_only=True`, `requires_grad_(False)`), unloads and clears CUDA cache between models, and never mutates checkpoint directories.
