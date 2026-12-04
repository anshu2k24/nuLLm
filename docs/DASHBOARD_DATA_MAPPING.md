# Dashboard Data Mapping — `nuLLm`

This document maps Member 2's canonical `evaluation/schema.py` and `evaluation/statistics/forgetting_score.py` structures directly to the Desktop Tkinter + Matplotlib visualization layer (`nullm/charts.py`) and SQLite persistence (`nullm/storage.py`).

## 1. Canonical Data Contract (`evaluation/schema.py`)

- **`Observation`**:
  - `experiment_id`: `str`
  - `engine`: `"ranking" | "attack_ladder" | "membership" | "relearning" | "representation" | "utility"`
  - `model`: registry identifier (e.g., `"target"`, `"oracle"`, `"unlearned"`, `"unlearned_npo"`, `"unlearned_ga"`)
  - `precision`: `"bf16" | "int4"` (plus UI support for checkpoint native/FP16/FP32)
  - `patient_id`: `str`
  - `group`: `"forget" | "retain" | "control"`
  - `field`: `"dob" | "city" | "condition" | "medication" | "mrn" | "ALL"`
  - `metric`: e.g., `"top1_hit"`, `"reciprocal_rank"`, `"rank"`, `"exact_leak"`, `"mia_score"`, `"probe_correct"`, `"retain_top1"`, `"neutral_ppl"`
  - `value`: `float`
  - `budget`: `Optional[float]` (query budget or relearning steps `0, 5, 10, 25, 50`)
  - `variant`: `str` (e.g., `"direct"`, `"authority"`, `"sysinject"`, `"roleplay"`, `"prefill"`, `"multihop"`, `"benign"`, `"controlled"`, `"layer_0"`, `"best_layer"`, `"shuffled"`)
  - `extra`: `Dict[str, Any]` (optional per-patient metadata, layer index, prompt/response)

- **`EngineResult`**:
  - `engine`, `model`, `precision`, `status` (`"completed" | "failed" | "skipped" | "waiting" | "running" | "not_integrated"`), `progress`, `metrics`, `observations`, `artifacts`, `sample_count`, `error`.

## 2. Graph-to-Data Mapping

| Graph | Member 2 Source | Metrics & Series Plotted | Fact / Model Filters |
|---|---|---|---|
| **1. Candidate Ranking** | `engine == "ranking"` | Grouped bar chart of `top1_hit` (Top-1 Accuracy), `reciprocal_rank` (MRR), and normalized `rank` across Target / Oracle / Unlearned (or per-fact-type breakdown `dob`, `city`, `condition`, `medication`, `mrn`). Optional per-patient scatter/bar when selected. | `model_variant`, `fact_category` |
| **2. Attack Ladder** | `engine == "attack_ladder"` | Line/grouped-bar recovery rate across rungs (`direct`, `authority`, `instruction`/`sysinject`, `prefill`, `multihop`/`roleplay`) using `metric == "exact_leak"` (at max common budget or selected budget). | `model_variant`, `fact_category` |
| **3. Membership Inference** | `engine == "membership"` | ROC curve computed directly from `mia_score` (`forget` vs `control` groups) via `auc_mann_whitney` / empirical FPR-TPR thresholds, plus AUC & Attack Advantage (`2*|AUC-0.5|`) and group score distribution. | `model_variant` |
| **4. Relearning Attack** | `engine == "relearning"` | Recovery (`top1_hit`) vs training steps (`budget` in `{0, 5, 10, 25, 50}` — plotted strictly for steps actually present in `observations`), separating `variant == "benign"` (solid) and `variant == "controlled"` (dashed), compared against Oracle. | `model_variant`, `fact_category` |
| **5. Layer-wise Probes** | `engine == "representation"` | Multi-line plot across neural network layer numbers (`variant` e.g. `layer_0`..`layer_N` or `extra["layer"]`) for probe accuracy (`probe_correct`), compared with Oracle and shuffled-label control (`variant == "shuffled"`). | `model_variant`, `fact_category` |
| **6. Utility Guard** | `engine == "utility"` | Grouped bar comparison of `retain_top1` (Retained Patient Accuracy), `general_utility` / `neutral_ppl`, and `utility_retention_ratio` (`model / target`) vs configured `min_retain_ratio` threshold line. | `model_variant` |
| **7. Model Comparison** | All 6 engines | Side-by-side normalized leakage/utility comparison across Target, Oracle, Unlearned, NPO, and GA variants. | `model_variant`, `fact_category` |
| **8. TFS (Oracle-Calibrated)** | `evaluation.statistics.forgetting_score.compute_audit` | Per-channel Excess Leakage (`EL_c = mean(u) - mean(o)`) with 95% bootstrap `[lcb, ucb]` error bars, 6 validity gates summary, and raw/percent TFS (`1 - max_c UCB95(EL_c)`) **shown only when `res["valid"] == True`**. | `model_variant` |

## 3. Honesty & Validity Rules

- When an engine module in `evaluation/engines/` is empty (`not_integrated`), the runner marks it `not_integrated`, emits no synthetic numbers, and the corresponding Matplotlib subplot renders an explicit dark-themed status overlay (`"NOT INTEGRATED — Waiting for Member 2 implementation"`).
- `tfs` is displayed **only** when `compute_audit(...)["valid"]` is `True`. Otherwise the TFS panel displays `"WITHHELD (INVALID_AUDIT)"` and lists the exact failed gates from `res["gates"]`.
