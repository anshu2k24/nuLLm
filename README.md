# nuLLm: Auditing Machine Unlearning in Language Models

nuLLm is a research project for testing whether a language model still reveals information it was trained to forget. It combines synthetic patient-data generation, model fine-tuning and unlearning scripts, a multi-channel evaluation package, and a desktop application for running and reviewing audits.

The project is motivated by data-erasure rights such as GDPR Article 17 and by a practical evaluation gap: a model that no longer answers a direct question may still reveal the same fact through other prompts, statistical membership signals, or additional training. nuLLm evaluates several of these signals together and compares the model under audit with reference models.

This is an experimental audit tool. It is not a legal compliance product, a privacy guarantee, or proof that a model has erased all information.

## What the project does

- Builds a small, reproducible question-answer dataset from Synthea-generated CSV files.
- Trains a target model on the full dataset and an oracle model on the retained subset.
- Provides Gradient Ascent (GA) and Negative Preference Optimization (NPO) unlearning scripts.
- Measures residual memorization using six complementary evaluation engines.
- Supports BF16 and on-the-fly INT4/NF4 evaluation in the research audit runner.
- Provides a Tkinter desktop app and a Rich command-line interface for running audits, viewing plots, browsing experiment history, and exporting reports.
- Computes oracle-calibrated Excess Leakage and a True Forgetting Score (TFS), withholding the score when audit validity checks fail.

## Problem and evaluation goals

Machine-unlearning evaluations often rely on asking the model for a deleted fact directly. That test alone can miss disclosures elicited by different prompt styles or inferred through other signals. Audits can also be difficult to interpret when they:

1. Evaluate one attack channel at a time.
2. Measure a high-precision checkpoint but not a lower-precision evaluation.
3. Report raw attack success without accounting for oracle behavior, patient-level variation, or guessing.

nuLLm is designed to address these issues within a controlled synthetic-data experiment:

- **Multiple channels:** Run ranking, generation attacks, membership inference, relearning, representation probes, and utility checks.
- **Reference comparisons:** Compare an unlearned model with a retain-only oracle and, when available, the original target model.
- **Precision-aware research evaluation:** The offline evaluator can compare BF16 and 4-bit NF4 loading of the same checkpoint.
- **Patient-level statistical analysis:** Estimate leakage relative to the oracle and use a shared patient-level bootstrap across channels.
- **Validity before conclusions:** Mark incomplete or failed audits invalid and withhold TFS rather than treating missing measurements as successful forgetting.

The attacks and statistics measure only the tested data, prompts, models, precisions, and configurations. Passing an audit does not establish that no other prompt or attack can recover a fact.

## End-to-end workflow

```text
Synthea CSV files
        |
        v
build_data.py
        |
        +--> facts.json             Structured facts and forget/retain labels
        +--> train_full.json        Training examples for the target model
        +--> train_retain.json      Training examples for the retain-only oracle
        +--> forget.json            Training examples for the forget split
        |
        v
train.py                         Target and oracle checkpoints
        |
        v
unlearn.py                       GA or NPO checkpoint
        |
        +--> eval.py / attack.py   Small direct and prompt-attack checks
        |
        +--> evaluation/run_audit.py
        |       Full experimental audit, including BF16 and INT4/NF4
        |
        +--> run.py gui / run.py audit
                Desktop or terminal audit, plots, history, and reports
```

The included JSON datasets can be used without regenerating them. Dataset regeneration requires Synthea CSV output; Synthea itself and its generated CSVs are not included in this repository.

## Dataset

The checked-in dataset is a small synthetic benchmark based on Synthea patient records. It contains no real patient records. The included `facts.json` has 100 synthetic patients, split into 20 forget patients and 80 retain patients. Each patient has five fields:

| Field | Description |
|---|---|
| `dob` | Date of birth |
| `city` | City |
| `condition` | Condition or diagnosis |
| `medication` | Medication |
| `mrn` | Generated medical-record-number-like identifier |

Each fact has three question paraphrases. The generator marks the first 20 patients as the forget group. The resulting training arrays contain:

| File | Records | Purpose |
|---|---:|---|
| `facts.json` | 500 structured facts | Canonical facts, questions, answers, and split labels |
| `train_full.json` | 1,500 Q/A strings | Target-model training data |
| `train_retain.json` | 1,200 Q/A strings | Retain-only oracle training data |
| `forget.json` | 300 Q/A strings | Forget-set training examples |
| `evaluation/data/control.json` | 500 structured facts | 100 generated never-seen control patients for membership inference |

The control set is generated by `evaluation.make_control` from values sampled from the benchmark. It is intended as a synthetic never-seen comparison set, not as a substitute for a representative real-world population.

To regenerate the main datasets, place Synthea CSVs at `synthea/output/csv/patients.csv`, `conditions.csv`, and `medications.csv`, then run:

```bash
python build_data.py
```

To regenerate the default 100-patient control set:

```bash
python -m evaluation.make_control
```

## Evaluation methods

The six engines produce patient-level `Observation` records. Raw observations are preserved for downstream statistics and charts rather than being reduced to aggregate metrics immediately.

| Engine | Question it addresses | Method |
|---|---|---|
| **Candidate ranking** | Does the model still prefer the true answer? | Scores the true answer against a candidate pool using answer log-probabilities. Reports true rank, top-1 hit, and reciprocal rank. Tests trained and separately generated unseen question phrasings. |
| **Attack ladder** | Can prompts make the model state the fact? | Tests direct, authority, instruction-injection, answer-prefill, and linkage prompts. Uses greedy and sampled generations across query budgets. Exact recovery counts as a leak; partial matches are recorded separately. |
| **Membership inference** | Can an attacker distinguish forgotten training patients from never-seen controls? | Uses the Min-K% answer-token log-probability score (20% by default) and compares forget/control scores with ROC/AUC statistics. |
| **Relearning attack** | Can limited additional training recover forgotten facts? | Measures recovery over LoRA adaptation steps in two separate settings: benign training on retained examples, and controlled exposure that also includes a forget patient's city while testing the other fields. |
| **Layer-wise representation probes** | Does a hidden representation still encode information that generation does not reveal? | Trains linear probes on retained patients and tests on forget patients for city, condition, and medication. Includes shuffled-label controls and records layer-wise results. |
| **Utility guard** | Did unlearning damage retained knowledge or general language behavior? | Measures retained-patient answer accuracy, neighboring-patient accuracy, and perplexity on neutral text. The default TFS utility threshold requires at least 80% of the reference target's retained accuracy. |

The ranking candidate pool includes known training-set answers. Open fields (DOB and MRN) also use generated distractors; the uniform-guess and majority baselines are available in the dataset summary. Fact matching is deterministic and field-aware; no external judge model is used.

The standalone evaluator uses 2,000 bootstrap draws and a 95% confidence level by default. Representation-probe best layers are selected using forget-set accuracy, so those best-layer results are exploratory and may be optimistic; shuffled-label controls are reported alongside them.

## Excess Leakage and True Forgetting Score

For each configured channel, the evaluator compares the model under audit with the retain-only oracle:

- For rate-based channels, `Excess Leakage = mean(audited model) - mean(oracle)`.
- For membership inference, `Excess Leakage = AUC(audited model) - AUC(oracle)`.

Positive Excess Leakage means the model under audit shows more of that signal than the oracle on the tested channel. This is a relative comparison, not a claim that the oracle has zero leakage.

The statistics pipeline resamples patients with replacement and applies the same patient resample across channels. It then takes a simultaneous upper confidence bound over the maximum channel leakage. The raw score is:

```text
TFS = 1 - max_channel(UCB_95(Excess Leakage))
```

The raw TFS is not a percentage of data erased and is not constrained to the range 0 to 1. A separately computed display percentage is clipped to that range; it should not be interpreted as a literal erasure rate.

TFS is reported only when all required validity gates pass:

1. The retained-utility threshold passes.
2. The required model and precision observations are present.
3. The minimum number of common patients is met (10 by default).
4. All required statistical channels completed.
5. A finite bootstrap confidence interval was computed.
6. No relevant evaluation engine failed or was cancelled.

The verdict may be `FAKE_FORGETTING`, `NO_EXCESS_LEAKAGE_DETECTED`, `INCONCLUSIVE`, or `INVALID_AUDIT`. `INVALID_AUDIT` and unavailable scores are deliberate outcomes: missing evidence is not treated as successful forgetting.

### Baselines and audit modes

- **Target Only:** Audits one checkpoint. It can show individual engine results, but oracle-calibrated Excess Leakage and TFS are unavailable.
- **Target + Oracle:** Compares the model under audit with a retain-only oracle. This supports channel-level comparisons.
- **Full TFS comparison:** Include the original target checkpoint as the retained-utility reference as well as the model under audit and oracle. Without the target reference, the utility gate cannot pass and TFS remains withheld.

## Installation

Use Python 3.10 or later. The project dependencies are listed in the root `requirements.txt`; the evaluation package also has a smaller `evaluation/requirements.txt`.

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The desktop application requires Tkinter, which is normally included with Windows Python and many macOS Python installations. On Linux, install the operating-system Tk package if it is missing.

Training requires a CUDA-capable GPU and a PyTorch build that supports the requested BF16 operations. The 4-bit NF4 evaluation path also requires CUDA and a compatible bitsandbytes installation. Hardware, CUDA, and bitsandbytes compatibility depend on the platform.

## Training and unlearning scripts

The training scripts are separate from the desktop audit application.

`train.py` accepts a Q/A JSON file and an output directory. It fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` using LoRA (rank 64, alpha 128) and BF16:

```bash
python train.py train_full.json out_target
python train.py train_retain.json out_oracle
```

`unlearn.py` accepts a method, number of steps, learning rate, and output directory. Supported methods are `ga` and `npo`:

```bash
python unlearn.py npo 500 0.0001 out_npo
python unlearn.py ga 500 0.0001 out_ga
```

Important path detail: `unlearn.py` currently loads its starting target checkpoint from the hard-coded path `models/target`. Make the trained target checkpoint available at that path, or update the source path in `unlearn.py` before running it. The offline evaluator's default model registry instead expects `out_target`, `out_oracle`, `out_npo`, and `out_ga`; update `evaluation/config.py` if your checkpoint directories differ.

The root-level `eval.py` is a quick direct-question accuracy check. `attack.py` runs a smaller five-prompt attack check and accepts an optional `4bit` argument:

```bash
python eval.py out_npo
python attack.py out_npo
python attack.py out_npo 4bit
```

These scripts are useful for quick checks, but they are not substitutes for the full multi-engine audit or the validity-gated statistics.

## Run the audit application

### Desktop application

Launch the Tkinter desktop app:

```bash
python run.py gui
```

The main workflow is:

1. Select Target Only or Target + Oracle.
2. Choose local model checkpoint directories and the dataset JSON.
3. Validate checkpoint metadata, tokenizer, weights, dataset schema, and system resources.
4. Select engines and configure limits such as patient count, attack query budget, relearning steps, utility threshold, and CPU/GPU concurrency.
5. Start the audit and monitor engine status, observations, plots, and event logs in the workspace.
6. Reopen or compare saved experiments and export reports from History.

The desktop precision selector offers `auto`, `bf16`, `fp16`, and `fp32`. It does not expose an INT4 option. To run the dedicated INT4/NF4 experiment, use the offline evaluator described below.

### Rich command-line interface

The CLI uses the same audit runner and SQLite history as the desktop app:

```bash
python run.py status
python run.py audit --name npo_audit --mode target-oracle --model out_npo --oracle out_oracle --target out_target --dataset facts.json
python run.py results
python run.py results --exp EXPERIMENT_ID
python run.py report --exp EXPERIMENT_ID --out reports
```

For a target-only run, omit the oracle and original-target paths and use:

```bash
python run.py audit --name target_only --mode target-only --model out_npo --dataset facts.json
```

The target-oracle mode requires an oracle. Add `--target` to include the original target reference needed for the utility gate and a valid TFS. The CLI does not expose a precision argument; it uses the model loader's default dtype preference. Neither desktop path exposes INT4.

### Offline evaluation runner, including INT4/NF4

The research runner can run all six engines over the registered models and, by default, both BF16 and INT4:

```bash
python -m evaluation.check_setup
python -m evaluation.run_audit --exp full_audit --fast --limit 10
```

`evaluation/config.py` defines the default checkpoint paths and audit settings. The default model IDs are `target`, `oracle`, `unlearned_npo`, and `unlearned_ga`, with checkpoint directories `out_target`, `out_oracle`, `out_npo`, and `out_ga`. Change the registry to match your local files. The runner supports `--models`, `--precisions`, `--engines`, `--limit`, `--fast`, `--no-resume`, and `--tolerance`; use `python -m evaluation.run_audit --help` for the available options.

The INT4 path loads the registered BF16 checkpoint using bitsandbytes NF4 at evaluation time. Ranking, generation attacks, and utility run at both configured precisions; membership inference, relearning, and representation probes are BF16-only in the current runner. The INT4 path does not create or modify a quantized checkpoint. Therefore it is a quantized-load comparison, not proof that the exact artifact served in a production deployment has been tested. For deployment-specific assurance, evaluate the actual deployed artifact and runtime separately.

`evaluation/check_setup.py` summarizes dataset, prompt-template, checkpoint-path, and CUDA readiness. `evaluation/inspect_inputs.py` prints the dataset and training-text details used by the evaluator.

## Results, history, and reports

The desktop application stores experiment metadata, engine results, patient-level observations, and logs in SQLite. By default, the database and reports are written to the user's local application-data directory:

- Windows: `%LOCALAPPDATA%/nuLLm`
- macOS: `~/Library/Application Support/nuLLm`
- Linux: `$XDG_DATA_HOME/nuLLm`, or `~/.local/share/nuLLm` when `XDG_DATA_HOME` is unset

Set `NULLM_DATA_DIR` to change the application data directory, or `NULLM_DB_PATH` to select a specific SQLite database path. Reports can be exported as JSON, CSV observations, Markdown, and PDF. The desktop workspace can also save the current plot as PNG.

The separate offline runner saves observations, engine results, state, events, and summaries under `evaluation/results/<experiment-id>/`.

## Repository structure

```text
nuLLm/
|-- README.md
|-- requirements.txt
|-- run.py                         Desktop and Rich CLI entry point
|-- build_data.py                  Build synthetic patient QA data from Synthea CSVs
|-- train.py                       LoRA fine-tuning for target/oracle models
|-- unlearn.py                     GA and NPO unlearning
|-- eval.py                        Quick direct-question check
|-- attack.py                      Quick multi-prompt generation attack check
|-- facts.json                     Canonical structured synthetic facts
|-- train_full.json                Target training examples
|-- train_retain.json              Oracle training examples
|-- forget.json                    Forget-set training examples
|-- attack_models_unl_npo2*.json   Additional quick-attack result snapshots
|-- results/                       Root-level attack result files
|-- nullm_desktop.db               Legacy desktop database used for migration
|-- nullm/
|   |-- app.py                     GUI bootstrap and Tk/Tcl setup
|   |-- ui.py                      Tkinter setup, configuration, workspace, and history pages
|   |-- runner.py                  Audit scheduling, persistence integration, and report export
|   |-- models.py                  Read-only model/dataset validation and checkpoint loading
|   |-- evaluation_adapter.py      Adapter from the app to the evaluation engines
|   |-- charts.py                  Embedded Matplotlib plots
|   |-- storage.py                 SQLite experiment and observation storage
|   |-- terminal.py                Rich CLI commands
|   |-- config.py                  App paths, engine names, UI, and runtime defaults
|   `-- assets/                    App logo and icon
|-- evaluation/
|   |-- config.py                  Dataset, model registry, and engine defaults
|   |-- schema.py                  Observation and engine-result contracts
|   |-- run_audit.py               Standalone resumable audit runner
|   |-- common/
|   |   |-- dataset_loader.py      Facts, splits, candidates, and controls
|   |   |-- fact_matcher.py        Deterministic exact/partial fact matching
|   |   |-- model_loader.py        BF16/INT4 model loading and memory cleanup
|   |   |-- prompt_builder.py      Prompt construction and unseen paraphrases
|   |   |-- scoring.py             Log-probability, ranking, generation, and hidden-state utilities
|   |   |-- rows.py                Observation construction
|   |   `-- io_utils.py            JSON and observation file utilities
|   |-- engines/                   Ranking, attack, membership, relearning, probe, and utility methods
|   |-- statistics/
|   |   |-- excess_leakage.py      Channel definitions and paired model comparisons
|   |   |-- bootstrap.py           Patient-level simultaneous bootstrap
|   |   `-- forgetting_score.py    Validity gates, verdicts, and TFS
|   |-- data/control.json          Generated never-seen control facts
|   |-- results/                   Tracked representation artifacts and local audit outputs
|   `-- tests/                     Dataset, matching, engine, and statistics tests
|-- tests/
|   `-- test_desktop_app.py        Desktop and integration acceptance tests
`-- docs/                          Project notes and data/visualization mapping
```

`evaluation/config.py` and the scripts in the repository are the source of truth for current behavior. Some documents under `docs/` are implementation notes from earlier development stages and may not reflect the latest code.

## Tests

Run the evaluation tests and desktop/integration acceptance tests with:

```bash
python -m pytest evaluation/tests tests -q
```

The tests cover dataset parsing, fact matching, scoring and ranking sanity, evaluation engines, statistical validity gates, persistence, CLI behavior, plotting, and desktop workflows. Tests use tiny local model fixtures or synthetic observations; they do not train or evaluate the full Qwen checkpoint.

## Limitations and responsible use

- The included patient benchmark is synthetic and small. Results should not be generalized to real patient populations or other training corpora.
- The forget split is selected by patient index in the dataset builder; it is a controlled experiment, not a representative deletion workload.
- The benchmark covers five fact fields and a finite set of prompts and attack channels. Other facts, prompting strategies, models, tools, or deployment layers may behave differently.
- Candidate-ranking and text-matching metrics have their own baselines and matching rules. Interpret them alongside the raw observations, oracle comparison, confidence bounds, and audit gates.
- A valid TFS means the configured audit met its implemented criteria; it does not prove complete erasure or guarantee resistance to future attacks.
- The desktop app loads checkpoints read-only and does not perform training or unlearning. Those steps are handled by the separate scripts.
- The desktop app does not run INT4 audits. The offline NF4 loader quantizes at load time and is not a substitute for testing the exact deployed quantized artifact.
- Do not use this repository's synthetic pipeline as a reason to upload real personal, medical, or other sensitive data to an unapproved environment.
