# nuLLm — Scientific Desktop Audit & Visualization Suite

**nuLLm** is a local Python desktop scientific auditing application (Tkinter + embedded Matplotlib + Rich CLI + SQLite) for evaluating residual information, privacy leakage, and utility degradation in machine-unlearned language models.

---

## 1. Workflow

1. **Select Audit Mode:**
   - **Mode A — Target Model Only:** Evaluate a single Model Under Audit independently (Oracle-calibrated Excess Leakage and TFS marked unavailable).
   - **Mode B — Target + Oracle:** Compare Model Under Audit against an Oracle Reference (with an optional Advanced **Original Target Checkpoint** input when running a full 3-model `utility_gate` TFS audit).
2. **Select Paths & Validate:** Browse local Hugging Face model directories and dataset JSON (`facts.json`), then click **Validate Setup** to verify config, tokenizer, weights, dataset schema, and system hardware without loading weights into VRAM.
3. **Configure Audit:** Inspect Member 2 engine readiness (`READY` / `NOT INTEGRATED`), select engines, and configure CPU worker concurrency & GPU concurrency limits.
4. **Live Audit Workspace:** Execute the parallel pipeline, watch real-time `#050505` Matplotlib visualizations (`1x1`, `1x2`, `2x2`, `2x3`), filter timestamped event logs, and stop safely at any time.
5. **History & Reports:** Reopen or compare past experiments stored in SQLite, and export **JSON**, **CSV observations**, **Markdown**, and **PDF** reports.

---

## 2. Running the Desktop Application & Rich CLI

Install dependencies:
```powershell
pip install -r requirements.txt
```

Launch the Desktop GUI:
```powershell
python run.py gui
```

Use the Rich CLI (shares the exact same `AuditRunner` and SQLite database):
```powershell
python run.py status
python run.py audit --mode target-only --model C:\path\to\model --dataset facts.json
python run.py audit --mode target-oracle --model C:\path\to\unlearned --oracle C:\path\to\oracle --target C:\path\to\target --dataset facts.json
python run.py results
python run.py report
```
