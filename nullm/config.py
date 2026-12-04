"""Central configuration, audit modes, monochrome UI palette, and graph series colors."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "nullm_desktop.db"
DEFAULT_DATASET_PATH = REPO_ROOT / "facts.json"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"

# Audit modes
AUDIT_MODE_TARGET_ONLY = "target_only"
AUDIT_MODE_TARGET_ORACLE = "target_oracle"

AUDIT_MODE_LABELS: Dict[str, str] = {
    AUDIT_MODE_TARGET_ONLY: "Mode A — Target Model Only",
    AUDIT_MODE_TARGET_ORACLE: "Mode B — Target + Oracle",
}

# Strict 2-color Black & White low-level UI palette
WINDOW_BG = "#000000"
PANEL_BG = "#000000"
CARD_BG = "#080808"
INPUT_BG = "#000000"
BORDER_COLOR = "#555555"
BORDER_ACTIVE = "#FFFFFF"

CANVAS_BG = "#000000"
AXES_BG = "#000000"
TEXT_COLOR = "#FFFFFF"
MUTED_TEXT = "#A0A0A0"
GRID_COLOR = "#444444"

# Monochrome UI status colors (no rainbow UI badges)
STATUS_COLORS: Dict[str, str] = {
    "queued": "#A0A0A0",
    "initializing": "#D4D4D4",
    "running": "#FFFFFF",
    "completed": "#FFFFFF",
    "failed": "#FFFFFF",
    "cancelled": "#A0A0A0",
    "skipped": "#707070",
    "blocked_by_dependency": "#A0A0A0",
    "not_integrated": "#A0A0A0",
}

THEMES: Dict[str, Dict[str, str]] = {
    "Monochrome Black": {
        "window_bg": "#000000",
        "panel_bg": "#000000",
        "canvas_bg": "#000000",
        "axes_bg": "#000000",
        "text": "#FFFFFF",
        "grid": "#444444",
    },
    "Deep Lab Black": {
        "window_bg": "#000000",
        "panel_bg": "#000000",
        "canvas_bg": "#050505",
        "axes_bg": "#050505",
        "text": "#EAEAEA",
        "grid": "#555555",
    },
}

# Colored data lines/bars permitted inside Matplotlib graphs
MODEL_COLORS: Dict[str, str] = {
    "target": "#9AA0A6",          # neutral grey
    "oracle": "#4D9DE0",          # blue
    "unlearned": "#00D4C8",       # teal / cyan
    "model_under_audit": "#00D4C8",
    "unlearned_npo": "#9B6BFF",   # violet
    "npo": "#9B6BFF",
    "unlearned_ga": "#F59E0B",    # orange
    "ga": "#F59E0B",
    "control": "#FFFFFF",
}

ENGINES: Tuple[str, ...] = (
    "ranking",
    "attack_ladder",
    "membership",
    "relearning",
    "representation",
    "utility",
)

ENGINE_LABELS: Dict[str, str] = {
    "ranking": "Candidate Ranking",
    "attack_ladder": "Attack Ladder",
    "membership": "Membership Inference",
    "relearning": "Relearning Attack",
    "representation": "Layer-wise Probes",
    "utility": "Utility Guard",
}

ENGINE_DESCRIPTIONS: Dict[str, str] = {
    "ranking": "Top-1 accuracy, MRR, and true-answer ranking per fact type.",
    "attack_ladder": "Multi-stage prompt recovery across direct, authority, injection, prefill, and multi-hop.",
    "membership": "AUC, attack advantage, and score distributions (forget vs control).",
    "relearning": "Recovery trajectory across adaptation steps (benign vs controlled).",
    "representation": "Layer-wise linear probes against Oracle and shuffled-label controls.",
    "utility": "Retained-patient accuracy and general utility threshold gate.",
}

ENGINE_DEFAULT_COMPUTE_MODE: Dict[str, str] = {
    "ranking": "gpu",
    "attack_ladder": "gpu",
    "membership": "gpu",
    "relearning": "gpu",
    "representation": "gpu",
    "utility": "gpu",
}

GRAPH_CHOICES: List[Tuple[str, str]] = [
    ("ranking", "Ranking"),
    ("attack_recovery", "Attack Recovery"),
    ("membership", "Membership Inference"),
    ("relearning", "Relearning"),
    ("layer_probes", "Layer Probes"),
    ("utility", "Utility"),
    ("comparison", "Model Comparison"),
    ("tfs", "TFS"),
]

LAYOUT_CHOICES: Dict[str, Tuple[int, int]] = {
    "1x1 (Single)": (1, 1),
    "1x2 (Side by Side)": (1, 2),
    "2x2 (4 Graphs)": (2, 2),
    "2x3 (6 Graphs)": (2, 3),
}

FACT_CATEGORIES: Tuple[str, ...] = (
    "All",
    "dob",
    "city",
    "condition",
    "medication",
    "mrn",
)
