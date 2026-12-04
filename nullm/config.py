"""Central configuration, audit modes, scientific palette, and defaults for nuLLm."""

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

# Dark desktop & Matplotlib scientific palette (matching reference design)
WINDOW_BG = "#202124"
PANEL_BG = "#28292d"
CARD_BG = "#222429"
INPUT_BG = "#18191c"
BORDER_COLOR = "#3c4043"

CANVAS_BG = "#050505"
AXES_BG = "#050505"
TEXT_COLOR = "#EAEAEA"
MUTED_TEXT = "#9AA0A6"
GRID_COLOR = "#555555"

STATUS_COLORS: Dict[str, str] = {
    "queued": "#9AA0A6",
    "initializing": "#4D9DE0",
    "running": "#00D4C8",
    "completed": "#22C55E",
    "failed": "#EF4444",
    "cancelled": "#F59E0B",
    "skipped": "#6B7280",
    "blocked_by_dependency": "#A855F7",
    "not_integrated": "#F59E0B",
}

THEMES: Dict[str, Dict[str, str]] = {
    "Scientific Dark": {
        "window_bg": "#202124",
        "panel_bg": "#28292d",
        "canvas_bg": "#050505",
        "axes_bg": "#050505",
        "text": "#EAEAEA",
        "grid": "#555555",
    },
    "Obsidian High-Contrast": {
        "window_bg": "#16171a",
        "panel_bg": "#1e2024",
        "canvas_bg": "#000000",
        "axes_bg": "#000000",
        "text": "#F5F5F5",
        "grid": "#444444",
    },
    "Slate Lab": {
        "window_bg": "#24272c",
        "panel_bg": "#2c3036",
        "canvas_bg": "#0b0d10",
        "axes_bg": "#0b0d10",
        "text": "#EAEAEA",
        "grid": "#555555",
    },
}

MODEL_COLORS: Dict[str, str] = {
    "target": "#9AA0A6",          # neutral grey
    "oracle": "#4D9DE0",          # blue
    "unlearned": "#00D4C8",       # teal / cyan
    "model_under_audit": "#00D4C8",
    "unlearned_npo": "#9B6BFF",   # violet
    "npo": "#9B6BFF",
    "unlearned_ga": "#F59E0B",    # orange
    "ga": "#F59E0B",
    "control": "#E5E7EB",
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

# Default compute profile per engine (overridable by Member 2 module attribute COMPUTE_MODE)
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
