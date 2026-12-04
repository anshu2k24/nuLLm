"""Central configuration, audit modes, light monochrome UI palette, and graph series colors."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def get_local_data_dir() -> Path:
    """Return a persistent OS-native local system directory for nuLLm history and reports."""
    override = os.environ.get("NULLM_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "nuLLm"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "nuLLm"
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "nuLLm"


def get_default_db_path() -> Path:
    """Return the active persistent SQLite history DB path (honors NULLM_DB_PATH override)."""
    override = os.environ.get("NULLM_DB_PATH")
    if override:
        return Path(override).expanduser()
    return get_local_data_dir() / "nullm_history.db"


REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "nullm_logo.png"
ICON_PATH = ASSETS_DIR / "nullm_icon.png"
LOCAL_DATA_DIR = get_local_data_dir()
LEGACY_DB_PATH = REPO_ROOT / "nullm_desktop.db"
DEFAULT_DB_PATH = get_default_db_path()
DEFAULT_DATASET_PATH = REPO_ROOT / "facts.json"
DEFAULT_REPORTS_DIR = LOCAL_DATA_DIR / "reports"

# Audit modes
AUDIT_MODE_TARGET_ONLY = "target_only"
AUDIT_MODE_TARGET_ORACLE = "target_oracle"

AUDIT_MODE_LABELS: Dict[str, str] = {
    AUDIT_MODE_TARGET_ONLY: "Target Only",
    AUDIT_MODE_TARGET_ORACLE: "Target + Oracle",
}

# Clean 2-color Light Mode palette (White primary bg, Black text, soft hairline borders)
WINDOW_BG = "#FFFFFF"
PANEL_BG = "#FFFFFF"
CARD_BG = "#F8F8F9"
INPUT_BG = "#F5F5F7"
BORDER_COLOR = "#E0E0E3"
BORDER_ACTIVE = "#000000"

CANVAS_BG = "#FFFFFF"
AXES_BG = "#FFFFFF"
TEXT_COLOR = "#000000"
MUTED_TEXT = "#555555"
GRID_COLOR = "#D4D4D4"

# Monochrome UI status colors
STATUS_COLORS: Dict[str, str] = {
    "queued": "#555555",
    "initializing": "#333333",
    "running": "#000000",
    "completed": "#000000",
    "failed": "#000000",
    "cancelled": "#555555",
    "skipped": "#777777",
    "blocked_by_dependency": "#555555",
    "not_integrated": "#555555",
}

THEMES: Dict[str, Dict[str, str]] = {
    "Monochrome Light": {
        "window_bg": "#FFFFFF",
        "panel_bg": "#FFFFFF",
        "canvas_bg": "#FFFFFF",
        "axes_bg": "#FFFFFF",
        "text": "#000000",
        "grid": "#CCCCCC",
    },
    "Dark Plot (#050505)": {
        "window_bg": "#FFFFFF",
        "panel_bg": "#FFFFFF",
        "canvas_bg": "#050505",
        "axes_bg": "#050505",
        "text": "#EAEAEA",
        "grid": "#555555",
    },
}

# Colored data lines/bars permitted inside Matplotlib graphs (high-contrast on light & dark)
MODEL_COLORS: Dict[str, str] = {
    "target": "#6B7280",          # neutral grey
    "oracle": "#2563EB",          # blue
    "unlearned": "#0D9488",       # teal / cyan
    "model_under_audit": "#0D9488",
    "unlearned_npo": "#7C3AED",   # violet
    "npo": "#7C3AED",
    "unlearned_ga": "#D97706",    # orange
    "ga": "#D97706",
    "control": "#111111",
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
