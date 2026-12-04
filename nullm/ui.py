"""nuLLm Desktop Scientific Audit Platform — Clean Light-Mode Monochrome UI.

Design:
- Smooth white (#FFFFFF) primary canvas with soft rounded card surfaces (#F8F8F9) and subtle hairline borders (#E0E0E3).
- Strict monochrome UI (black & white), with colored series inside Matplotlib graphs only.
- Clean typography (Segoe UI for controls, Consolas for paths/logs) with zero noisy brackets or '//' clutter.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from typing import Any, Dict, List, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .charts import AuditPlotter
from .config import (
    AUDIT_MODE_LABELS,
    AUDIT_MODE_TARGET_ONLY,
    AUDIT_MODE_TARGET_ORACLE,
    BORDER_ACTIVE,
    BORDER_COLOR,
    CARD_BG,
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORTS_DIR,
    ENGINE_DESCRIPTIONS,
    ENGINE_LABELS,
    ENGINES,
    FACT_CATEGORIES,
    GRAPH_CHOICES,
    ICON_PATH,
    INPUT_BG,
    LAYOUT_CHOICES,
    LOGO_PATH,
    MUTED_TEXT,
    PANEL_BG,
    TEXT_COLOR,
    THEMES,
    WINDOW_BG,
)
from .evaluation_adapter import get_engine_readiness
from .models import ModelSpec, get_system_resources
from .runner import AuditRunner

MODE_LABEL_TO_KEY = {v: k for k, v in AUDIT_MODE_LABELS.items()}


class RoundedCard(tk.Canvas):
    """Smooth rounded-corner container using tk.Canvas without harsh rectangular borders."""

    def __init__(
        self,
        parent: tk.Misc,
        bg_outer: str = WINDOW_BG,
        bg_inner: str = CARD_BG,
        border: str = BORDER_COLOR,
        radius: int = 12,
        pad_x: int = 14,
        pad_y: int = 10,
        expand_inner: bool = False,
    ) -> None:
        super().__init__(parent, bg=bg_outer, highlightthickness=0, bd=0)
        self.bg_inner = bg_inner
        self.border = border
        self.radius = radius
        self.pad_x = pad_x
        self.pad_y = pad_y
        self.expand_inner = expand_inner

        self.inner = tk.Frame(self, bg=bg_inner)
        self._win_id = self.create_window(pad_x, pad_y, window=self.inner, anchor="nw")
        if not expand_inner:
            self.inner.bind("<Configure>", self._sync_height)
        self.bind("<Configure>", self._redraw)

    def _sync_height(self, _evt: Any = None) -> None:
        req_h = self.inner.winfo_reqheight() + (2 * self.pad_y)
        if int(self.cget("height") or 0) != req_h:
            self.configure(height=req_h)
        self._redraw()

    def _redraw(self, _evt: Any = None) -> None:
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 10 or h < 10:
            return
        win_kw: Dict[str, Any] = {"width": max(10, w - 2 * self.pad_x)}
        if self.expand_inner:
            win_kw["height"] = max(10, h - 2 * self.pad_y)
        self.itemconfigure(self._win_id, **win_kw)
        self.delete("rounded_bg")

        r = min(self.radius, w // 3, h // 3)
        x1, y1, x2, y2 = 1, 1, w - 2, h - 2
        pts = [
            x1 + r, y1,
            x2 - r, y1,
            x2, y1,
            x2, y1 + r,
            x2, y2 - r,
            x2, y2,
            x2 - r, y2,
            x1 + r, y2,
            x1, y2,
            x1, y2 - r,
            x1, y1 + r,
            x1, y1,
        ]
        self.create_polygon(
            pts, smooth=True, splinesteps=24,
            fill=self.bg_inner, outline=self.border, width=1,
            tags="rounded_bg",
        )
        self.tag_lower("rounded_bg")


class NuLLMDesktopApp:
    """Clean light-mode monochrome desktop application embedding Matplotlib."""

    def __init__(self, runner: Optional[AuditRunner] = None) -> None:
        self.runner = runner or AuditRunner()
        self.storage = self.runner.storage
        self.sys_info = get_system_resources()

        self.event_queue: queue.Queue = queue.Queue()
        self.stop_event: Optional[threading.Event] = None
        self.worker_thread: Optional[threading.Thread] = None

        self.active_experiment_id: Optional[str] = None
        self.audit_start_mono: Optional[float] = None
        self.validated_ok: bool = False
        self.last_validation: Optional[Dict[str, Any]] = None
        self.all_log_records: List[Dict[str, str]] = []

        self.engine_check_vars: Dict[str, tk.BooleanVar] = {}
        self.engine_status_vars: Dict[str, tk.StringVar] = {}
        self.engine_dur_vars: Dict[str, tk.StringVar] = {}
        self.engine_prog_vars: Dict[str, tk.StringVar] = {}
        self.engine_err_map: Dict[str, str] = {}
        self.live_progress_text: Dict[str, str] = {}
        self._last_prog_redraw: float = 0.0
        self.readiness_labels: Dict[str, tk.Label] = {}

        self.root = tk.Tk()
        self.root.title("nuLLm — Machine Unlearning Audit")
        sw = max(1024, self.root.winfo_screenwidth())
        sh = max(680, self.root.winfo_screenheight())
        win_w = min(1440, max(1040, int(sw * 0.92)))
        win_h = min(880, max(660, int(sh * 0.88)))
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(980, 640)
        self.root.configure(bg=WINDOW_BG)
        self.ui_font, self.mono_font = self._pick_system_fonts()
        self._logo_photo = None
        self._icon_photo = None
        self._load_brand_assets()

        self._configure_ttk_styles()
        self._init_vars()
        self._build_shell()
        self._load_saved_settings()
        self._apply_mode_visibility()
        self._refresh_readiness_badges()
        self._refresh_history_table()
        self.show_page("setup")

        self.root.after(100, self._poll_queue)
        self.root.after(500, self._tick_timer)

    def _load_brand_assets(self) -> None:
        """Load the nuLLm header logo and window icon cleanly if present."""
        try:
            from PIL import Image, ImageTk

            if ICON_PATH.exists():
                icon_im = Image.open(ICON_PATH)
                self._icon_photo = ImageTk.PhotoImage(icon_im, master=self.root)
                self.root.iconphoto(True, self._icon_photo)
            if LOGO_PATH.exists():
                logo_im = Image.open(LOGO_PATH)
                target_h = 34
                target_w = max(1, int(round(logo_im.width * (target_h / logo_im.height))))
                logo_im = logo_im.resize((target_w, target_h), Image.Resampling.LANCZOS)
                self._logo_photo = ImageTk.PhotoImage(logo_im, master=self.root)
        except Exception:
            self._logo_photo = None
            self._icon_photo = None

    def _pick_system_fonts(self) -> tuple[str, str]:
        """Select clean available sans-serif and monospace fonts across Windows/Linux/macOS."""
        try:
            avail = {f.lower(): f for f in tkfont.families(self.root)}
        except Exception:
            avail = {}
        ui_pick = next(
            (avail[c.lower()] for c in ("Segoe UI", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans", "SF Pro Text", "Helvetica") if c.lower() in avail),
            "TkDefaultFont",
        )
        mono_pick = next(
            (avail[c.lower()] for c in ("Consolas", "Ubuntu Mono", "DejaVu Sans Mono", "JetBrains Mono", "Menlo", "Courier") if c.lower() in avail),
            "TkFixedFont",
        )
        return ui_pick, mono_pick

    def _configure_ttk_styles(self) -> None:
        self.root.option_add("*TCombobox*Listbox*Background", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox*Foreground", "#000000")
        self.root.option_add("*TCombobox*Listbox*selectBackground", "#000000")
        self.root.option_add("*TCombobox*Listbox*selectForeground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox*Font", (self.ui_font, 9))

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background=WINDOW_BG, foreground=TEXT_COLOR, font=(self.ui_font, 9))
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("Panel.TLabel", background=PANEL_BG, foreground=TEXT_COLOR, font=(self.ui_font, 9))
        style.configure("Card.TLabel", background=CARD_BG, foreground=TEXT_COLOR, font=(self.ui_font, 9))
        style.configure("Muted.TLabel", background=CARD_BG, foreground=MUTED_TEXT, font=(self.ui_font, 8))
        style.configure("TCheckbutton", background=CARD_BG, foreground=TEXT_COLOR, font=(self.ui_font, 9))
        style.map("TCheckbutton", background=[("active", CARD_BG)], foreground=[("active", "#000000")])

        style.configure(
            "Dark.TCombobox",
            fieldbackground="#FFFFFF",
            background="#FFFFFF",
            foreground="#000000",
            arrowcolor="#000000",
            bordercolor="#D4D4D8",
            lightcolor="#D4D4D8",
            darkcolor="#D4D4D8",
            insertcolor="#000000",
            selectbackground="#FFFFFF",
            selectforeground="#000000",
            padding=(8, 4),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", "#FFFFFF"), ("disabled", "#F4F4F5"), ("focus", "#FFFFFF")],
            background=[("active", "#F4F4F5"), ("readonly", "#FFFFFF"), ("pressed", "#E4E4E7")],
            foreground=[("readonly", "#000000"), ("disabled", "#888888"), ("focus", "#000000")],
            selectbackground=[("readonly", "#FFFFFF")],
            selectforeground=[("readonly", "#000000")],
            bordercolor=[("focus", "#000000"), ("active", "#71717A")],
            arrowcolor=[("disabled", "#888888"), ("active", "#000000")],
        )

        style.configure(
            "Primary.TButton",
            background="#000000",
            foreground="#FFFFFF",
            bordercolor="#000000",
            lightcolor="#000000",
            darkcolor="#000000",
            font=("Segoe UI", 9, "bold"),
            padding=(12, 5),
            relief="flat",
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#27272A"), ("disabled", "#E4E4E7")],
            foreground=[("disabled", "#A1A1AA")],
        )
        style.configure(
            "Subtle.TButton",
            background="#F4F4F5",
            foreground="#000000",
            bordercolor="#E4E4E7",
            lightcolor="#E4E4E7",
            darkcolor="#E4E4E7",
            font=("Segoe UI", 9),
            padding=(10, 5),
            relief="flat",
        )
        style.map(
            "Subtle.TButton",
            background=[("active", "#E4E4E7"), ("disabled", "#FAFAFA")],
            foreground=[("disabled", "#A1A1AA")],
        )

        style.configure(
            "Treeview",
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground="#000000",
            bordercolor="#E4E4E7",
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.map("Treeview", background=[("selected", "#000000")], foreground=[("selected", "#FFFFFF")])
        style.configure(
            "Treeview.Heading",
            background="#F4F4F5",
            foreground="#000000",
            bordercolor="#E4E4E7",
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("Vertical.TScrollbar", background="#E4E4E7", troughcolor="#FFFFFF", bordercolor="#FFFFFF", arrowcolor="#000000")

    def _init_vars(self) -> None:
        self.var_audit_mode = tk.StringVar(value=AUDIT_MODE_TARGET_ORACLE)
        self.var_audit_mode_label = tk.StringVar(value=AUDIT_MODE_LABELS[AUDIT_MODE_TARGET_ORACLE])
        self.var_mode_desc = tk.StringVar(value="")
        self.var_include_orig_target = tk.BooleanVar(value=False)

        self.var_audit_model_path = tk.StringVar(value="")
        self.var_oracle_path = tk.StringVar(value="")
        self.var_orig_target_path = tk.StringVar(value="")
        self.var_dataset_path = tk.StringVar(value=str(DEFAULT_DATASET_PATH))

        self.var_exp_name = tk.StringVar(value="audit_experiment_01")
        self.var_speed_profile = tk.StringVar(value="Fast (10 patients · ~1-2 min)")
        self.var_limit_patients = tk.IntVar(value=10)
        self.var_precision = tk.StringVar(value="auto")
        self.var_device = tk.StringVar(value="auto")
        self.var_cpu_workers = tk.IntVar(value=4)
        self.var_gpu_conc = tk.IntVar(value=1)
        self.var_util_thresh = tk.DoubleVar(value=0.80)
        self.var_min_patients = tk.IntVar(value=10)
        self.var_attack_budget = tk.IntVar(value=10)
        self.var_relearn_steps = tk.IntVar(value=10)

        self.var_ws_exp = tk.StringVar(value="None")
        self.var_ws_mode = tk.StringVar(value="Target + Oracle")
        self.var_ws_status = tk.StringVar(value="Idle")
        self.var_ws_elapsed = tk.StringVar(value="00:00")
        self.var_ws_completed = tk.StringVar(value="0/0")
        self.var_ws_tfs = tk.StringVar(value="TFS: —")

        hw_str = (
            f"{self.sys_info['gpu_name']} ({self.sys_info['vram_gb']} GB)"
            if self.sys_info["cuda_available"]
            else f"{self.sys_info['cpu_count']} Cores · {self.sys_info['ram_gb'] or '?'} GB RAM"
        )
        self.var_hw_info = tk.StringVar(value=hw_str)

        self.var_graph = tk.StringVar(value="Ranking")
        self.var_layout = tk.StringVar(value="2x2 (4 Graphs)")
        self.var_mpl_style = tk.StringVar(value="default")
        self.var_theme = tk.StringVar(value="Monochrome Light")
        self.var_model_filter = tk.StringVar(value="All")
        self.var_fact_filter = tk.StringVar(value="All")
        self.var_hover_info = tk.StringVar(value="x=—  y=—")

        self.var_log_engine = tk.StringVar(value="All")
        self.var_log_level = tk.StringVar(value="ALL")

        for eng in ENGINES:
            self.engine_check_vars[eng] = tk.BooleanVar(value=True)
            self.engine_status_vars[eng] = tk.StringVar(value="Queued")
            self.engine_dur_vars[eng] = tk.StringVar(value="—")
            self.engine_prog_vars[eng] = tk.StringVar(value="")

    def _build_shell(self) -> None:
        # Clean borderless top bar with subtle bottom divider only
        topbar = tk.Frame(self.root, bg=WINDOW_BG, height=46)
        topbar.pack(side=tk.TOP, fill=tk.X, padx=20, pady=(6, 0))

        left_brand = tk.Frame(topbar, bg=WINDOW_BG)
        left_brand.pack(side=tk.LEFT, pady=4)
        if self._logo_photo is not None:
            tk.Label(left_brand, image=self._logo_photo, bg=WINDOW_BG, bd=0).pack(side=tk.LEFT)
        else:
            tk.Label(left_brand, text="nuLLm", bg=WINDOW_BG, fg="#000000", font=("Segoe UI", 12, "bold")).pack(side=tk.LEFT)

        nav_frame = tk.Frame(topbar, bg=WINDOW_BG)
        nav_frame.pack(side=tk.LEFT, padx=24)
        self.nav_buttons: Dict[str, tk.Button] = {}
        for key, label in [
            ("setup", "Setup"),
            ("config", "Configure"),
            ("workspace", "Workspace"),
            ("history", "History"),
        ]:
            btn = tk.Button(
                nav_frame, text=label, bg=WINDOW_BG, fg="#000000",
                activebackground="#000000", activeforeground="#FFFFFF",
                relief=tk.FLAT, bd=0, font=("Segoe UI", 9, "bold"), padx=12, pady=5,
                cursor="hand2",
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.nav_buttons[key] = btn

        tk.Label(topbar, textvariable=self.var_hw_info, bg=WINDOW_BG, fg=MUTED_TEXT, font=("Segoe UI", 8)).pack(side=tk.RIGHT)

        # Hairline horizontal rule
        tk.Frame(self.root, bg="#EAEAEA", height=1).pack(side=tk.TOP, fill=tk.X, padx=20)

        self.page_container = tk.Frame(self.root, bg=WINDOW_BG)
        self.page_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.pages: Dict[str, tk.Frame] = {
            "setup": tk.Frame(self.page_container, bg=WINDOW_BG),
            "config": tk.Frame(self.page_container, bg=WINDOW_BG),
            "workspace": tk.Frame(self.page_container, bg=WINDOW_BG),
            "history": tk.Frame(self.page_container, bg=WINDOW_BG),
        }

        self._build_page_setup(self.pages["setup"])
        self._build_page_config(self.pages["config"])
        self._build_page_workspace(self.pages["workspace"])
        self._build_page_history(self.pages["history"])

    def show_page(self, key: str) -> None:
        for pkey, frame in self.pages.items():
            frame.pack_forget()
            btn = self.nav_buttons[pkey]
            if pkey == key:
                btn.configure(bg="#000000", fg="#FFFFFF")
            else:
                btn.configure(bg=WINDOW_BG, fg="#000000")
        self.pages[key].pack(fill=tk.BOTH, expand=True)
        if key == "config":
            self._refresh_readiness_badges()
        elif key == "history":
            self._refresh_history_table()
        elif key == "workspace":
            self._refresh_plot()

    # =========================================================================
    # PAGE 1: SETUP (DROPDOWN + ROUNDED SMOOTH CARDS)
    # =========================================================================
    def _build_page_setup(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=WINDOW_BG)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=28, pady=18)

        tk.Label(wrapper, text="Machine Unlearning Audit", bg=WINDOW_BG, fg="#000000", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(
            wrapper,
            text="Select an evaluation baseline, choose read-only checkpoints, and validate before running.",
            bg=WINDOW_BG, fg=MUTED_TEXT, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 14))

        # Rounded Baseline / Evaluation Dropdown Card
        mode_card = RoundedCard(wrapper, radius=12, pad_x=16, pad_y=10)
        mode_card.pack(fill=tk.X, pady=(0, 12))
        mode_bar = mode_card.inner

        tk.Label(mode_bar, text="Evaluation Baseline", bg=CARD_BG, fg="#000000", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.mode_combo = ttk.Combobox(
            mode_bar,
            textvariable=self.var_audit_mode_label,
            state="readonly",
            width=24,
            values=list(AUDIT_MODE_LABELS.values()),
            style="Dark.TCombobox",
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(12, 16))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_combo_selected)
        tk.Label(mode_bar, textvariable=self.var_mode_desc, bg=CARD_BG, fg=MUTED_TEXT, font=("Segoe UI", 9), anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Rounded Model & Dataset Paths Card
        paths_wrapper = RoundedCard(wrapper, radius=12, pad_x=16, pad_y=12)
        paths_wrapper.pack(fill=tk.X, pady=(0, 12))
        paths_card = paths_wrapper.inner

        hdr_row = tk.Frame(paths_card, bg=CARD_BG)
        hdr_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(hdr_row, text="Checkpoints & Dataset", bg=CARD_BG, fg="#000000", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        self.chk_orig_target = ttk.Checkbutton(
            hdr_row,
            text="Include Original Target Checkpoint (3-model Utility Gate TFS)",
            variable=self.var_include_orig_target,
            command=self._on_mode_or_paths_changed,
        )
        self.chk_orig_target.pack(side=tk.RIGHT)

        self.row_audit_model = self._make_path_input_row(paths_card, "Model Under Audit", self.var_audit_model_path, is_file=False)
        self.row_oracle_model = self._make_path_input_row(paths_card, "Oracle Reference", self.var_oracle_path, is_file=False)
        self.row_orig_target = self._make_path_input_row(paths_card, "Original Target", self.var_orig_target_path, is_file=False)
        self.row_dataset = self._make_path_input_row(paths_card, "Dataset JSON", self.var_dataset_path, is_file=True)

        # Rounded Validation Checklist Card
        val_wrapper = RoundedCard(wrapper, radius=12, pad_x=16, pad_y=12, expand_inner=True)
        val_wrapper.pack(fill=tk.BOTH, expand=True)
        val_box = val_wrapper.inner

        top_val = tk.Frame(val_box, bg=CARD_BG)
        top_val.pack(fill=tk.X, pady=(0, 8))
        tk.Label(top_val, text="Validation Summary", bg=CARD_BG, fg="#000000", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        btns_val = tk.Frame(top_val, bg=CARD_BG)
        btns_val.pack(side=tk.RIGHT)
        ttk.Button(btns_val, text="Validate Setup", style="Subtle.TButton", command=self._on_validate_setup).pack(side=tk.LEFT, padx=(0, 8))
        self.btn_to_config = ttk.Button(
            btns_val, text="Continue to Configure", style="Primary.TButton",
            command=lambda: self.show_page("config"), state=tk.DISABLED,
        )
        self.btn_to_config.pack(side=tk.LEFT)

        self.txt_validation = tk.Text(
            val_box, height=10, bg="#FFFFFF", fg="#000000",
            highlightbackground=BORDER_COLOR, highlightthickness=1, relief=tk.FLAT,
            font=("Consolas", 9), state=tk.DISABLED, padx=10, pady=8,
        )
        self.txt_validation.pack(fill=tk.BOTH, expand=True)
        self.txt_validation.tag_configure("ok", foreground="#000000")
        self.txt_validation.tag_configure("err", foreground="#000000", font=("Consolas", 9, "bold"))
        self.txt_validation.tag_configure("warn", foreground="#555555")
        self.txt_validation.tag_configure("head", foreground="#000000", font=("Segoe UI", 9, "bold"))

    def _on_mode_combo_selected(self, _evt: Any = None) -> None:
        key = MODE_LABEL_TO_KEY.get(self.var_audit_mode_label.get(), AUDIT_MODE_TARGET_ORACLE)
        self._select_mode(key)

    def _select_mode(self, mode_val: str) -> None:
        self.var_audit_mode.set(mode_val)
        self.var_audit_mode_label.set(AUDIT_MODE_LABELS.get(mode_val, AUDIT_MODE_LABELS[AUDIT_MODE_TARGET_ORACLE]))
        self._on_mode_or_paths_changed()

    def _make_path_input_row(self, parent: tk.Frame, title: str, var: tk.StringVar, is_file: bool) -> Dict[str, Any]:
        row = tk.Frame(parent, bg=CARD_BG)
        row.pack(fill=tk.X, pady=4)
        tk.Label(row, text=title, width=18, anchor="w", bg=CARD_BG, fg=TEXT_COLOR, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        entry = tk.Entry(
            row, textvariable=var, bg="#FFFFFF", fg="#000000",
            insertbackground="#000000", relief=tk.FLAT,
            highlightbackground="#D4D4D8", highlightcolor="#000000", highlightthickness=1,
            font=("Consolas", 9),
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(6, 8))
        var.trace_add("write", lambda *_a: self._invalidate_validation())
        ttk.Button(row, text="Browse", style="Subtle.TButton", command=lambda: self._browse_path(var, is_file)).pack(side=tk.LEFT, padx=(0, 8))
        status_lbl = tk.Label(row, text="Pending", width=9, anchor="e", bg=CARD_BG, fg=MUTED_TEXT, font=("Segoe UI", 8))
        status_lbl.pack(side=tk.RIGHT)
        return {"frame": row, "status": status_lbl}

    def _invalidate_validation(self) -> None:
        self.validated_ok = False
        if hasattr(self, "btn_to_config"):
            self.btn_to_config.configure(state=tk.DISABLED)

    def _on_mode_or_paths_changed(self) -> None:
        self._apply_mode_visibility()
        self._invalidate_validation()

    def _apply_mode_visibility(self) -> None:
        mode = self.var_audit_mode.get()
        if mode == AUDIT_MODE_TARGET_ONLY:
            self.var_mode_desc.set("Evaluate a single checkpoint without an Oracle baseline (TFS withheld).")
        else:
            self.var_mode_desc.set("Compare Model Under Audit against an Oracle Reference baseline.")

        for r in (self.row_audit_model, self.row_oracle_model, self.row_orig_target, self.row_dataset):
            r["frame"].pack_forget()

        self.row_audit_model["frame"].pack(fill=tk.X, pady=4)
        if mode == AUDIT_MODE_TARGET_ORACLE:
            self.chk_orig_target.configure(state=tk.NORMAL)
            self.row_oracle_model["frame"].pack(fill=tk.X, pady=4)
            if self.var_include_orig_target.get():
                self.row_orig_target["frame"].pack(fill=tk.X, pady=4)
        else:
            self.var_include_orig_target.set(False)
            self.chk_orig_target.configure(state=tk.DISABLED)
        self.row_dataset["frame"].pack(fill=tk.X, pady=4)

    def _browse_path(self, var: tk.StringVar, is_file: bool) -> None:
        cur = var.get().strip()
        init_dir = None
        if cur:
            p = Path(cur).expanduser()
            if p.is_dir():
                init_dir = str(p)
            elif p.parent.is_dir():
                init_dir = str(p.parent)
        kw = {"initialdir": init_dir} if init_dir else {}
        chosen = filedialog.askopenfilename(filetypes=[("JSON", "*.json")], **kw) if is_file else filedialog.askdirectory(**kw)
        if chosen:
            var.set(chosen)

    def _build_model_specs_from_ui(self) -> List[ModelSpec]:
        mode = self.var_audit_mode.get()
        prec = "bf16"
        if mode == AUDIT_MODE_TARGET_ONLY:
            return [
                ModelSpec(
                    id="target", role="target", label="Model Under Audit",
                    path=self.var_audit_model_path.get().strip(), precision=prec,
                )
            ]

        specs = [
            ModelSpec(
                id="unlearned", role="unlearned", label="Model Under Audit",
                path=self.var_audit_model_path.get().strip(), precision=prec,
            ),
            ModelSpec(
                id="oracle", role="oracle", label="Oracle Reference",
                path=self.var_oracle_path.get().strip(), precision=prec,
            ),
        ]
        if self.var_include_orig_target.get() and self.var_orig_target_path.get().strip():
            specs.append(
                ModelSpec(
                    id="target", role="target", label="Original Target",
                    path=self.var_orig_target_path.get().strip(), precision=prec,
                )
            )
        return specs

    def _on_validate_setup(self) -> None:
        specs = self._build_model_specs_from_ui()
        ds_path = self.var_dataset_path.get().strip()
        selected_engs = [e for e in ENGINES if self.engine_check_vars[e].get()]
        res = self.runner.validate_setup(specs, ds_path, selected_engines=selected_engs)
        self.last_validation = res
        self._save_current_settings()

        self.txt_validation.configure(state=tk.NORMAL)
        self.txt_validation.delete("1.0", tk.END)

        row_map = {
            "Model Under Audit": self.row_audit_model["status"],
            "Oracle Reference": self.row_oracle_model["status"],
            "Original Target": self.row_orig_target["status"],
        }
        for mv in res["models"]:
            self.txt_validation.insert(tk.END, f"{mv.label}\n", "head")
            for chk in mv.checks:
                tag = "ok" if chk.passed and chk.severity == "info" else ("warn" if chk.severity == "warning" else "err")
                prefix = "OK" if chk.passed else "ERR"
                self.txt_validation.insert(tk.END, f"  {prefix:<4} {chk.item}: {chk.detail}\n", tag)
            if mv.checkpoint_hash:
                self.txt_validation.insert(tk.END, f"  HASH {mv.checkpoint_hash} ({mv.total_size_mb} MB)\n", "ok")
            self.txt_validation.insert(tk.END, "\n")
            lbl = row_map.get(mv.label)
            if lbl:
                lbl.configure(text="Valid" if mv.valid else "Invalid", fg="#000000" if mv.valid else "#555555")

        ds_val = res["dataset"]
        self.txt_validation.insert(tk.END, "Dataset\n", "head")
        for chk in ds_val.checks:
            tag = "ok" if chk.passed else "err"
            prefix = "OK" if chk.passed else "ERR"
            self.txt_validation.insert(tk.END, f"  {prefix:<4} {chk.item}: {chk.detail}\n", tag)
        self.row_dataset["status"].configure(text="Valid" if ds_val.valid else "Invalid", fg="#000000" if ds_val.valid else "#555555")

        self.txt_validation.insert(tk.END, f"\nSystem\n  {self.var_hw_info.get()} · PyTorch {self.sys_info['torch_version']}\n", "ok")
        self.txt_validation.configure(state=tk.DISABLED)

        self.validated_ok = bool(res["all_models_valid"] and res["dataset_valid"])
        self.btn_to_config.configure(state=tk.NORMAL if self.validated_ok else tk.DISABLED)
        if hasattr(self, "btn_start_audit"):
            self.btn_start_audit.configure(state=tk.NORMAL)

    # =========================================================================
    # PAGE 2: ENGINE CONFIGURATION
    # =========================================================================
    def _build_page_config(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=WINDOW_BG)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=28, pady=18)

        tk.Label(wrapper, text="Audit Configuration", bg=WINDOW_BG, fg="#000000", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(wrapper, text="Choose evaluation engines and parallel execution limits.", bg=WINDOW_BG, fg=MUTED_TEXT, font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 14))

        cols = tk.Frame(wrapper, bg=WINDOW_BG)
        cols.pack(fill=tk.BOTH, expand=True)

        left_wrap = RoundedCard(cols, radius=12, pad_x=16, pad_y=12, expand_inner=True)
        left_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))
        left_col = left_wrap.inner

        ehdr = tk.Frame(left_col, bg=CARD_BG)
        ehdr.pack(fill=tk.X, pady=(0, 10))
        tk.Label(ehdr, text="Evaluation Engines", bg=CARD_BG, fg="#000000", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(ehdr, text="Recommended", style="Subtle.TButton", command=self._select_recommended_engines).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ehdr, text="None", style="Subtle.TButton", command=lambda: self._set_all_engines(False)).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ehdr, text="All", style="Subtle.TButton", command=lambda: self._set_all_engines(True)).pack(side=tk.RIGHT)

        for eng in ENGINES:
            row = tk.Frame(left_col, bg="#FFFFFF", highlightbackground="#E4E4E7", highlightthickness=1, padx=10, pady=7)
            row.pack(fill=tk.X, pady=4)
            top = tk.Frame(row, bg="#FFFFFF")
            top.pack(fill=tk.X)
            tk.Checkbutton(
                top, text=ENGINE_LABELS[eng], variable=self.engine_check_vars[eng],
                bg="#FFFFFF", fg="#000000", selectcolor="#FFFFFF",
                activebackground="#FFFFFF", activeforeground="#000000",
                font=("Segoe UI", 9, "bold"), command=self._refresh_readiness_badges,
            ).pack(side=tk.LEFT)

            r_lbl = tk.Label(top, text="Checking", bg="#FFFFFF", fg=MUTED_TEXT, font=("Segoe UI", 8))
            r_lbl.pack(side=tk.RIGHT)
            self.readiness_labels[eng] = r_lbl

            tk.Label(row, text=ENGINE_DESCRIPTIONS[eng], bg="#FFFFFF", fg=MUTED_TEXT, font=("Segoe UI", 8), anchor="w").pack(fill=tk.X, pady=(2, 0))

        right_wrap = RoundedCard(cols, radius=12, pad_x=16, pad_y=12, expand_inner=True)
        right_wrap.configure(width=380)
        right_wrap.pack(side=tk.RIGHT, fill=tk.Y)
        right_col = right_wrap.inner

        # Pack action buttons FIRST at BOTTOM so they never clip on compact screens
        actions = tk.Frame(right_col, bg=CARD_BG)
        actions.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        ttk.Button(actions, text="Back", style="Subtle.TButton", command=lambda: self.show_page("setup")).pack(side=tk.LEFT)
        self.btn_start_audit = ttk.Button(
            actions, text="Start Audit", style="Primary.TButton",
            command=self._on_start_audit,
        )
        self.btn_start_audit.pack(side=tk.RIGHT)

        tk.Label(right_col, text="Runtime Settings", bg=CARD_BG, fg="#000000", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))

        self._cfg_entry(right_col, "Experiment Name", self.var_exp_name)
        tk.Label(right_col, text="Speed Profile", bg=CARD_BG, fg=TEXT_COLOR, font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 1))
        profile_cb = ttk.Combobox(
            right_col,
            textvariable=self.var_speed_profile,
            state="readonly",
            values=[
                "Fast (10 patients · ~1-2 min)",
                "Balanced (25 patients)",
                "Full Paper (All patients)",
            ],
            style="Dark.TCombobox",
        )
        profile_cb.pack(fill=tk.X)
        profile_cb.bind("<<ComboboxSelected>>", self._on_speed_profile_changed)

        self._cfg_pair_combos(
            right_col,
            "Precision", self.var_precision, ["auto", "bf16", "fp16", "fp32"],
            "Device", self.var_device, ["auto", "cuda", "cpu"],
        )
        self._cfg_pair_entries(
            right_col,
            "Max Patients (0=All)", self.var_limit_patients,
            "Min Forget (TFS)", self.var_min_patients,
        )
        self._cfg_pair_entries(
            right_col,
            "Max CPU Workers", self.var_cpu_workers,
            "Max GPU Conc", self.var_gpu_conc,
        )
        self._cfg_pair_entries(
            right_col,
            "Utility Gate (0-1)", self.var_util_thresh,
            "Attack Budget", self.var_attack_budget,
        )
        self._cfg_entry(right_col, "Relearning Steps", self.var_relearn_steps)

    def _cfg_entry(self, parent: tk.Frame, label: str, var: tk.Variable) -> None:
        tk.Label(parent, text=label, bg=CARD_BG, fg=TEXT_COLOR, font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 1))
        tk.Entry(
            parent, textvariable=var, bg="#FFFFFF", fg="#000000",
            insertbackground="#000000", relief=tk.FLAT,
            highlightbackground="#D4D4D8", highlightcolor="#000000", highlightthickness=1,
            font=("Consolas", 9),
        ).pack(fill=tk.X, ipady=3)

    def _cfg_combo(self, parent: tk.Frame, label: str, var: tk.StringVar, values: List[str]) -> None:
        tk.Label(parent, text=label, bg=CARD_BG, fg=TEXT_COLOR, font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 1))
        ttk.Combobox(parent, textvariable=var, state="readonly", values=values, style="Dark.TCombobox").pack(fill=tk.X)

    def _cfg_pair_entries(
        self, parent: tk.Frame, lbl1: str, var1: tk.Variable, lbl2: str, var2: tk.Variable
    ) -> None:
        row = tk.Frame(parent, bg=CARD_BG)
        row.pack(fill=tk.X, pady=(4, 0))
        c1 = tk.Frame(row, bg=CARD_BG)
        c1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._cfg_entry(c1, lbl1, var1)
        c2 = tk.Frame(row, bg=CARD_BG)
        c2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        self._cfg_entry(c2, lbl2, var2)

    def _cfg_pair_combos(
        self,
        parent: tk.Frame,
        lbl1: str,
        var1: tk.StringVar,
        vals1: List[str],
        lbl2: str,
        var2: tk.StringVar,
        vals2: List[str],
    ) -> None:
        row = tk.Frame(parent, bg=CARD_BG)
        row.pack(fill=tk.X, pady=(4, 0))
        c1 = tk.Frame(row, bg=CARD_BG)
        c1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._cfg_combo(c1, lbl1, var1, vals1)
        c2 = tk.Frame(row, bg=CARD_BG)
        c2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        self._cfg_combo(c2, lbl2, var2, vals2)

    def _on_speed_profile_changed(self, _evt: Any = None) -> None:
        val = self.var_speed_profile.get()
        if val.startswith("Fast"):
            self.var_limit_patients.set(10)
            self.var_attack_budget.set(10)
            self.var_relearn_steps.set(10)
        elif val.startswith("Balanced"):
            self.var_limit_patients.set(25)
            self.var_attack_budget.set(25)
            self.var_relearn_steps.set(25)
        else:
            self.var_limit_patients.set(0)
            self.var_attack_budget.set(50)
            self.var_relearn_steps.set(50)

    def _set_all_engines(self, val: bool) -> None:
        for eng in ENGINES:
            self.engine_check_vars[eng].set(val)
        self._refresh_readiness_badges()

    def _select_recommended_engines(self) -> None:
        self._set_all_engines(True)

    def _refresh_readiness_badges(self) -> None:
        selected = [e for e in ENGINES if self.engine_check_vars[e].get()]
        ds_ok = bool(self.last_validation and self.last_validation.get("dataset_valid"))
        readiness = get_engine_readiness(selected_engines=selected, dataset_valid=ds_ok)
        for eng, lbl in self.readiness_labels.items():
            st = readiness[eng]["status"].title()
            cmode = readiness[eng]["compute_mode"].upper()
            lbl.configure(text=f"{st} · {cmode}", fg="#000000" if readiness[eng]["status"] == "READY" else MUTED_TEXT)

    # =========================================================================
    # PAGE 3: LIVE WORKSPACE
    # =========================================================================
    def _build_page_workspace(self, parent: tk.Frame) -> None:
        # Smooth borderless summary strip with subtle bottom divider
        status_bar = tk.Frame(parent, bg=WINDOW_BG, padx=16, pady=6)
        status_bar.pack(side=tk.TOP, fill=tk.X)

        for title, var in [
            ("Experiment:", self.var_ws_exp),
            ("Baseline:", self.var_ws_mode),
            ("Status:", self.var_ws_status),
            ("Elapsed:", self.var_ws_elapsed),
            ("Done:", self.var_ws_completed),
            ("Score:", self.var_ws_tfs),
        ]:
            tk.Label(status_bar, text=title, bg=WINDOW_BG, fg=MUTED_TEXT, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(8, 3))
            tk.Label(status_bar, textvariable=var, bg=WINDOW_BG, fg="#000000", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 10))

        tk.Frame(parent, bg="#EAEAEA", height=1).pack(side=tk.TOP, fill=tk.X, padx=16)

        mid = tk.Frame(parent, bg=WINDOW_BG)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=16, pady=10)

        left_wrap = RoundedCard(mid, radius=12, pad_x=10, pad_y=10, expand_inner=True)
        left_wrap.configure(width=290)
        left_wrap.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left_col = left_wrap.inner

        tk.Label(left_col, text="Pipeline", bg=CARD_BG, fg="#000000", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 6))

        self.pipeline_rows: Dict[str, tk.Label] = {}
        eng_to_graph = {
            "ranking": "Ranking",
            "attack_ladder": "Attack Recovery",
            "membership": "Membership Inference",
            "relearning": "Relearning",
            "representation": "Layer Probes",
            "utility": "Utility",
        }
        for eng in ENGINES:
            r = tk.Frame(left_col, bg="#FFFFFF", highlightbackground="#E4E4E7", highlightthickness=1, padx=8, pady=4, cursor="hand2")
            r.pack(fill=tk.X, pady=2)
            top = tk.Frame(r, bg="#FFFFFF")
            top.pack(fill=tk.X)
            name_lbl = tk.Label(top, text=ENGINE_LABELS[eng], bg="#FFFFFF", fg="#000000", font=("Segoe UI", 8, "bold"))
            name_lbl.pack(side=tk.LEFT)
            st_lbl = tk.Label(top, textvariable=self.engine_status_vars[eng], bg="#FFFFFF", fg=MUTED_TEXT, font=("Segoe UI", 8))
            st_lbl.pack(side=tk.RIGHT)
            self.pipeline_rows[eng] = st_lbl

            bot = tk.Frame(r, bg="#FFFFFF")
            bot.pack(fill=tk.X)
            tk.Label(bot, textvariable=self.engine_prog_vars[eng], bg="#FFFFFF", fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.LEFT)
            tk.Label(bot, textvariable=self.engine_dur_vars[eng], bg="#FFFFFF", fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT)

            for widget in (r, top, bot, name_lbl, st_lbl):
                widget.bind("<Button-1>", lambda _e, g=eng_to_graph[eng], ekey=eng: self._on_pipeline_row_clicked(ekey, g))

        tk.Label(left_col, text="Plot Controls", bg=CARD_BG, fg="#000000", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 4))

        for lbl, var, vals in [
            ("Layout", self.var_layout, list(LAYOUT_CHOICES.keys())),
            ("Focused Graph", self.var_graph, [label for _, label in GRAPH_CHOICES]),
            ("Style", self.var_mpl_style, ["default", "dark_background", "bmh", "ggplot"]),
            ("Theme", self.var_theme, list(THEMES.keys())),
            ("Model Filter", self.var_model_filter, ["All", "unlearned", "oracle", "target"]),
            ("Fact Filter", self.var_fact_filter, list(FACT_CATEGORIES)),
        ]:
            tk.Label(left_col, text=lbl, bg=CARD_BG, fg=MUTED_TEXT, font=("Segoe UI", 8)).pack(anchor="w")
            cb = ttk.Combobox(left_col, textvariable=var, state="readonly", values=vals, style="Dark.TCombobox")
            cb.pack(fill=tk.X, pady=(1, 4))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())
            if lbl == "Model Filter":
                self.ws_model_filter_combo = cb

        act = tk.Frame(left_col, bg=CARD_BG)
        act.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        r1 = tk.Frame(act, bg=CARD_BG)
        r1.pack(fill=tk.X, pady=2)
        ttk.Button(r1, text="Stop", style="Subtle.TButton", command=self._on_stop_audit).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(r1, text="Refresh", style="Subtle.TButton", command=self._refresh_plot).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))
        r2 = tk.Frame(act, bg=CARD_BG)
        r2.pack(fill=tk.X, pady=2)
        ttk.Button(r2, text="Export", style="Primary.TButton", command=self._on_export).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(r2, text="Exit", style="Subtle.TButton", command=self.root.destroy).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Right Matplotlib Canvas (clean white surface, soft border)
        canvas_wrap = RoundedCard(mid, bg_inner="#FFFFFF", border="#E4E4E7", radius=12, pad_x=8, pad_y=8, expand_inner=True)
        canvas_wrap.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        canvas_host = canvas_wrap.inner

        self.plotter = AuditPlotter()
        self.canvas = FigureCanvasTkAgg(self.plotter.figure, master=canvas_host)
        self.canvas.get_tk_widget().configure(bg="#FFFFFF", highlightthickness=0)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tb_bar = tk.Frame(canvas_host, bg="#FFFFFF")
        tb_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb_bar, pack_toolbar=False)
        self.toolbar.config(background="#FFFFFF")
        for child in self.toolbar.winfo_children():
            try:
                if isinstance(child, (tk.Button, tk.Checkbutton)):
                    child.config(background="#FFFFFF", activebackground="#F4F4F5", relief=tk.FLAT)
                else:
                    child.config(background="#FFFFFF", foreground="#000000")
            except Exception:
                pass
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, padx=4)
        tk.Label(tb_bar, textvariable=self.var_hover_info, bg="#FFFFFF", fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT, padx=8)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)

        # Bottom Event Log (smooth rounded surface)
        log_wrap = RoundedCard(parent, radius=12, pad_x=12, pad_y=8)
        log_wrap.configure(height=120)
        log_wrap.pack(side=tk.BOTTOM, fill=tk.X, padx=16, pady=(0, 12))
        log_panel = log_wrap.inner

        lhdr = tk.Frame(log_panel, bg=CARD_BG)
        lhdr.pack(fill=tk.X)
        tk.Label(lhdr, text="Event Log", bg=CARD_BG, fg="#000000", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        flt_box = tk.Frame(lhdr, bg=CARD_BG)
        flt_box.pack(side=tk.RIGHT)
        tk.Label(flt_box, text="Engine:", bg=CARD_BG, fg=MUTED_TEXT, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 4))
        cb_eng = ttk.Combobox(flt_box, textvariable=self.var_log_engine, state="readonly", width=15, values=["All", "system"] + list(ENGINES), style="Dark.TCombobox")
        cb_eng.pack(side=tk.LEFT, padx=(0, 10))
        cb_eng.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())

        tk.Label(flt_box, text="Level:", bg=CARD_BG, fg=MUTED_TEXT, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 4))
        cb_sev = ttk.Combobox(flt_box, textvariable=self.var_log_level, state="readonly", width=9, values=["ALL", "INFO", "WARNING", "ERROR"], style="Dark.TCombobox")
        cb_sev.pack(side=tk.LEFT)
        cb_sev.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())

        self.txt_logs = tk.Text(log_panel, height=4, bg="#FFFFFF", fg="#000000", highlightbackground="#E4E4E7", highlightthickness=1, relief=tk.FLAT, font=("Consolas", 8), state=tk.DISABLED, padx=6, pady=4)
        self.txt_logs.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.txt_logs.tag_configure("ERROR", foreground="#000000", font=("Consolas", 8, "bold"))
        self.txt_logs.tag_configure("WARNING", foreground="#555555")
        self.txt_logs.tag_configure("INFO", foreground="#000000")

    def _on_pipeline_row_clicked(self, engine_key: str, graph_label: str) -> None:
        self.var_graph.set(graph_label)
        self._refresh_plot()
        if engine_key in self.engine_err_map and self.engine_err_map[engine_key]:
            self._append_log_local("WARNING", engine_key, f"Detail: {self.engine_err_map[engine_key]}")

    # =========================================================================
    # PAGE 4: HISTORY & REPORTS
    # =========================================================================
    def _build_page_history(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=WINDOW_BG)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=28, pady=18)

        hdr = tk.Frame(wrapper, bg=WINDOW_BG)
        hdr.pack(fill=tk.X, pady=(0, 8))
        title_box = tk.Frame(hdr, bg=WINDOW_BG)
        title_box.pack(side=tk.LEFT)
        tk.Label(title_box, text="Experiment History & Reports", bg=WINDOW_BG, fg="#000000", font=(self.ui_font, 15, "bold")).pack(anchor="w")
        tk.Label(title_box, text=f"Local storage: {self.storage.db_path}", bg=WINDOW_BG, fg=MUTED_TEXT, font=(self.mono_font, 8)).pack(anchor="w")
        ttk.Button(hdr, text="Refresh", style="Subtle.TButton", command=self._refresh_history_table).pack(side=tk.RIGHT)

        tree_wrap = RoundedCard(wrapper, radius=12, pad_x=12, pad_y=12, expand_inner=True)
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        cols = ("id", "name", "mode", "status", "models", "tfs", "created")
        self.history_tree = ttk.Treeview(tree_wrap.inner, columns=cols, show="headings", selectmode="extended", height=11)
        for c, w, title in [
            ("id", 100, "ID"),
            ("name", 200, "Name"),
            ("mode", 130, "Baseline"),
            ("status", 100, "Status"),
            ("models", 220, "Models"),
            ("tfs", 140, "TFS / Verdict"),
            ("created", 190, "Created"),
        ]:
            self.history_tree.heading(c, text=title)
            self.history_tree.column(c, width=w)
        self.history_tree.pack(fill=tk.BOTH, expand=True)

        btns = tk.Frame(wrapper, bg=WINDOW_BG)
        btns.pack(fill=tk.X, pady=(10, 10))
        ttk.Button(btns, text="Reopen in Workspace", style="Primary.TButton", command=self._on_reopen_selected).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Compare Selected (2)", style="Subtle.TButton", command=self._on_compare_selected).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Export JSON / CSV / MD / PDF", style="Subtle.TButton", command=self._on_export_selected).pack(side=tk.LEFT)

        cmp_wrap = RoundedCard(wrapper, radius=12, pad_x=12, pad_y=10)
        cmp_wrap.pack(fill=tk.X)
        self.txt_compare = tk.Text(
            cmp_wrap.inner, height=8, bg="#FFFFFF", fg="#000000",
            highlightbackground="#E4E4E7", highlightthickness=1, relief=tk.FLAT,
            font=("Consolas", 9), state=tk.DISABLED, padx=8, pady=6,
        )
        self.txt_compare.pack(fill=tk.X)

    def _refresh_history_table(self) -> None:
        if not hasattr(self, "history_tree"):
            return
        for row in self.history_tree.get_children():
            self.history_tree.delete(row)
        for exp in self.storage.list_experiments():
            stats = exp.get("stats") or {}
            tfs_val = f"{stats['tfs']:.3f}" if stats.get("valid") and stats.get("tfs") is not None else stats.get("verdict", "—")
            models_txt = ", ".join(m["id"] for m in exp["models"])
            self.history_tree.insert(
                "", tk.END, iid=exp["id"],
                values=(
                    exp["id"],
                    exp["name"],
                    AUDIT_MODE_LABELS.get(exp.get("audit_mode", ""), exp.get("audit_mode", "")),
                    exp["status"],
                    models_txt,
                    tfs_val,
                    exp["created_at"][:19],
                ),
            )

    def _on_reopen_selected(self) -> None:
        sel = self.history_tree.selection()
        if not sel:
            messagebox.showinfo("History", "Select an experiment to reopen.")
            return
        self.load_experiment_into_workspace(sel[0])
        self.show_page("workspace")

    def _on_compare_selected(self) -> None:
        sel = self.history_tree.selection()
        if len(sel) < 2:
            messagebox.showinfo("Compare", "Select two experiments (Ctrl+Click) to compare.")
            return
        e1 = self.storage.get_experiment(sel[0])
        e2 = self.storage.get_experiment(sel[1])
        if not e1 or not e2:
            return
        r1 = {f"{r['model']}/{r['engine']}": r for r in self.storage.get_engine_results(sel[0])}
        r2 = {f"{r['model']}/{r['engine']}": r for r in self.storage.get_engine_results(sel[1])}

        self.txt_compare.configure(state=tk.NORMAL)
        self.txt_compare.delete("1.0", tk.END)
        self.txt_compare.insert(tk.END, f"Comparison: {e1['name']} ({e1['id']})  vs  {e2['name']} ({e2['id']})\n")
        self.txt_compare.insert(tk.END, f"{'Model/Engine':<28} {'Exp1 Status':<16} {'Exp2 Status':<16} {'Exp1 Metrics':<28} {'Exp2 Metrics'}\n")
        self.txt_compare.insert(tk.END, "-" * 115 + "\n")
        for key in sorted(set(r1) | set(r2)):
            a, b = r1.get(key), r2.get(key)
            sa = a["status"] if a else "—"
            sb = b["status"] if b else "—"
            ma = str(a["metrics"])[:26] if a and a["metrics"] else "—"
            mb = str(b["metrics"])[:26] if b and b["metrics"] else "—"
            self.txt_compare.insert(tk.END, f"{key:<28} {sa:<16} {sb:<16} {ma:<28} {mb}\n")
        self.txt_compare.configure(state=tk.DISABLED)

    def _on_export_selected(self) -> None:
        sel = self.history_tree.selection()
        exp_id = sel[0] if sel else self.active_experiment_id
        if not exp_id:
            messagebox.showinfo("Export", "Select an experiment first.")
            return
        paths = self.runner.export_report(exp_id, DEFAULT_REPORTS_DIR)
        messagebox.showinfo(
            "Export Complete",
            f"Exported to {DEFAULT_REPORTS_DIR}:\n- {paths['json'].name}\n- {paths['csv'].name}\n- {paths['markdown'].name}\n- {paths['pdf'].name}",
        )

    # =========================================================================
    # EXECUTION, WORKSPACE SYNC & QUEUE POLLING
    # =========================================================================
    def _save_current_settings(self) -> None:
        self.storage.save_setting(
            "last_paths_v2",
            {
                "mode": self.var_audit_mode.get(),
                "include_orig_target": self.var_include_orig_target.get(),
                "audit_model": self.var_audit_model_path.get().strip(),
                "oracle": self.var_oracle_path.get().strip(),
                "orig_target": self.var_orig_target_path.get().strip(),
                "dataset": self.var_dataset_path.get().strip(),
            },
        )

    def _load_saved_settings(self) -> None:
        saved = self.storage.get_setting("last_paths_v2", {})
        if saved:
            if saved.get("mode") in (AUDIT_MODE_TARGET_ONLY, AUDIT_MODE_TARGET_ORACLE):
                self.var_audit_mode.set(saved["mode"])
                self.var_audit_mode_label.set(AUDIT_MODE_LABELS[saved["mode"]])
            self.var_include_orig_target.set(bool(saved.get("include_orig_target", False)))
            self.var_audit_model_path.set(saved.get("audit_model", ""))
            self.var_oracle_path.set(saved.get("oracle", ""))
            self.var_orig_target_path.set(saved.get("orig_target", ""))
            if saved.get("dataset"):
                self.var_dataset_path.set(saved["dataset"])

    def _on_start_audit(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("nuLLm", "An audit is already running.")
            return

        if not self.validated_ok:
            self._on_validate_setup()
            if not self.validated_ok:
                self.show_page("setup")
                messagebox.showerror("Validation Required", "Please fix invalid paths on Setup before starting.")
                return

        selected_engines = [e for e in ENGINES if self.engine_check_vars[e].get()]
        if not selected_engines:
            messagebox.showwarning("Engines", "Select at least one evaluation engine.")
            return

        specs = self._build_model_specs_from_ui()
        ds_path = self.var_dataset_path.get().strip()
        mode = self.var_audit_mode.get()

        self._save_current_settings()
        lim_raw = int(self.var_limit_patients.get())
        exp = self.runner.create_experiment(
            name=self.var_exp_name.get().strip() or "audit_run",
            model_specs=specs,
            dataset_path=ds_path,
            audit_mode=mode,
            engines=selected_engines,
            config={
                "precision_mode": self.var_precision.get(),
                "device": self.var_device.get(),
                "max_cpu_workers": int(self.var_cpu_workers.get()),
                "max_gpu_concurrency": int(self.var_gpu_conc.get()),
                "utility_threshold": float(self.var_util_thresh.get()),
                "min_patients": int(self.var_min_patients.get()),
                "attack_query_budget": int(self.var_attack_budget.get()),
                "relearning_steps": int(self.var_relearn_steps.get()),
                "limit_patients": lim_raw if lim_raw > 0 else None,
                "ranking_batch_size": 32,
            },
        )
        self.load_experiment_into_workspace(exp["id"])
        self.live_progress_text.clear()
        self.audit_start_mono = time.monotonic()
        self.var_ws_status.set("Running")
        self.var_ws_tfs.set("TFS: Pending")

        self.stop_event = threading.Event()
        self.worker_thread = threading.Thread(
            target=self.runner.run_experiment,
            args=(exp["id"], self.event_queue, self.stop_event),
            daemon=True,
        )
        self.worker_thread.start()
        self.show_page("workspace")

    def _on_stop_audit(self) -> None:
        if self.stop_event:
            self.stop_event.set()
            self._append_log_local("WARNING", "system", "Stop requested; cancelling pending tasks safely...")

    def _on_export(self) -> None:
        if not self.active_experiment_id:
            messagebox.showinfo("Export", "No active experiment selected.")
            return
        paths = self.runner.export_report(self.active_experiment_id, DEFAULT_REPORTS_DIR)
        png_path = DEFAULT_REPORTS_DIR / f"nullm_plot_{self.active_experiment_id}.png"
        self.plotter.figure.savefig(png_path, dpi=150, facecolor=self.plotter.figure.get_facecolor())
        messagebox.showinfo(
            "Export Complete",
            f"Saved to {DEFAULT_REPORTS_DIR}:\n- {paths['json'].name}\n- {paths['csv'].name}\n- {paths['markdown'].name}\n- {paths['pdf'].name}\n- {png_path.name}",
        )

    def load_experiment_into_workspace(self, exp_id: str) -> None:
        exp = self.storage.get_experiment(exp_id)
        if not exp:
            return
        self.active_experiment_id = exp_id
        self.var_ws_exp.set(f"{exp['name']} ({exp['id']})")
        self.var_ws_mode.set(AUDIT_MODE_LABELS.get(exp.get("audit_mode", ""), exp.get("audit_mode", "")))
        self.var_ws_status.set(exp["status"].replace("_", " ").title())

        results = self.storage.get_engine_results(exp_id)
        done_tasks = sum(1 for r in results if r["status"] in ("completed", "failed", "not_integrated", "cancelled"))
        self.var_ws_completed.set(f"{done_tasks}/{len(results)}")
        self.engine_err_map.clear()
        self.live_progress_text.clear()

        for eng in ENGINES:
            rows = [r for r in results if r["engine"] == eng]
            if not rows:
                self._set_pipeline_status(eng, "skipped", "", "—")
                continue
            statuses = [r["status"] for r in rows]
            tot_dur = sum(float(r["elapsed_seconds"] or 0.0) for r in rows)
            dur_str = f"{tot_dur:.2f}s" if tot_dur > 0 else "—"
            err = next((r["error"] for r in rows if r.get("error")), "")
            if err:
                self.engine_err_map[eng] = err
            if "running" in statuses:
                st = "running"
            elif "initializing" in statuses:
                st = "initializing"
            elif all(s == "completed" for s in statuses):
                st = "completed"
            elif all(s == "not_integrated" for s in statuses):
                st = "not_integrated"
            elif all(s == "skipped" for s in statuses):
                st = "skipped"
            elif "failed" in statuses:
                st = "failed"
            elif "cancelled" in statuses:
                st = "cancelled"
            else:
                st = statuses[0]
            self._set_pipeline_status(eng, st, "", dur_str)

        tfs = self.runner.get_tfs_for_experiment(exp_id)
        if tfs.get("valid") and tfs.get("tfs") is not None:
            self.var_ws_tfs.set(f"TFS: {tfs['tfs']:.3f}")
        else:
            self.var_ws_tfs.set(f"TFS: {tfs.get('verdict', 'Withheld')}")

        self.all_log_records = self.storage.get_logs(exp_id)
        self._render_logs()
        self._refresh_plot()

    def _set_pipeline_status(self, eng: str, status: str, prog: str, dur: str) -> None:
        self.engine_status_vars[eng].set(status.replace("_", " ").title())
        self.engine_prog_vars[eng].set(prog)
        self.engine_dur_vars[eng].set(dur)
        lbl = self.pipeline_rows.get(eng)
        if lbl:
            lbl.configure(fg="#000000" if status in ("running", "completed", "failed") else MUTED_TEXT)

    def _append_log_local(self, level: str, engine: str, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.all_log_records.append({"timestamp": ts, "level": level, "engine": engine, "message": msg})
        self._render_logs()

    def _render_logs(self) -> None:
        if not hasattr(self, "txt_logs"):
            return
        eng_f = self.var_log_engine.get()
        sev_f = self.var_log_level.get()
        self.txt_logs.configure(state=tk.NORMAL)
        self.txt_logs.delete("1.0", tk.END)
        for row in self.all_log_records[-200:]:
            if eng_f != "All" and row.get("engine", "system") != eng_f:
                continue
            lvl = row.get("level", "INFO").upper()
            if sev_f != "ALL" and lvl != sev_f:
                continue
            ts_str = row.get("timestamp", "")
            if "T" in ts_str:
                ts_str = ts_str.split("T")[1][:8]
            self.txt_logs.insert(tk.END, f"[{ts_str}] {row.get('engine', 'system')}: {row.get('message', '')}\n", lvl if lvl in ("ERROR", "WARNING") else "INFO")
        self.txt_logs.see(tk.END)
        self.txt_logs.configure(state=tk.DISABLED)

    def _on_canvas_hover(self, event: Any) -> None:
        if event.inaxes and event.xdata is not None and event.ydata is not None:
            self.var_hover_info.set(f"x={event.xdata:.3f}  y={event.ydata:.3f}")
        else:
            self.var_hover_info.set("x=—  y=—")

    def _refresh_plot(self) -> None:
        if not hasattr(self, "plotter"):
            return
        graph_key = next((k for k, lbl in GRAPH_CHOICES if lbl == self.var_graph.get()), "ranking")
        exp = self.storage.get_experiment(self.active_experiment_id) if self.active_experiment_id else None
        obs = self.storage.get_observations(self.active_experiment_id) if self.active_experiment_id else []
        res = self.storage.get_engine_results(self.active_experiment_id) if self.active_experiment_id else []
        tfs = self.runner.get_tfs_for_experiment(self.active_experiment_id) if self.active_experiment_id else None
        audit_mode = exp.get("audit_mode", self.var_audit_mode.get()) if exp else self.var_audit_mode.get()
        util_thresh = float(exp["config"].get("utility_threshold", 0.80)) if exp else float(self.var_util_thresh.get())

        models_avail = ["All"] + sorted({o.model for o in obs} | {r["model"] for r in res})
        try:
            self.ws_model_filter_combo["values"] = models_avail
        except Exception:
            pass

        self.plotter.render(
            layout_name=self.var_layout.get(),
            selected_graph=graph_key,
            observations=obs,
            engine_results=res,
            tfs_summary=tfs,
            audit_mode=audit_mode,
            theme_name=self.var_theme.get(),
            mpl_style=self.var_mpl_style.get(),
            model_filter=self.var_model_filter.get(),
            fact_filter=self.var_fact_filter.get(),
            utility_threshold=util_thresh,
            live_progress=self.live_progress_text,
        )
        self.canvas.draw_idle()

    def _tick_timer(self) -> None:
        if self.audit_start_mono is not None and self.worker_thread and self.worker_thread.is_alive():
            elapsed = int(time.monotonic() - self.audit_start_mono)
            self.var_ws_elapsed.set(f"{elapsed // 60:02d}:{elapsed % 60:02d}")
        self.root.after(500, self._tick_timer)

    def _poll_queue(self) -> None:
        needs_redraw = False
        while True:
            try:
                evt = self.event_queue.get_nowait()
            except queue.Empty:
                break

            etype = evt.get("type")
            if etype == "log":
                self.all_log_records.append(evt)
                self._render_logs()
            elif etype == "status":
                self.var_ws_status.set(str(evt.get("status", "")).replace("_", " ").title())
            elif etype == "engine_status":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_status_vars:
                    self._set_pipeline_status(eng, str(evt.get("status", "")), "", "—")
                needs_redraw = True
            elif etype == "engine_progress":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_prog_vars:
                    pct = float(evt.get("progress", 0.0))
                    op = str(evt.get("operation", ""))
                    prog_label = f"{pct:.0f}% {op}".strip()
                    self.engine_prog_vars[eng].set(prog_label)
                    self.live_progress_text[eng] = prog_label
                    if time.monotonic() - self._last_prog_redraw >= 0.45:
                        self._last_prog_redraw = time.monotonic()
                        needs_redraw = True
            elif etype == "observation_batch":
                if time.monotonic() - self._last_prog_redraw >= 0.35:
                    self._last_prog_redraw = time.monotonic()
                    needs_redraw = True
            elif etype == "engine_complete":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_status_vars:
                    dur = evt.get("elapsed_seconds")
                    dur_s = f"{dur:.2f}s" if dur is not None else "—"
                    if evt.get("error"):
                        self.engine_err_map[eng] = str(evt["error"])
                    self._set_pipeline_status(eng, str(evt.get("status", "")), "100%" if evt.get("status") == "completed" else "", dur_s)
                if self.active_experiment_id:
                    res = self.storage.get_engine_results(self.active_experiment_id)
                    done_tasks = sum(1 for r in res if r["status"] in ("completed", "failed", "not_integrated", "cancelled"))
                    self.var_ws_completed.set(f"{done_tasks}/{len(res)}")
                needs_redraw = True
            elif etype == "tfs_update":
                stats = evt.get("stats") or {}
                if stats.get("valid") and stats.get("tfs") is not None:
                    self.var_ws_tfs.set(f"TFS: {stats['tfs']:.3f}")
                else:
                    self.var_ws_tfs.set(f"TFS: {stats.get('verdict', 'Withheld')}")
                needs_redraw = True
            elif etype == "audit_complete":
                exp_id = evt.get("experiment_id")
                if exp_id:
                    self.load_experiment_into_workspace(str(exp_id))
                self._refresh_history_table()
                needs_redraw = True

        if needs_redraw:
            self._refresh_plot()

        self.root.after(100, self._poll_queue)

    def run(self) -> None:
        self.root.mainloop()
