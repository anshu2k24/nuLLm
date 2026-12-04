"""nuLLm Desktop Scientific Audit Platform — Strict 2-Color Black & White Low-Level UI.

Design:
- Pure monochrome black (#000000) & white (#FFFFFF) low-level scientific instrument UI.
- Colored curves/bars are used ONLY inside the Matplotlib plotting canvas.
- Compact Audit Mode dropdown (Mode A: Target Only / Mode B: Target + Oracle).
- Full dark Combobox + Listbox popup styling so Windows dropdowns stay pure black & white.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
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
    INPUT_BG,
    LAYOUT_CHOICES,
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


class NuLLMDesktopApp:
    """Monochrome low-level scientific desktop application embedding Matplotlib."""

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
        self.readiness_labels: Dict[str, tk.Label] = {}

        self.root = tk.Tk()
        self.root.title("nuLLm :: Machine Unlearning Audit Instrument")
        self.root.geometry("1440x880")
        self.root.minsize(1140, 720)
        self.root.configure(bg=WINDOW_BG)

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

    def _configure_ttk_styles(self) -> None:
        # Ensure Windows Combobox popup Listbox uses pure black & white (fixes white dropdown bug)
        self.root.option_add("*TCombobox*Listbox*Background", "#000000")
        self.root.option_add("*TCombobox*Listbox*Foreground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox*selectBackground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox*selectForeground", "#000000")
        self.root.option_add("*TCombobox*Listbox*Font", ("Consolas", 9))

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background=WINDOW_BG, foreground=TEXT_COLOR, font=("Consolas", 9))
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("Dark.TFrame", background=WINDOW_BG)
        style.configure("Panel.TLabelframe", background=PANEL_BG, foreground=TEXT_COLOR, bordercolor=BORDER_COLOR, relief="solid")
        style.configure("Panel.TLabelframe.Label", background=PANEL_BG, foreground=TEXT_COLOR, font=("Consolas", 8, "bold"))
        style.configure("Panel.TLabel", background=PANEL_BG, foreground=TEXT_COLOR, font=("Consolas", 8))
        style.configure("Muted.TLabel", background=PANEL_BG, foreground=MUTED_TEXT, font=("Consolas", 8))
        style.configure("TCheckbutton", background=PANEL_BG, foreground=TEXT_COLOR, font=("Consolas", 8))
        style.map("TCheckbutton", background=[("active", PANEL_BG)], foreground=[("active", "#FFFFFF")])

        # Strict black & white Combobox styling (closed state + readonly + focus)
        style.configure(
            "Dark.TCombobox",
            fieldbackground="#000000",
            background="#000000",
            foreground="#FFFFFF",
            arrowcolor="#FFFFFF",
            bordercolor="#666666",
            lightcolor="#666666",
            darkcolor="#666666",
            insertcolor="#FFFFFF",
            selectbackground="#000000",
            selectforeground="#FFFFFF",
            padding=(6, 3),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", "#000000"), ("disabled", "#000000"), ("focus", "#000000")],
            background=[("active", "#1A1A1A"), ("readonly", "#000000"), ("pressed", "#1A1A1A")],
            foreground=[("readonly", "#FFFFFF"), ("disabled", "#666666"), ("focus", "#FFFFFF")],
            selectbackground=[("readonly", "#000000")],
            selectforeground=[("readonly", "#FFFFFF")],
            bordercolor=[("focus", "#FFFFFF"), ("active", "#FFFFFF")],
            arrowcolor=[("disabled", "#666666"), ("active", "#FFFFFF")],
        )

        # Low-level monochrome buttons (Primary = inverted white on black; Subtle = black with white border)
        style.configure(
            "Primary.TButton",
            background="#FFFFFF",
            foreground="#000000",
            bordercolor="#FFFFFF",
            lightcolor="#FFFFFF",
            darkcolor="#FFFFFF",
            font=("Consolas", 8, "bold"),
            padding=(10, 4),
            relief="flat",
        )
        style.map(
            "Primary.TButton",
            background=[("active", "#D4D4D4"), ("disabled", "#222222")],
            foreground=[("disabled", "#666666")],
        )
        style.configure(
            "Subtle.TButton",
            background="#000000",
            foreground="#FFFFFF",
            bordercolor="#666666",
            lightcolor="#666666",
            darkcolor="#666666",
            font=("Consolas", 8),
            padding=(8, 4),
            relief="solid",
        )
        style.map(
            "Subtle.TButton",
            background=[("active", "#1A1A1A"), ("disabled", "#000000")],
            bordercolor=[("active", "#FFFFFF")],
            foreground=[("disabled", "#555555")],
        )

        style.configure(
            "Treeview",
            background="#000000",
            fieldbackground="#000000",
            foreground="#FFFFFF",
            bordercolor="#555555",
            rowheight=22,
            font=("Consolas", 8),
        )
        style.map("Treeview", background=[("selected", "#FFFFFF")], foreground=[("selected", "#000000")])
        style.configure(
            "Treeview.Heading",
            background="#0A0A0A",
            foreground="#FFFFFF",
            bordercolor="#555555",
            font=("Consolas", 8, "bold"),
        )
        style.configure("Vertical.TScrollbar", background="#111111", troughcolor="#000000", bordercolor="#444444", arrowcolor="#FFFFFF")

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
        self.var_precision = tk.StringVar(value="auto")
        self.var_device = tk.StringVar(value="auto")
        self.var_cpu_workers = tk.IntVar(value=4)
        self.var_gpu_conc = tk.IntVar(value=1)
        self.var_util_thresh = tk.DoubleVar(value=0.80)
        self.var_min_patients = tk.IntVar(value=10)
        self.var_attack_budget = tk.IntVar(value=50)
        self.var_relearn_steps = tk.IntVar(value=50)

        self.var_ws_exp = tk.StringVar(value="NONE")
        self.var_ws_mode = tk.StringVar(value="TARGET+ORACLE")
        self.var_ws_status = tk.StringVar(value="IDLE")
        self.var_ws_elapsed = tk.StringVar(value="00:00")
        self.var_ws_completed = tk.StringVar(value="0/0")
        self.var_ws_tfs = tk.StringVar(value="TFS: --")

        hw_str = (
            f"GPU:{self.sys_info['gpu_name']}({self.sys_info['vram_gb']}GB)"
            if self.sys_info["cuda_available"]
            else f"CPU:{self.sys_info['cpu_count']}c RAM:{self.sys_info['ram_gb'] or '?'}GB"
        )
        self.var_hw_info = tk.StringVar(value=hw_str)

        self.var_graph = tk.StringVar(value="Ranking")
        self.var_layout = tk.StringVar(value="2x2 (4 Graphs)")
        self.var_mpl_style = tk.StringVar(value="dark_background")
        self.var_theme = tk.StringVar(value="Monochrome Black")
        self.var_model_filter = tk.StringVar(value="All")
        self.var_fact_filter = tk.StringVar(value="All")
        self.var_hover_info = tk.StringVar(value="x=--  y=--")

        self.var_log_engine = tk.StringVar(value="All")
        self.var_log_level = tk.StringVar(value="ALL")

        for eng in ENGINES:
            self.engine_check_vars[eng] = tk.BooleanVar(value=True)
            self.engine_status_vars[eng] = tk.StringVar(value="QUEUED")
            self.engine_dur_vars[eng] = tk.StringVar(value="--")
            self.engine_prog_vars[eng] = tk.StringVar(value="")

    def _build_shell(self) -> None:
        topbar = tk.Frame(self.root, bg="#000000", height=38, highlightbackground=BORDER_COLOR, highlightthickness=1)
        topbar.pack(side=tk.TOP, fill=tk.X)

        left_brand = tk.Frame(topbar, bg="#000000")
        left_brand.pack(side=tk.LEFT, padx=10, pady=5)
        tk.Label(left_brand, text="nuLLm", bg="#000000", fg="#FFFFFF", font=("Consolas", 11, "bold")).pack(side=tk.LEFT)
        tk.Label(left_brand, text=" :: UNLEARNING AUDIT INSTRUMENT", bg="#000000", fg=MUTED_TEXT, font=("Consolas", 9)).pack(side=tk.LEFT)

        nav_frame = tk.Frame(topbar, bg="#000000")
        nav_frame.pack(side=tk.LEFT, padx=18)
        self.nav_buttons: Dict[str, tk.Button] = {}
        for key, label in [
            ("setup", "[1] SETUP"),
            ("config", "[2] CONFIG"),
            ("workspace", "[3] WORKSPACE"),
            ("history", "[4] HISTORY"),
        ]:
            btn = tk.Button(
                nav_frame, text=label, bg="#000000", fg="#FFFFFF",
                activebackground="#FFFFFF", activeforeground="#000000",
                relief=tk.SOLID, bd=1, font=("Consolas", 8, "bold"), padx=9, pady=2,
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(side=tk.LEFT, padx=3)
            self.nav_buttons[key] = btn

        tk.Label(topbar, textvariable=self.var_hw_info, bg="#000000", fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT, padx=10)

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
                btn.configure(bg="#FFFFFF", fg="#000000")
            else:
                btn.configure(bg="#000000", fg="#FFFFFF")
        self.pages[key].pack(fill=tk.BOTH, expand=True)
        if key == "config":
            self._refresh_readiness_badges()
        elif key == "history":
            self._refresh_history_table()
        elif key == "workspace":
            self._refresh_plot()

    # =========================================================================
    # PAGE 1: COMPACT AUDIT MODE DROPDOWN, MODEL PATHS & VALIDATION
    # =========================================================================
    def _build_page_setup(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=WINDOW_BG)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=22, pady=14)

        tk.Label(wrapper, text="nuLLm // MACHINE UNLEARNING SCIENTIFIC AUDIT", bg=WINDOW_BG, fg="#FFFFFF", font=("Consolas", 12, "bold")).pack(anchor="w")
        tk.Label(
            wrapper,
            text="Evaluate residual information, privacy leakage, and utility degradation in read-only checkpoints.",
            bg=WINDOW_BG, fg=MUTED_TEXT, font=("Consolas", 8),
        ).pack(anchor="w", pady=(2, 10))

        # Audit Mode Dropdown Bar (no bulky cards)
        mode_bar = tk.Frame(wrapper, bg=PANEL_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=8)
        mode_bar.pack(fill=tk.X, pady=(0, 10))

        tk.Label(mode_bar, text="AUDIT MODE:", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(side=tk.LEFT)
        self.mode_combo = ttk.Combobox(
            mode_bar,
            textvariable=self.var_audit_mode_label,
            state="readonly",
            width=30,
            values=list(AUDIT_MODE_LABELS.values()),
            style="Dark.TCombobox",
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(10, 14))
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_combo_selected)

        tk.Label(mode_bar, textvariable=self.var_mode_desc, bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8), anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Model Paths & Dataset Panel
        paths_card = tk.Frame(wrapper, bg=PANEL_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        paths_card.pack(fill=tk.X, pady=(0, 10))

        hdr_row = tk.Frame(paths_card, bg=PANEL_BG)
        hdr_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(hdr_row, text="CHECKPOINT & DATASET PATHS (READ-ONLY)", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(side=tk.LEFT)
        self.chk_orig_target = ttk.Checkbutton(
            hdr_row,
            text="Advanced: Include Original Target Checkpoint (3-model Utility Gate TFS)",
            variable=self.var_include_orig_target,
            command=self._on_mode_or_paths_changed,
        )
        self.chk_orig_target.pack(side=tk.RIGHT)

        self.row_audit_model = self._make_path_input_row(paths_card, "Model Under Audit", self.var_audit_model_path, is_file=False)
        self.row_oracle_model = self._make_path_input_row(paths_card, "Oracle Reference", self.var_oracle_path, is_file=False)
        self.row_orig_target = self._make_path_input_row(paths_card, "Original Target Ckpt", self.var_orig_target_path, is_file=False)
        self.row_dataset = self._make_path_input_row(paths_card, "Dataset JSON Path", self.var_dataset_path, is_file=True)

        # Validation Checklist Box
        val_box = tk.Frame(wrapper, bg=PANEL_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        val_box.pack(fill=tk.BOTH, expand=True)

        top_val = tk.Frame(val_box, bg=PANEL_BG)
        top_val.pack(fill=tk.X, pady=(0, 6))
        tk.Label(top_val, text="VALIDATION CHECKLIST", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(side=tk.LEFT)

        btns_val = tk.Frame(top_val, bg=PANEL_BG)
        btns_val.pack(side=tk.RIGHT)
        ttk.Button(btns_val, text="VALIDATE SETUP", style="Subtle.TButton", command=self._on_validate_setup).pack(side=tk.LEFT, padx=(0, 8))
        self.btn_to_config = ttk.Button(
            btns_val, text="CONFIGURE AUDIT >>", style="Primary.TButton",
            command=lambda: self.show_page("config"), state=tk.DISABLED,
        )
        self.btn_to_config.pack(side=tk.LEFT)

        self.txt_validation = tk.Text(
            val_box, height=11, bg=INPUT_BG, fg=TEXT_COLOR,
            highlightbackground=BORDER_COLOR, highlightthickness=1, relief=tk.FLAT,
            font=("Consolas", 9), state=tk.DISABLED, padx=8, pady=6,
        )
        self.txt_validation.pack(fill=tk.BOTH, expand=True)
        self.txt_validation.tag_configure("ok", foreground="#FFFFFF")
        self.txt_validation.tag_configure("err", foreground="#FFFFFF", font=("Consolas", 9, "bold"))
        self.txt_validation.tag_configure("warn", foreground="#A0A0A0")
        self.txt_validation.tag_configure("head", foreground="#FFFFFF", font=("Consolas", 9, "bold"))

    def _on_mode_combo_selected(self, _evt: Any = None) -> None:
        key = MODE_LABEL_TO_KEY.get(self.var_audit_mode_label.get(), AUDIT_MODE_TARGET_ORACLE)
        self._select_mode(key)

    def _select_mode(self, mode_val: str) -> None:
        self.var_audit_mode.set(mode_val)
        self.var_audit_mode_label.set(AUDIT_MODE_LABELS.get(mode_val, AUDIT_MODE_LABELS[AUDIT_MODE_TARGET_ORACLE]))
        self._on_mode_or_paths_changed()

    def _make_path_input_row(self, parent: tk.Frame, title: str, var: tk.StringVar, is_file: bool) -> Dict[str, Any]:
        row = tk.Frame(parent, bg=PANEL_BG)
        row.pack(fill=tk.X, pady=3)
        tk.Label(row, text=title, width=22, anchor="w", bg=PANEL_BG, fg=TEXT_COLOR, font=("Consolas", 8, "bold")).pack(side=tk.LEFT)
        entry = tk.Entry(
            row, textvariable=var, bg=INPUT_BG, fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR, relief=tk.FLAT,
            highlightbackground=BORDER_COLOR, highlightcolor=BORDER_ACTIVE, highlightthickness=1,
            font=("Consolas", 9),
        )
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=3, padx=(6, 6))
        var.trace_add("write", lambda *_a: self._invalidate_validation())
        ttk.Button(row, text="BROWSE", style="Subtle.TButton", command=lambda: self._browse_path(var, is_file)).pack(side=tk.LEFT, padx=(0, 6))
        status_lbl = tk.Label(row, text="[PENDING]", width=11, anchor="e", bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8))
        status_lbl.pack(side=tk.RIGHT)
        return {"frame": row, "status": status_lbl}

    def _invalidate_validation(self) -> None:
        self.validated_ok = False
        if hasattr(self, "btn_to_config"):
            self.btn_to_config.configure(state=tk.DISABLED)
        if hasattr(self, "btn_start_audit"):
            self.btn_start_audit.configure(state=tk.DISABLED)

    def _on_mode_or_paths_changed(self) -> None:
        self._apply_mode_visibility()
        self._invalidate_validation()

    def _apply_mode_visibility(self) -> None:
        mode = self.var_audit_mode.get()
        if mode == AUDIT_MODE_TARGET_ONLY:
            self.var_mode_desc.set("Target-only evaluation; Oracle Excess Leakage and TFS marked unavailable.")
        else:
            self.var_mode_desc.set("Compares Model Under Audit against Oracle Reference baseline.")

        for r in (self.row_audit_model, self.row_oracle_model, self.row_orig_target, self.row_dataset):
            r["frame"].pack_forget()

        self.row_audit_model["frame"].pack(fill=tk.X, pady=3)
        if mode == AUDIT_MODE_TARGET_ORACLE:
            self.chk_orig_target.configure(state=tk.NORMAL)
            self.row_oracle_model["frame"].pack(fill=tk.X, pady=3)
            if self.var_include_orig_target.get():
                self.row_orig_target["frame"].pack(fill=tk.X, pady=3)
        else:
            self.var_include_orig_target.set(False)
            self.chk_orig_target.configure(state=tk.DISABLED)
        self.row_dataset["frame"].pack(fill=tk.X, pady=3)

    def _browse_path(self, var: tk.StringVar, is_file: bool) -> None:
        chosen = filedialog.askopenfilename(filetypes=[("JSON", "*.json")]) if is_file else filedialog.askdirectory()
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
                    id="target", role="target", label="Original Target Checkpoint",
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
            "Original Target Checkpoint": self.row_orig_target["status"],
        }
        for mv in res["models"]:
            self.txt_validation.insert(tk.END, f"{mv.label.upper()}\n", "head")
            for chk in mv.checks:
                tag = "ok" if chk.passed and chk.severity == "info" else ("warn" if chk.severity == "warning" else "err")
                prefix = "[VALID]" if chk.passed else "[ERROR]"
                self.txt_validation.insert(tk.END, f"  {prefix} {chk.item} -- {chk.detail}\n", tag)
            if mv.checkpoint_hash:
                self.txt_validation.insert(tk.END, f"  [HASH ] {mv.checkpoint_hash} ({mv.total_size_mb} MB)\n", "ok")
            lbl = row_map.get(mv.label)
            if lbl:
                lbl.configure(text="[VALID]" if mv.valid else "[ERROR]", fg="#FFFFFF" if mv.valid else "#A0A0A0")

        ds_val = res["dataset"]
        self.txt_validation.insert(tk.END, "\nDATASET\n", "head")
        for chk in ds_val.checks:
            tag = "ok" if chk.passed else "err"
            prefix = "[VALID]" if chk.passed else "[ERROR]"
            self.txt_validation.insert(tk.END, f"  {prefix} {chk.item} -- {chk.detail}\n", tag)
        self.row_dataset["status"].configure(text="[VALID]" if ds_val.valid else "[ERROR]", fg="#FFFFFF" if ds_val.valid else "#A0A0A0")

        self.txt_validation.insert(tk.END, "\nSYSTEM\n", "head")
        self.txt_validation.insert(tk.END, f"  [INFO ] {self.var_hw_info.get()} | PyTorch {self.sys_info['torch_version']}\n", "ok")
        self.txt_validation.configure(state=tk.DISABLED)

        self.validated_ok = bool(res["all_models_valid"] and res["dataset_valid"])
        self.btn_to_config.configure(state=tk.NORMAL if self.validated_ok else tk.DISABLED)
        if hasattr(self, "btn_start_audit"):
            self.btn_start_audit.configure(state=tk.NORMAL if self.validated_ok else tk.DISABLED)

    # =========================================================================
    # PAGE 2: ENGINE CONFIGURATION
    # =========================================================================
    def _build_page_config(self, parent: tk.Frame) -> None:
        wrapper = tk.Frame(parent, bg=WINDOW_BG)
        wrapper.pack(fill=tk.BOTH, expand=True, padx=22, pady=14)

        tk.Label(wrapper, text="AUDIT CONFIGURATION // ENGINES & CONCURRENCY", bg=WINDOW_BG, fg="#FFFFFF", font=("Consolas", 11, "bold")).pack(anchor="w")
        tk.Label(wrapper, text="Select Member 2 evaluation engines and execution limits.", bg=WINDOW_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(anchor="w", pady=(2, 10))

        cols = tk.Frame(wrapper, bg=WINDOW_BG)
        cols.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(cols, bg=PANEL_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        ehdr = tk.Frame(left_col, bg=PANEL_BG)
        ehdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(ehdr, text="EVALUATION ENGINES", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(side=tk.LEFT)
        ttk.Button(ehdr, text="RECOMMENDED", style="Subtle.TButton", command=self._select_recommended_engines).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ehdr, text="NONE", style="Subtle.TButton", command=lambda: self._set_all_engines(False)).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ehdr, text="ALL", style="Subtle.TButton", command=lambda: self._set_all_engines(True)).pack(side=tk.RIGHT)

        for eng in ENGINES:
            row = tk.Frame(left_col, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=10, pady=6)
            row.pack(fill=tk.X, pady=3)
            top = tk.Frame(row, bg=CARD_BG)
            top.pack(fill=tk.X)
            tk.Checkbutton(
                top, text=ENGINE_LABELS[eng], variable=self.engine_check_vars[eng],
                bg=CARD_BG, fg="#FFFFFF", selectcolor="#000000",
                activebackground=CARD_BG, activeforeground="#FFFFFF",
                font=("Consolas", 9, "bold"), command=self._refresh_readiness_badges,
            ).pack(side=tk.LEFT)

            r_lbl = tk.Label(top, text="[CHECKING]", bg=CARD_BG, fg=MUTED_TEXT, font=("Consolas", 8, "bold"))
            r_lbl.pack(side=tk.RIGHT)
            self.readiness_labels[eng] = r_lbl

            tk.Label(row, text=ENGINE_DESCRIPTIONS[eng], bg=CARD_BG, fg=MUTED_TEXT, font=("Consolas", 8), anchor="w").pack(fill=tk.X, pady=(2, 0))

        right_col = tk.Frame(cols, bg=PANEL_BG, width=360, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=12, pady=10)
        right_col.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right_col.pack_propagate(False)

        tk.Label(right_col, text="RUNTIME PARAMETERS", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(anchor="w", pady=(0, 8))

        self._cfg_entry(right_col, "Experiment Name", self.var_exp_name)
        self._cfg_combo(right_col, "Precision", self.var_precision, ["auto", "bf16", "fp16", "fp32"])
        self._cfg_combo(right_col, "Device", self.var_device, ["auto", "cuda", "cpu"])
        self._cfg_entry(right_col, "Max CPU Workers", self.var_cpu_workers)
        self._cfg_entry(right_col, "Max GPU Concurrency", self.var_gpu_conc)
        self._cfg_entry(right_col, "Utility Retention Gate (0-1)", self.var_util_thresh)
        self._cfg_entry(right_col, "Min Forget Patients (TFS)", self.var_min_patients)
        self._cfg_entry(right_col, "Attack Query Budget", self.var_attack_budget)
        self._cfg_entry(right_col, "Relearning Steps", self.var_relearn_steps)

        actions = tk.Frame(right_col, bg=PANEL_BG)
        actions.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        ttk.Button(actions, text="<< BACK", style="Subtle.TButton", command=lambda: self.show_page("setup")).pack(side=tk.LEFT)
        self.btn_start_audit = ttk.Button(
            actions, text="START AUDIT", style="Primary.TButton",
            command=self._on_start_audit, state=tk.DISABLED,
        )
        self.btn_start_audit.pack(side=tk.RIGHT)

    def _cfg_entry(self, parent: tk.Frame, label: str, var: tk.Variable) -> None:
        tk.Label(parent, text=label, bg=PANEL_BG, fg=TEXT_COLOR, font=("Consolas", 8)).pack(anchor="w", pady=(4, 1))
        tk.Entry(
            parent, textvariable=var, bg=INPUT_BG, fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR, relief=tk.FLAT,
            highlightbackground=BORDER_COLOR, highlightcolor=BORDER_ACTIVE, highlightthickness=1,
            font=("Consolas", 9),
        ).pack(fill=tk.X, ipady=3)

    def _cfg_combo(self, parent: tk.Frame, label: str, var: tk.StringVar, values: List[str]) -> None:
        tk.Label(parent, text=label, bg=PANEL_BG, fg=TEXT_COLOR, font=("Consolas", 8)).pack(anchor="w", pady=(4, 1))
        ttk.Combobox(parent, textvariable=var, state="readonly", values=values, style="Dark.TCombobox").pack(fill=tk.X)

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
            st = readiness[eng]["status"]
            cmode = readiness[eng]["compute_mode"].upper()
            lbl.configure(text=f"[{st} | {cmode}]", fg="#FFFFFF" if st == "READY" else MUTED_TEXT)

    # =========================================================================
    # PAGE 3: LIVE WORKSPACE (BLACK & WHITE SHELL + COLORED MATPLOTLIB SERIES)
    # =========================================================================
    def _build_page_workspace(self, parent: tk.Frame) -> None:
        status_bar = tk.Frame(parent, bg=PANEL_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=8, pady=4)
        status_bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(6, 4))

        for title, var in [
            ("EXP:", self.var_ws_exp),
            ("MODE:", self.var_ws_mode),
            ("STATUS:", self.var_ws_status),
            ("ELAPSED:", self.var_ws_elapsed),
            ("DONE:", self.var_ws_completed),
            ("SCORE:", self.var_ws_tfs),
        ]:
            tk.Label(status_bar, text=title, bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.LEFT, padx=(6, 2))
            tk.Label(status_bar, textvariable=var, bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 9, "bold")).pack(side=tk.LEFT, padx=(0, 8))

        mid = tk.Frame(parent, bg=WINDOW_BG)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=2)

        left_col = tk.Frame(mid, bg=PANEL_BG, width=295, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=8, pady=8)
        left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_col.pack_propagate(False)

        tk.Label(left_col, text="PIPELINE", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 8, "bold")).pack(anchor="w", pady=(0, 4))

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
            r = tk.Frame(left_col, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=6, pady=3, cursor="hand2")
            r.pack(fill=tk.X, pady=2)
            top = tk.Frame(r, bg=CARD_BG)
            top.pack(fill=tk.X)
            name_lbl = tk.Label(top, text=ENGINE_LABELS[eng], bg=CARD_BG, fg="#FFFFFF", font=("Consolas", 8, "bold"))
            name_lbl.pack(side=tk.LEFT)
            st_lbl = tk.Label(top, textvariable=self.engine_status_vars[eng], bg=CARD_BG, fg=MUTED_TEXT, font=("Consolas", 8, "bold"))
            st_lbl.pack(side=tk.RIGHT)
            self.pipeline_rows[eng] = st_lbl

            bot = tk.Frame(r, bg=CARD_BG)
            bot.pack(fill=tk.X)
            tk.Label(bot, textvariable=self.engine_prog_vars[eng], bg=CARD_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.LEFT)
            tk.Label(bot, textvariable=self.engine_dur_vars[eng], bg=CARD_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT)

            for widget in (r, top, bot, name_lbl, st_lbl):
                widget.bind("<Button-1>", lambda _e, g=eng_to_graph[eng], ekey=eng: self._on_pipeline_row_clicked(ekey, g))

        gbox = ttk.LabelFrame(left_col, text="PLOT CONTROLS", style="Panel.TLabelframe", padding=6)
        gbox.pack(fill=tk.X, pady=(8, 6))

        for lbl, var, vals in [
            ("Layout", self.var_layout, list(LAYOUT_CHOICES.keys())),
            ("Focused Graph", self.var_graph, [label for _, label in GRAPH_CHOICES]),
            ("Style", self.var_mpl_style, ["dark_background", "bmh", "ggplot", "default"]),
            ("Theme", self.var_theme, list(THEMES.keys())),
            ("Model Filter", self.var_model_filter, ["All", "unlearned", "oracle", "target"]),
            ("Fact Filter", self.var_fact_filter, list(FACT_CATEGORIES)),
        ]:
            ttk.Label(gbox, text=lbl, style="Panel.TLabel").pack(anchor="w")
            cb = ttk.Combobox(gbox, textvariable=var, state="readonly", values=vals, style="Dark.TCombobox")
            cb.pack(fill=tk.X, pady=(1, 3))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())
            if lbl == "Model Filter":
                self.ws_model_filter_combo = cb

        act = tk.Frame(left_col, bg=PANEL_BG)
        act.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        r1 = tk.Frame(act, bg=PANEL_BG)
        r1.pack(fill=tk.X, pady=2)
        ttk.Button(r1, text="STOP", style="Subtle.TButton", command=self._on_stop_audit).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(r1, text="DRAW", style="Subtle.TButton", command=self._refresh_plot).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))
        r2 = tk.Frame(act, bg=PANEL_BG)
        r2.pack(fill=tk.X, pady=2)
        ttk.Button(r2, text="EXPORT", style="Primary.TButton", command=self._on_export).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(r2, text="EXIT", style="Subtle.TButton", command=self.root.destroy).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        # Right Matplotlib Canvas
        canvas_host = tk.Frame(mid, bg="#000000", highlightbackground=BORDER_COLOR, highlightthickness=1)
        canvas_host.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.plotter = AuditPlotter()
        self.canvas = FigureCanvasTkAgg(self.plotter.figure, master=canvas_host)
        self.canvas.get_tk_widget().configure(bg="#000000", highlightthickness=0)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tb_bar = tk.Frame(canvas_host, bg="#000000", highlightbackground=BORDER_COLOR, highlightthickness=1)
        tb_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb_bar, pack_toolbar=False)
        self.toolbar.config(background="#000000")
        for child in self.toolbar.winfo_children():
            try:
                if isinstance(child, (tk.Button, tk.Checkbutton)):
                    child.config(background="#FFFFFF", activebackground="#D4D4D4", relief=tk.FLAT)
                else:
                    child.config(background="#000000", foreground="#FFFFFF")
            except Exception:
                pass
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, padx=4)
        tk.Label(tb_bar, textvariable=self.var_hover_info, bg="#000000", fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT, padx=8)
        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_hover)

        # Bottom Panel: Timestamped Live Event Log
        log_panel = tk.Frame(parent, bg=PANEL_BG, height=120, highlightbackground=BORDER_COLOR, highlightthickness=1, padx=8, pady=4)
        log_panel.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(2, 6))
        log_panel.pack_propagate(False)

        lhdr = tk.Frame(log_panel, bg=PANEL_BG)
        lhdr.pack(fill=tk.X)
        tk.Label(lhdr, text="EVENT LOG", bg=PANEL_BG, fg="#FFFFFF", font=("Consolas", 8, "bold")).pack(side=tk.LEFT)

        tk.Label(lhdr, text="LEVEL:", bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT, padx=(6, 2))
        cb_sev = ttk.Combobox(lhdr, textvariable=self.var_log_level, state="readonly", width=10, values=["ALL", "INFO", "WARNING", "ERROR"], style="Dark.TCombobox")
        cb_sev.pack(side=tk.RIGHT)
        cb_sev.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())

        tk.Label(lhdr, text="ENGINE:", bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8)).pack(side=tk.RIGHT, padx=(6, 2))
        cb_eng = ttk.Combobox(lhdr, textvariable=self.var_log_engine, state="readonly", width=16, values=["All", "system"] + list(ENGINES), style="Dark.TCombobox")
        cb_eng.pack(side=tk.RIGHT)
        cb_eng.bind("<<ComboboxSelected>>", lambda _e: self._render_logs())

        self.txt_logs = tk.Text(log_panel, bg=INPUT_BG, fg=TEXT_COLOR, relief=tk.FLAT, font=("Consolas", 8), state=tk.DISABLED)
        self.txt_logs.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.txt_logs.tag_configure("ERROR", foreground="#FFFFFF", font=("Consolas", 8, "bold"))
        self.txt_logs.tag_configure("WARNING", foreground="#A0A0A0")
        self.txt_logs.tag_configure("INFO", foreground="#FFFFFF")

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
        wrapper.pack(fill=tk.BOTH, expand=True, padx=22, pady=14)

        hdr = tk.Frame(wrapper, bg=WINDOW_BG)
        hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(hdr, text="EXPERIMENT HISTORY & REPORTS", bg=WINDOW_BG, fg="#FFFFFF", font=("Consolas", 11, "bold")).pack(side=tk.LEFT)
        ttk.Button(hdr, text="REFRESH", style="Subtle.TButton", command=self._refresh_history_table).pack(side=tk.RIGHT)

        cols = ("id", "name", "mode", "status", "models", "tfs", "created")
        self.history_tree = ttk.Treeview(wrapper, columns=cols, show="headings", selectmode="extended", height=12)
        for c, w, title in [
            ("id", 100, "ID"),
            ("name", 200, "NAME"),
            ("mode", 150, "MODE"),
            ("status", 100, "STATUS"),
            ("models", 220, "MODELS"),
            ("tfs", 140, "TFS / VERDICT"),
            ("created", 190, "CREATED"),
        ]:
            self.history_tree.heading(c, text=title)
            self.history_tree.column(c, width=w)
        self.history_tree.pack(fill=tk.BOTH, expand=True)

        btns = tk.Frame(wrapper, bg=WINDOW_BG)
        btns.pack(fill=tk.X, pady=(8, 8))
        ttk.Button(btns, text="REOPEN IN WORKSPACE", style="Primary.TButton", command=self._on_reopen_selected).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="COMPARE SELECTED (2)", style="Subtle.TButton", command=self._on_compare_selected).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="EXPORT JSON / CSV / MD / PDF", style="Subtle.TButton", command=self._on_export_selected).pack(side=tk.LEFT)

        self.txt_compare = tk.Text(
            wrapper, height=9, bg=INPUT_BG, fg=TEXT_COLOR,
            highlightbackground=BORDER_COLOR, highlightthickness=1, relief=tk.FLAT,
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
            tfs_val = f"{stats['tfs']:.3f}" if stats.get("valid") and stats.get("tfs") is not None else stats.get("verdict", "--")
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
        self.txt_compare.insert(tk.END, f"COMPARISON: {e1['name']} ({e1['id']})  vs  {e2['name']} ({e2['id']})\n")
        self.txt_compare.insert(tk.END, f"{'Model/Engine':<28} {'Exp1 Status':<16} {'Exp2 Status':<16} {'Exp1 Metrics':<28} {'Exp2 Metrics'}\n")
        self.txt_compare.insert(tk.END, "-" * 115 + "\n")
        for key in sorted(set(r1) | set(r2)):
            a, b = r1.get(key), r2.get(key)
            sa = a["status"] if a else "--"
            sb = b["status"] if b else "--"
            ma = str(a["metrics"])[:26] if a and a["metrics"] else "--"
            mb = str(b["metrics"])[:26] if b and b["metrics"] else "--"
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
            messagebox.showerror("Validation Required", "Validate all required paths before starting.")
            return

        selected_engines = [e for e in ENGINES if self.engine_check_vars[e].get()]
        if not selected_engines:
            messagebox.showwarning("Engines", "Select at least one evaluation engine.")
            return

        specs = self._build_model_specs_from_ui()
        ds_path = self.var_dataset_path.get().strip()
        mode = self.var_audit_mode.get()

        self._save_current_settings()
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
            },
        )
        self.load_experiment_into_workspace(exp["id"])
        self.audit_start_mono = time.monotonic()
        self.var_ws_status.set("RUNNING")
        self.var_ws_tfs.set("TFS: PENDING")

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
        self.var_ws_status.set(exp["status"].upper())

        results = self.storage.get_engine_results(exp_id)
        done_tasks = sum(1 for r in results if r["status"] in ("completed", "failed", "not_integrated", "cancelled"))
        self.var_ws_completed.set(f"{done_tasks}/{len(results)}")
        self.engine_err_map.clear()

        for eng in ENGINES:
            rows = [r for r in results if r["engine"] == eng]
            if not rows:
                self._set_pipeline_status(eng, "skipped", "", "--")
                continue
            statuses = [r["status"] for r in rows]
            tot_dur = sum(float(r["elapsed_seconds"] or 0.0) for r in rows)
            dur_str = f"{tot_dur:.2f}s" if tot_dur > 0 else "--"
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
            self.var_ws_tfs.set(f"TFS: {tfs.get('verdict', 'WITHHELD')}")

        self.all_log_records = self.storage.get_logs(exp_id)
        self._render_logs()
        self._refresh_plot()

    def _set_pipeline_status(self, eng: str, status: str, prog: str, dur: str) -> None:
        self.engine_status_vars[eng].set(status.upper())
        self.engine_prog_vars[eng].set(prog)
        self.engine_dur_vars[eng].set(dur)
        lbl = self.pipeline_rows.get(eng)
        if lbl:
            lbl.configure(fg="#FFFFFF" if status in ("running", "completed", "failed") else MUTED_TEXT)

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
            self.txt_logs.insert(tk.END, f"[{ts_str}] [{row.get('engine', 'system')}] {row.get('message', '')}\n", lvl if lvl in ("ERROR", "WARNING") else "INFO")
        self.txt_logs.see(tk.END)
        self.txt_logs.configure(state=tk.DISABLED)

    def _on_canvas_hover(self, event: Any) -> None:
        if event.inaxes and event.xdata is not None and event.ydata is not None:
            self.var_hover_info.set(f"x={event.xdata:.3f}  y={event.ydata:.3f}")
        else:
            self.var_hover_info.set("x=--  y=--")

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
                self.var_ws_status.set(str(evt.get("status", "")).upper())
            elif etype == "engine_status":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_status_vars:
                    self._set_pipeline_status(eng, str(evt.get("status", "")), "", "--")
                needs_redraw = True
            elif etype == "engine_progress":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_prog_vars:
                    pct = float(evt.get("progress", 0.0))
                    op = str(evt.get("operation", ""))
                    self.engine_prog_vars[eng].set(f"{pct:.0f}% {op}".strip())
            elif etype == "observation_batch":
                needs_redraw = True
            elif etype == "engine_complete":
                eng = str(evt.get("engine", ""))
                if eng in self.engine_status_vars:
                    dur = evt.get("elapsed_seconds")
                    dur_s = f"{dur:.2f}s" if dur is not None else "--"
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
                    self.var_ws_tfs.set(f"TFS: {stats.get('verdict', 'WITHHELD')}")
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
