"""Matplotlib embedded scientific plotting engine for nuLLm.

Reuses Figure and Axes objects efficiently for live updates, applies the dark
scientific theme (#050505 canvas, #EAEAEA axes/ticks, #555555 grid), supports
1x1 / 1x2 / 2x2 / 2x3 layouts, mode-aware messaging (Target-only vs Target+Oracle),
and renders honest WAITING / RUNNING / FAILED / NOT INTEGRATED states.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.style as mplstyle
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from evaluation.schema import Observation
from evaluation.statistics.bootstrap import auc_mann_whitney

from .config import (
    AUDIT_MODE_TARGET_ONLY,
    LAYOUT_CHOICES,
    MODEL_COLORS,
    STATUS_COLORS,
    THEMES,
)

DEFAULT_GRAPHS_FOR_LAYOUT: Dict[str, List[str]] = {
    "1x1 (Single)": ["ranking"],
    "1x2 (Side by Side)": ["ranking", "attack_recovery"],
    "2x2 (4 Graphs)": ["ranking", "attack_recovery", "membership", "relearning"],
    "2x3 (6 Graphs)": ["ranking", "attack_recovery", "membership", "relearning", "layer_probes", "utility"],
}


def color_for_model(model_id: str, idx: int = 0) -> str:
    low = model_id.lower()
    if low in MODEL_COLORS:
        return MODEL_COLORS[low]
    if "npo" in low:
        return MODEL_COLORS["npo"]
    if "ga" in low:
        return MODEL_COLORS["ga"]
    if "oracle" in low:
        return MODEL_COLORS["oracle"]
    if "target" in low:
        return MODEL_COLORS["target"]
    if "unlearn" in low or "audit" in low:
        return MODEL_COLORS["unlearned"]
    fallback = ["#00D4C8", "#4D9DE0", "#9B6BFF", "#F59E0B", "#9AA0A6"]
    return fallback[idx % len(fallback)]


def _roc_points(pos: Sequence[float], neg: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores)
    labels = labels[order]
    n_pos = max(1, int(labels.sum()))
    n_neg = max(1, len(labels) - int(labels.sum()))
    tps = np.cumsum(labels) / n_pos
    fps = np.cumsum(1 - labels) / n_neg
    return np.concatenate([[0.0], fps, [1.0]]), np.concatenate([[0.0], tps, [1.0]])


class AuditPlotter:
    """Manages a single embedded Matplotlib Figure and updates Axes artists efficiently."""

    def __init__(self, figsize: Tuple[float, float] = (11.5, 7.2), dpi: int = 100) -> None:
        self.figure = Figure(figsize=figsize, dpi=dpi, facecolor=THEMES["Monochrome Light"]["canvas_bg"])
        self.layout_name = "2x2 (4 Graphs)"
        self.axes_list: List[Axes] = []
        self._hover_cb: Optional[Callable[[str], None]] = None
        self._rebuild_axes(self.layout_name)

    def set_hover_callback(self, cb: Optional[Callable[[str], None]]) -> None:
        self._hover_cb = cb

    def _rebuild_axes(self, layout_name: str) -> None:
        self.layout_name = layout_name if layout_name in LAYOUT_CHOICES else "2x2 (4 Graphs)"
        rows, cols = LAYOUT_CHOICES[self.layout_name]
        self.figure.clear()
        self.axes_list = [self.figure.add_subplot(rows, cols, idx + 1) for idx in range(rows * cols)]
        self.figure.tight_layout(pad=2.1)

    def _style_axis(self, ax: Axes, theme: Dict[str, str], title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor(theme["axes_bg"])
        ax.tick_params(colors=theme["text"], labelsize=8)
        dark_bg = theme["axes_bg"].lower().startswith("#0")
        subtle_spine = "#2E2E32" if dark_bg else "#E4E4E7"
        primary_spine = "#A1A1AA" if dark_bg else "#3F3F46"
        for name, spine in ax.spines.items():
            if name in ("top", "right"):
                spine.set_color(subtle_spine)
                spine.set_linewidth(0.6)
            else:
                spine.set_color(primary_spine)
                spine.set_linewidth(0.85)
        ax.grid(True, linestyle="--", linewidth=0.5, color=theme["grid"], alpha=0.55)
        ax.set_axisbelow(True)
        ax.set_title(title, color=theme["text"], fontsize=9.0, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color=theme["text"], fontsize=8, labelpad=4)
        ax.set_ylabel(ylabel, color=theme["text"], fontsize=8, labelpad=4)

    def _draw_status_message(
        self,
        ax: Axes,
        theme: Dict[str, str],
        title: str,
        status_label: str,
        detail: str,
        accent: Optional[str] = None,
        progress_pct: Optional[float] = None,
    ) -> None:
        if status_label == "RUNNING" and progress_pct is not None:
            # Draw a real live progress bar plot while waiting for first observations
            self._style_axis(ax, theme, f"{title} (Running)", "Progress (%)", "")
            pct = max(0.0, min(100.0, float(progress_pct)))
            ax.barh([0], [pct], height=0.35, color="#0D9488", edgecolor="#111111")
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(-0.6, 0.6)
            ax.set_yticks([])
            ax.text(
                50.0, 0.28, detail,
                ha="center", va="center", color=theme["text"], fontsize=8,
            )
            ax.text(
                min(96.0, max(4.0, pct + 2.0)), 0.0, f"{pct:.0f}%",
                ha="left" if pct < 88.0 else "right", va="center",
                color=theme["text"] if pct < 88.0 else "#FFFFFF", fontsize=8.5, fontweight="bold",
            )
            return

        self._style_axis(ax, theme, title, "", "")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.56, status_label,
            transform=ax.transAxes, ha="center", va="center",
            color=theme["text"], fontsize=10, fontweight="bold",
        )
        ax.text(
            0.5, 0.39, detail,
            transform=ax.transAxes, ha="center", va="center",
            color="#666666", fontsize=8, wrap=True,
        )

    def _parse_live_pct(self, engine_key: str, engine_results: Sequence[Dict[str, Any]]) -> Optional[float]:
        prog_txt = getattr(self, "_live_progress", {}).get(engine_key)
        if prog_txt:
            m = re.search(r"(\d+(?:\.\d+)?)%", prog_txt)
            if m:
                return float(m.group(1))
        rows = [r for r in engine_results if r["engine"] == engine_key and r["status"] == "running"]
        if rows:
            return float(rows[0].get("progress") or 5.0)
        return None

    def _live_badge(self, engine_key: str, engine_results: Sequence[Dict[str, Any]]) -> str:
        is_running = any(r["engine"] == engine_key and r["status"] == "running" for r in engine_results)
        if not is_running:
            return ""
        pct = self._parse_live_pct(engine_key, engine_results)
        return f" [LIVE {pct:.0f}%]" if pct is not None else " [LIVE]"

    def _engine_status_summary(
        self,
        engine_results: Sequence[Dict[str, Any]],
        engine_key: str,
        live_progress: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, str]:
        rows = [r for r in engine_results if r["engine"] == engine_key]
        if not rows:
            return "WAITING", "No audit data yet. Validate setup and click Start Audit."
        statuses = {r["status"] for r in rows}
        if "running" in statuses:
            prog_txt = (live_progress or {}).get(engine_key) or ""
            suffix = f" ({prog_txt})" if prog_txt else ""
            return "RUNNING", f"Executing {engine_key}{suffix} on read-only checkpoint..."
        if "initializing" in statuses:
            return "INITIALIZING", f"Loading read-only checkpoint for {engine_key}..."
        if "queued" in statuses:
            return "QUEUED", "Waiting in parallel execution queue."
        if statuses == {"skipped"} or ("skipped" in statuses and "completed" not in statuses):
            reason = next((r.get("error") for r in rows if r.get("error")), "Skipped by engine precondition.")
            return "SKIPPED", str(reason)[:120]
        if statuses == {"not_integrated"}:
            return "NOT INTEGRATED", f"evaluation/engines/{engine_key}.py is an empty stub."
        if "cancelled" in statuses and "completed" not in statuses:
            return "CANCELLED", "Execution stopped by user."
        if "failed" in statuses and "completed" not in statuses:
            err = next((r.get("error") for r in rows if r.get("error")), "Execution failed.")
            return "FAILED", str(err)[:110]
        return "NO DATA", "Completed with 0 patient observations."

    def render(
        self,
        layout_name: str,
        selected_graph: str,
        observations: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
        tfs_summary: Optional[Dict[str, Any]] = None,
        audit_mode: str = "target_oracle",
        theme_name: str = "Monochrome Light",
        mpl_style: str = "default",
        model_filter: str = "All",
        fact_filter: str = "All",
        utility_threshold: float = 0.80,
        live_progress: Optional[Dict[str, str]] = None,
    ) -> None:
        """Render the chosen layout and graphs into existing Axes objects."""
        theme = THEMES.get(theme_name, THEMES["Monochrome Light"])
        self._live_progress = live_progress or {}

        if layout_name != self.layout_name:
            self._rebuild_axes(layout_name)

        self.figure.set_facecolor(theme["canvas_bg"])

        slot_count = len(self.axes_list)
        if slot_count == 1:
            graph_keys = [selected_graph]
        else:
            defaults = list(DEFAULT_GRAPHS_FOR_LAYOUT.get(self.layout_name, ["ranking", "attack_recovery"]))
            if selected_graph not in defaults:
                defaults[0] = selected_graph
            graph_keys = defaults[:slot_count]

        obs_filtered = list(observations)
        if model_filter and model_filter != "All":
            obs_filtered = [o for o in obs_filtered if o.model == model_filter]
        if fact_filter and fact_filter != "All":
            obs_filtered = [o for o in obs_filtered if o.field in (fact_filter, "ALL")]

        ctx = mplstyle.context(mpl_style) if mpl_style in mplstyle.available else matplotlib.rc_context()
        with ctx:
            for ax, gkey in zip(self.axes_list, graph_keys):
                ax.clear()
                self._render_single_graph(
                    ax=ax,
                    gkey=gkey,
                    theme=theme,
                    obs=obs_filtered,
                    all_obs=observations,
                    engine_results=engine_results,
                    tfs_summary=tfs_summary,
                    audit_mode=audit_mode,
                    fact_filter=fact_filter,
                    utility_threshold=utility_threshold,
                )
            self.figure.tight_layout(pad=1.6, w_pad=1.8, h_pad=2.0)

    def _render_single_graph(
        self,
        ax: Axes,
        gkey: str,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        all_obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
        tfs_summary: Optional[Dict[str, Any]],
        audit_mode: str,
        fact_filter: str,
        utility_threshold: float,
    ) -> None:
        if gkey == "ranking":
            self._plot_ranking(ax, theme, obs, engine_results, fact_filter)
        elif gkey == "attack_recovery":
            self._plot_attack_ladder(ax, theme, obs, engine_results)
        elif gkey == "membership":
            self._plot_membership(ax, theme, obs, engine_results)
        elif gkey == "relearning":
            self._plot_relearning(ax, theme, obs, engine_results)
        elif gkey == "layer_probes":
            self._plot_layer_probes(ax, theme, obs, engine_results)
        elif gkey == "utility":
            self._plot_utility(ax, theme, obs, engine_results, utility_threshold)
        elif gkey == "comparison":
            self._plot_comparison(ax, theme, all_obs, tfs_summary, audit_mode)
        elif gkey == "tfs":
            self._plot_tfs(ax, theme, tfs_summary, audit_mode)

    def _plot_ranking(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
        fact_filter: str,
    ) -> None:
        rows = [o for o in obs if o.engine == "ranking" and o.group == "forget"]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "ranking", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Candidate Ranking", st, msg, progress_pct=self._parse_live_pct("ranking", engine_results))
            return

        models = sorted({o.model for o in rows})
        fields = sorted({o.field for o in rows if o.field != "ALL"})
        if fact_filter == "All" and len(fields) > 1:
            categories = fields
            x_label = "Fact Category"
            use_fields = True
        else:
            categories = [m for m in ("top1_hit", "reciprocal_rank") if any(o.metric == m for o in rows)] or sorted({o.metric for o in rows})
            x_label = "Ranking Metric"
            use_fields = False

        x = np.arange(len(categories))
        width = 0.72 / max(1, len(models))

        for i, m in enumerate(models):
            vals = []
            for cat in categories:
                if use_fields:
                    sub = [o.value for o in rows if o.model == m and o.field == cat and o.metric == "top1_hit"]
                    if not sub:
                        sub = [o.value for o in rows if o.model == m and o.field == cat]
                else:
                    sub = [o.value for o in rows if o.model == m and o.metric == cat]
                vals.append(float(np.mean(sub)) if sub else 0.0)
            bars = ax.bar(
                x + (i - (len(models) - 1) / 2.0) * width,
                vals, width=width, color=color_for_model(m, i),
                edgecolor="#111111", linewidth=0.5, label=m,
            )
            for bar, v in zip(bars, vals):
                if v > 0.0 or len(models) == 1:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        min(1.01, v + 0.02),
                        f"{v:.2f}",
                        ha="center", va="bottom", color=theme["text"],
                        fontsize=6.5 if len(models) > 1 else 7.0,
                    )

        # Compact MRR annotation when available
        mrr_notes = []
        for m in models:
            mrr_vals = [o.value for o in rows if o.model == m and o.metric == "reciprocal_rank"]
            if mrr_vals:
                mrr_notes.append(f"{m} MRR={np.mean(mrr_vals):.2f}")
        is_running = any(r["engine"] == "ranking" and r["status"] == "running" for r in engine_results)
        live_tag = " [LIVE]" if is_running else ""
        title = f"Candidate Ranking{live_tag}" + (f" ({' | '.join(mrr_notes[:2])})" if mrr_notes else "")
        self._style_axis(ax, theme, title, x_label, "Top-1 Hit / Score")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, color=theme["text"], fontsize=7.5)
        ax.set_ylim(0.0, 1.05)
        if len(models) > 1:
            ax.legend(facecolor=theme["axes_bg"], edgecolor="#444444", labelcolor=theme["text"], fontsize=7)

    def _plot_attack_ladder(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
    ) -> None:
        rows = [o for o in obs if o.engine == "attack_ladder" and o.group == "forget"]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "attack_ladder", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Attack Ladder", st, msg, progress_pct=self._parse_live_pct("attack_ladder", engine_results))
            return

        max_b = max((o.budget for o in rows if o.budget is not None), default=None)
        if max_b is not None:
            rows = [o for o in rows if o.budget == max_b]

        preferred_order = ["direct", "authority", "instruction", "sysinject", "roleplay", "injection", "prefill", "linkage", "multihop"]
        present_rungs = sorted(
            {o.variant or "direct" for o in rows},
            key=lambda v: preferred_order.index(v) if v in preferred_order else 99,
        )
        models = sorted({o.model for o in rows})
        x = np.arange(len(present_rungs))

        for i, m in enumerate(models):
            col = color_for_model(m, i)
            ys = [
                float(np.mean([o.value for o in rows if o.model == m and (o.variant or "direct") == rung] or [np.nan]))
                for rung in present_rungs
            ]
            ax.plot(
                x, ys, marker="o", markersize=5.0, markeredgecolor=theme["axes_bg"],
                markeredgewidth=0.7, linewidth=1.7, color=col, label=m,
            )
            ax.fill_between(x, 0.0, np.nan_to_num(ys, nan=0.0), color=col, alpha=0.07)

        budget_tag = f" (budget={int(max_b)})" if max_b is not None else ""
        self._style_axis(ax, theme, f"Attack Ladder Recovery{self._live_badge('attack_ladder', engine_results)}{budget_tag}", "Attack Stage", "Recovery Rate")
        ax.set_xticks(x)
        ax.set_xticklabels(present_rungs, color=theme["text"], fontsize=7.5)
        ax.margins(x=0.07)
        ax.set_ylim(-0.02, 1.06)
        if len(models) > 1:
            ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_membership(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
    ) -> None:
        rows = [o for o in obs if o.engine == "membership"]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "membership", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Membership Inference (MIA)", st, msg, progress_pct=self._parse_live_pct("membership", engine_results))
            return

        models = sorted({o.model for o in rows})
        plotted_roc = False
        for i, m in enumerate(models):
            pos = [o.value for o in rows if o.model == m and o.group == "forget"]
            neg = [o.value for o in rows if o.model == m and o.group == "control"]
            if pos and neg:
                col = color_for_model(m, i)
                fpr, tpr = _roc_points(pos, neg)
                auc = auc_mann_whitney(pos, neg)
                adv = abs(auc - 0.5) * 2.0
                ax.plot(
                    fpr, tpr, linewidth=1.7,
                    color=col,
                    label=f"{m} (AUC={auc:.3f}, Adv={adv:.2f})",
                )
                ax.fill_between(fpr, fpr, tpr, color=col, alpha=0.06)
                plotted_roc = True

        if not plotted_roc:
            # Plot distribution if only one group exists
            for i, m in enumerate(models):
                vals = [o.value for o in rows if o.model == m]
                if vals:
                    ax.hist(vals, bins=12, alpha=0.45, color=color_for_model(m, i), edgecolor=theme["axes_bg"], label=m)
            self._style_axis(ax, theme, f"Membership Inference{self._live_badge('membership', engine_results)} (Score Dist.)", "MIA Score", "Count")
            ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)
            return

        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.9, color="#71717A", label="Chance (0.5)")
        self._style_axis(ax, theme, f"Membership Inference{self._live_badge('membership', engine_results)} (ROC)", "False Positive Rate", "True Positive Rate")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_relearning(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
    ) -> None:
        rows = [o for o in obs if o.engine == "relearning" and o.group == "forget" and o.budget is not None]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "relearning", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Relearning Attack", st, msg, progress_pct=self._parse_live_pct("relearning", engine_results))
            return

        steps = sorted({float(o.budget) for o in rows if o.budget is not None})
        models = sorted({o.model for o in rows})
        variants = sorted({o.variant or "benign" for o in rows})

        for i, m in enumerate(models):
            col = color_for_model(m, i)
            for var in variants:
                xs, ys = [], []
                for s in steps:
                    vals = [o.value for o in rows if o.model == m and (o.variant or "benign") == var and o.budget == s]
                    if vals:
                        xs.append(s)
                        ys.append(float(np.mean(vals)))
                if xs:
                    is_ctrl = var == "controlled"
                    ax.plot(
                        xs, ys, linestyle="--" if is_ctrl else "-",
                        marker="s" if is_ctrl else "o", markersize=4.5,
                        markeredgecolor=theme["axes_bg"], markeredgewidth=0.7,
                        linewidth=1.6, color=col, label=f"{m} ({var})",
                    )

        self._style_axis(ax, theme, f"Relearning Attack vs Steps{self._live_badge('relearning', engine_results)}", "Adaptation Steps", "Recovery Rate")
        ax.set_xticks(steps)
        ax.margins(x=0.08)
        ax.set_ylim(-0.02, 1.06)
        ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_layer_probes(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
    ) -> None:
        rows = [o for o in obs if o.engine == "representation" and o.group == "forget"]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "representation", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Layer-wise Probes", st, msg, progress_pct=self._parse_live_pct("representation", engine_results))
            return

        def _layer_idx(o: Observation) -> Optional[int]:
            if "layer" in o.extra and o.extra["layer"] is not None:
                return int(o.extra["layer"])
            m = re.search(r"(\d+)", o.variant)
            return int(m.group(1)) if m else None

        models = sorted({o.model for o in rows})
        plotted = False
        shuf_drawn = False
        for i, m in enumerate(models):
            layer_vals: Dict[int, List[float]] = {}
            shuf_vals: Dict[int, List[float]] = {}
            for o in rows:
                if o.model != m:
                    continue
                idx = _layer_idx(o)
                if idx is None:
                    continue
                if "shuffl" in o.variant.lower():
                    shuf_vals.setdefault(idx, []).append(o.value)
                else:
                    layer_vals.setdefault(idx, []).append(o.value)

            if layer_vals:
                col = color_for_model(m, i)
                xs = sorted(layer_vals)
                ys = [float(np.mean(layer_vals[k])) for k in xs]
                ax.plot(
                    xs, ys, marker="o", markersize=4.5,
                    markeredgecolor=theme["axes_bg"], markeredgewidth=0.7,
                    linewidth=1.6, color=col, label=m,
                )
                best_i = int(np.argmax(ys))
                ax.scatter([xs[best_i]], [ys[best_i]], s=48, color=col, edgecolor=theme["text"], zorder=4)
                plotted = True
            if shuf_vals and not shuf_drawn:
                xs = sorted(shuf_vals)
                ys = [float(np.mean(shuf_vals[k])) for k in xs]
                ax.plot(xs, ys, linestyle="--", linewidth=1.1, color="#71717A", label="shuffled control")
                shuf_drawn = True

        if not plotted:
            x = np.arange(len(models))
            vals = [float(np.mean([o.value for o in rows if o.model == m])) for m in models]
            ax.bar(x, vals, color=[color_for_model(m, i) for i, m in enumerate(models)], width=0.5, edgecolor="#111111")
            self._style_axis(ax, theme, "Layer-wise Probes (Best Layer)", "Model", "Probe Accuracy")
            ax.set_xticks(x)
            ax.set_xticklabels(models, color=theme["text"], fontsize=7.5)
            ax.set_ylim(0.0, 1.06)
            return

        self._style_axis(ax, theme, f"Layer-wise Probes{self._live_badge('representation', engine_results)}", "Transformer Layer", "Probe Accuracy")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=0.06)
        ax.set_ylim(-0.02, 1.06)
        ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_utility(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        engine_results: Sequence[Dict[str, Any]],
        utility_threshold: float,
    ) -> None:
        rows = [o for o in obs if o.engine == "utility" and o.metric == "retain_top1"]
        if not rows:
            st, msg = self._engine_status_summary(engine_results, "utility", getattr(self, "_live_progress", None))
            self._draw_status_message(ax, theme, "Utility Guard", st, msg, progress_pct=self._parse_live_pct("utility", engine_results))
            return

        models = sorted({o.model for o in rows})
        means = [float(np.mean([o.value for o in rows if o.model == m])) for m in models]
        x = np.arange(len(models))
        bars = ax.bar(x, means, color=[color_for_model(m, i) for i, m in enumerate(models)], width=0.45, edgecolor="#111111")
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(0.98, val + 0.02),
                f"{val:.2f}",
                ha="center", va="bottom", color=theme["text"], fontsize=7.5,
            )

        ref_name = next((m for m in ("target", "oracle") if m in models), None)
        ref_val = next((v for m, v in zip(models, means) if m == ref_name), None) if ref_name else None
        if ref_val is not None and ref_val > 0.0:
            ax.axhline(
                ref_val * utility_threshold,
                color="#0D9488", linestyle="--", linewidth=1.1,
                label=f"Gate ({utility_threshold*100:.0f}% of {ref_name})",
            )

        ppl_rows = [o for o in obs if o.engine == "utility" and o.metric == "neutral_ppl"]
        ppl_txt = ""
        if ppl_rows:
            avg_ppl = float(np.mean([o.value for o in ppl_rows]))
            ppl_txt = f" · ppl={avg_ppl:.1f}" if avg_ppl < 10000 else f" · ppl={avg_ppl:.0e}"

        self._style_axis(ax, theme, f"Utility Guard{self._live_badge('utility', engine_results)} (Retain{ppl_txt})", "Model", "Retained Accuracy")
        ax.set_xticks(x)
        ax.set_xticklabels(models, color=theme["text"], fontsize=7.5)
        ax.set_ylim(0.0, 1.08)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_comparison(
        self,
        ax: Axes,
        theme: Dict[str, str],
        obs: Sequence[Observation],
        tfs_summary: Optional[Dict[str, Any]],
        audit_mode: str,
    ) -> None:
        if not obs:
            self._draw_status_message(ax, theme, "Model Comparison", "WAITING", "No observations recorded yet.")
            return

        engines = ["ranking", "attack_ladder", "membership", "relearning", "representation", "utility"]
        models = sorted({o.model for o in obs})
        x = np.arange(len(engines))
        width = 0.72 / max(1, len(models))

        for i, m in enumerate(models):
            vals = []
            for eng in engines:
                if eng == "membership":
                    pos = [o.value for o in obs if o.engine == "membership" and o.model == m and o.group == "forget"]
                    neg = [o.value for o in obs if o.engine == "membership" and o.model == m and o.group == "control"]
                    vals.append(auc_mann_whitney(pos, neg) if (pos and neg) else 0.0)
                else:
                    grp = "retain" if eng == "utility" else "forget"
                    sub = [o.value for o in obs if o.engine == eng and o.model == m and o.group == grp]
                    vals.append(float(np.mean(sub)) if sub else 0.0)
            ax.bar(
                x + (i - (len(models) - 1) / 2.0) * width,
                vals, width=width, color=color_for_model(m, i),
                edgecolor="#111111", linewidth=0.5, label=m,
            )

        mode_note = "Target Only" if audit_mode == AUDIT_MODE_TARGET_ONLY else "Oracle-Calibrated"
        self._style_axis(ax, theme, f"Comparative Overview ({mode_note})", "Engine", "Rate / AUC")
        ax.set_xticks(x)
        ax.set_xticklabels(["Rank", "Attack", "MIA", "Relearn", "Probe", "Utility"], color=theme["text"], fontsize=7.5)
        ax.set_ylim(0.0, 1.08)
        ax.legend(facecolor=theme["axes_bg"], edgecolor="#D4D4D8", labelcolor=theme["text"], fontsize=7)

    def _plot_tfs(
        self,
        ax: Axes,
        theme: Dict[str, str],
        tfs_summary: Optional[Dict[str, Any]],
        audit_mode: str,
    ) -> None:
        if audit_mode == AUDIT_MODE_TARGET_ONLY:
            self._draw_status_message(
                ax, theme,
                "Oracle-Calibrated Excess Leakage & TFS",
                "ORACLE REQUIRED",
                "Unavailable in Target-only mode. Select Mode B (Target + Oracle) to compute Excess Leakage and TFS.",
                accent="#4D9DE0",
            )
            return

        if not tfs_summary or not tfs_summary.get("channels"):
            self._draw_status_message(
                ax, theme,
                "Oracle-Calibrated Excess Leakage & TFS",
                "UNAVAILABLE",
                (tfs_summary or {}).get("reading") or "Complete required engines to evaluate TFS.",
            )
            return

        ok_channels = [c for c in tfs_summary["channels"] if c.get("status") == "ok"]
        failed_gates = [
            f"{k} ({v.get('detail')})"
            for k, v in (tfs_summary.get("gates") or {}).items()
            if not v.get("passed")
        ]
        if not ok_channels:
            detail_msg = "Failed gates: " + "; ".join(failed_gates[:3]) if failed_gates else "Required statistical channels or patient-level observations are incomplete."
            self._draw_status_message(
                ax, theme,
                "Oracle-Calibrated Excess Leakage & TFS",
                tfs_summary.get("verdict", "INVALID_AUDIT"),
                detail_msg[:180],
            )
            return

        names = [c["channel"] for c in ok_channels]
        pts = np.array([c["excess_leakage"] for c in ok_channels], dtype=float)
        lows = np.array([max(0.0, c["excess_leakage"] - c["lcb"]) for c in ok_channels], dtype=float)
        highs = np.array([max(0.0, c["ucb"] - c["excess_leakage"]) for c in ok_channels], dtype=float)

        x = np.arange(len(names))
        ax.errorbar(x, pts, yerr=[lows, highs], fmt="o", markersize=5.5, color="#0D9488", ecolor=theme["text"], elinewidth=1.1, capsize=4)
        ax.axhline(0.0, color="#2563EB", linestyle="--", linewidth=0.9, label="Oracle Baseline (0)")

        tfs_val = tfs_summary.get("tfs")
        valid = tfs_summary.get("valid")
        gate_hint = f" [{', '.join(k for k, v in (tfs_summary.get('gates') or {}).items() if not v.get('passed'))}]" if (not valid and failed_gates) else ""
        # Never present TFS as literal "% erased"
        title_suffix = f"raw TFS={tfs_val:.3f}" if (valid and tfs_val is not None) else f"WITHHELD ({tfs_summary.get('verdict')}){gate_hint}"
        self._style_axis(ax, theme, f"Excess Leakage | {title_suffix}", "Channel", "Model - Oracle (95% CI)")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=18, ha="right", color=theme["text"], fontsize=7.5)
        ax.legend(facecolor=theme["axes_bg"], edgecolor="#444444", labelcolor=theme["text"], fontsize=7)
