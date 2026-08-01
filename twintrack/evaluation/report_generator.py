import json
import os
from typing import Any, Dict, List, Optional
import numpy as np
try:
    import matplotlib
    matplotlib.use("Agg")                           
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
from twintrack.evaluation.metrics import TrackingMetrics
class ReportGenerator:
    STYLE = {        "figure.facecolor": "#1a1a2e",        "axes.facecolor": "#16213e",        "axes.edgecolor": "#4a4a6a",        "axes.labelcolor": "#e0e0e0",        "text.color": "#e0e0e0",        "xtick.color": "#a0a0b0",        "ytick.color": "#a0a0b0",        "grid.color": "#2a2a4a",        "grid.alpha": 0.5,    }
    COLOR_VISION = "#ff4444"
    COLOR_FUSED = "#00ddff"
    COLOR_PHYSICS = "#cc44ff"
    COLOR_OCCLUDED = "#ffaa00"
    COLOR_NORMAL = "#44ff44"
    def __init__(self, output_dir: str = "."):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    def generate_all(        self,        metrics: TrackingMetrics,        scenario_name: str = "pipeline"    ) -> List[str]:
        outputs = []
        json_path = self._save_summary_json(metrics, scenario_name)
        outputs.append(json_path)
        if MATPLOTLIB_AVAILABLE:
            err_path = self._plot_error_over_time(metrics, scenario_name)
            if err_path:
                outputs.append(err_path)
            mode_path = self._plot_mode_distribution(metrics, scenario_name)
            if mode_path:
                outputs.append(mode_path)
            dash_path = self._plot_dashboard(metrics, scenario_name)
            if dash_path:
                outputs.append(dash_path)
        return outputs
    def _save_summary_json(        self,        metrics: TrackingMetrics,        scenario_name: str    ) -> str:
        summary = metrics.compute_summary()
        clean_summary = {}
        for k, v in summary.items():
            if isinstance(v, (np.floating, np.integer)):
                clean_summary[k] = float(v)
            elif v == float("inf"):
                clean_summary[k] = "inf"
            else:
                clean_summary[k] = v
        path = os.path.join(self.output_dir, f"metrics_{scenario_name}.json")
        with open(path, "w") as f:
            json.dump(clean_summary, f, indent=2)
        print(f"  [SAVED] Metrics JSON -> {path}")
        return path
    def _plot_error_over_time(        self,        metrics: TrackingMetrics,        scenario_name: str    ) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            return None
        ts = metrics.get_error_timeseries()
        frames = ts["frame_indices"]
        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(14, 5))
            vision_errors = ts["vision_errors"]
            vis_frames = [f for f, e in zip(frames, vision_errors) if e is not None]
            vis_errs = [e for e in vision_errors if e is not None]
            if vis_frames:
                ax.plot(vis_frames, vis_errs, color=self.COLOR_VISION,                        alpha=0.6, linewidth=1, label="Vision-Only")
            ax.plot(frames, ts["fused_errors"], color=self.COLOR_FUSED,                    linewidth=2, label="Digital Twin (Fused)")
            ax.plot(frames, ts["physics_errors"], color=self.COLOR_PHYSICS,                    alpha=0.5, linewidth=1, label="Physics-Only")
            is_occ = ts["is_occluded"]
            occ_start = None
            for i, occ in enumerate(is_occ):
                if occ and occ_start is None:
                    occ_start = frames[i]
                elif not occ and occ_start is not None:
                    ax.axvspan(occ_start, frames[i], alpha=0.15, color=self.COLOR_OCCLUDED)
                    occ_start = None
            if occ_start is not None:
                ax.axvspan(occ_start, frames[-1], alpha=0.15, color=self.COLOR_OCCLUDED)
            ax.axhline(y=25, color="#44ff44", linestyle="--", alpha=0.3, linewidth=0.8)
            ax.axhline(y=50, color="#ffaa00", linestyle="--", alpha=0.3, linewidth=0.8)
            ax.set_xlabel("Frame Index", fontsize=11)
            ax.set_ylabel("Tracking Error (px)", fontsize=11)
            ax.set_title(f"Tracking Error Over Time - {scenario_name}", fontsize=13, fontweight="bold")
            ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
            ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.3)
            occ_patch = mpatches.Patch(color=self.COLOR_OCCLUDED, alpha=0.3, label="Occluded Region")
            handles, labels = ax.get_legend_handles_labels()
            handles.append(occ_patch)
            ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.8)
            plt.tight_layout()
            path = os.path.join(self.output_dir, f"error_plot_{scenario_name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"  [SAVED] Error plot -> {path}")
        return path
    def _plot_mode_distribution(        self,        metrics: TrackingMetrics,        scenario_name: str    ) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            return None
        summary = metrics.compute_summary()
        labels = ["Real2Sim Sync", "Sim2Real Predict", "Recovery"]
        sizes = [            summary.get("mode_real2sim_pct", 0),            summary.get("mode_sim2real_pct", 0),            summary.get("mode_recovery_pct", 0)        ]
        colors = ["#00cc44", "#ffaa00", "#00aaff"]
        filtered = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0.001]
        if not filtered:
            return None
        labels, sizes, colors = zip(*filtered)
        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(6, 6))
            wedges, texts, autotexts = ax.pie(                sizes, labels=labels, colors=colors,                autopct="%1.1f%%", startangle=90,                textprops={"color": "#e0e0e0", "fontsize": 11}            )
            for t in autotexts:
                t.set_fontweight("bold")
            ax.set_title(f"Tracking Mode Distribution - {scenario_name}",                        fontsize=13, fontweight="bold", pad=20)
            plt.tight_layout()
            path = os.path.join(self.output_dir, f"mode_dist_{scenario_name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"  [SAVED] Mode distribution -> {path}")
        return path
    def _plot_dashboard(        self,        metrics: TrackingMetrics,        scenario_name: str    ) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            return None
        ts = metrics.get_error_timeseries()
        summary = metrics.compute_summary()
        frames = ts["frame_indices"]
        with plt.rc_context(self.STYLE):
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)
            ax1 = fig.add_subplot(gs[0, :2])
            vision_errors = ts["vision_errors"]
            vis_f = [f for f, e in zip(frames, vision_errors) if e is not None]
            vis_e = [e for e in vision_errors if e is not None]
            if vis_f:
                ax1.plot(vis_f, vis_e, color=self.COLOR_VISION, alpha=0.5, linewidth=1, label="Vision")
            ax1.plot(frames, ts["fused_errors"], color=self.COLOR_FUSED, linewidth=2, label="Digital Twin")
            ax1.plot(frames, ts["physics_errors"], color=self.COLOR_PHYSICS, alpha=0.4, linewidth=1, label="Physics")
            is_occ = ts["is_occluded"]
            occ_start = None
            for i, occ in enumerate(is_occ):
                if occ and occ_start is None:
                    occ_start = frames[i]
                elif not occ and occ_start is not None:
                    ax1.axvspan(occ_start, frames[i], alpha=0.12, color=self.COLOR_OCCLUDED)
                    occ_start = None
            ax1.set_xlabel("Frame", fontsize=10)
            ax1.set_ylabel("Error (px)", fontsize=10)
            ax1.set_title("Tracking Error Over Time", fontsize=12, fontweight="bold")
            ax1.legend(fontsize=8, framealpha=0.6)
            ax1.set_ylim(bottom=0)
            ax1.grid(True, alpha=0.2)
            ax2 = fig.add_subplot(gs[0, 2])
            mode_sizes = [                summary.get("mode_real2sim_pct", 0),                summary.get("mode_sim2real_pct", 0),                summary.get("mode_recovery_pct", 0)            ]
            mode_labels = ["Real2Sim", "Sim2Real", "Recovery"]
            mode_colors = ["#00cc44", "#ffaa00", "#00aaff"]
            filtered = [(l, s, c) for l, s, c in zip(mode_labels, mode_sizes, mode_colors) if s > 0.001]
            if filtered:
                ls, ss, cs = zip(*filtered)
                ax2.pie(ss, labels=ls, colors=cs, autopct="%1.0f%%",                       textprops={"color": "#e0e0e0", "fontsize": 9})
            ax2.set_title("Mode Distribution", fontsize=12, fontweight="bold")
            ax3 = fig.add_subplot(gs[1, 0])
            ax3.fill_between(frames, ts["confidence"], alpha=0.3, color=self.COLOR_FUSED)
            ax3.plot(frames, ts["confidence"], color=self.COLOR_FUSED, linewidth=1)
            ax3.set_xlabel("Frame", fontsize=10)
            ax3.set_ylabel("Confidence", fontsize=10)
            ax3.set_title("Tracking Confidence", fontsize=12, fontweight="bold")
            ax3.set_ylim(0, 1.1)
            ax3.grid(True, alpha=0.2)
            ax4 = fig.add_subplot(gs[1, 1])
            fused_err = ts["fused_errors"]
            ax4.hist(fused_err, bins=40, color=self.COLOR_FUSED, alpha=0.7, edgecolor="#1a1a2e")
            ax4.axvline(x=25, color="#44ff44", linestyle="--", alpha=0.5, label="25px threshold")
            ax4.axvline(x=50, color="#ffaa00", linestyle="--", alpha=0.5, label="50px threshold")
            ax4.set_xlabel("Error (px)", fontsize=10)
            ax4.set_ylabel("Count", fontsize=10)
            ax4.set_title("Error Distribution", fontsize=12, fontweight="bold")
            ax4.legend(fontsize=8, framealpha=0.6)
            ax4.grid(True, alpha=0.2)
            ax5 = fig.add_subplot(gs[1, 2])
            ax5.axis("off")
            stats_text = (                f"{'=' * 30}\n"                f"  SUMMARY STATISTICS\n"                f"{'=' * 30}\n"                f"  Total Frames:    {summary.get('total_frames', 0)}\n"                f"  Occluded:        {summary.get('occluded_frames', 0)} ({summary.get('occlusion_ratio', 0):.0%})\n"                f"\n"                f"  Vision MTE:      {summary.get('vision_mte', 0):.1f} px\n"                f"  Twin MTE:        {summary.get('fused_mte', 0):.1f} px\n"                f"  Physics MTE:     {summary.get('physics_mte', 0):.1f} px\n"                f"\n"                f"  Recovery Time:   {summary.get('mean_recovery_frames', 0):.1f} fr\n"                f"\n"                f"  Success @25px:   {summary.get('success_rate_25px', 0):.0%}\n"                f"  Success @50px:   {summary.get('success_rate_50px', 0):.0%}\n"                f"  Success @100px:  {summary.get('success_rate_100px', 0):.0%}\n"            )
            ax5.text(0.1, 0.95, stats_text, transform=ax5.transAxes,                    fontsize=10, verticalalignment="top",                    fontfamily="monospace", color="#e0e0e0",                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#16213e", edgecolor="#4a4a6a"))
            fig.suptitle(                f"TwinTrack Digital Twin Pipeline - {scenario_name}",                fontsize=15, fontweight="bold", y=0.98            )
            path = os.path.join(self.output_dir, f"dashboard_{scenario_name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"  [SAVED] Dashboard -> {path}")
        return path
