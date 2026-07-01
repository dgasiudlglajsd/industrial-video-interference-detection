from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from ..app_config import DEFAULT_CONFIG
from ..detectors.outlier_detector import detect_outliers


class ResultPlotter:
    def __init__(self, fig_size: tuple = (12, 6), dpi: int = 300) -> None:
        self.fig_size = fig_size
        self.dpi = dpi

    def plot_trend_with_outliers(
        self,
        df: pd.DataFrame,
        metric_name: str,
        save_path: str,
        title: str,
        x_label: str = "Frame Index",
    ) -> None:
        if df.empty or metric_name not in df.columns or "frame_idx" not in df.columns:
            return

        marker_cfg = DEFAULT_CONFIG["plotter"]["outlier_marker"]
        line_cfg = DEFAULT_CONFIG["plotter"]["line_style"]
        iqr_result = detect_outliers(df[metric_name])
        chart_df = df.copy()
        chart_df["is_outlier"] = iqr_result["is_outlier"]

        plt.figure(figsize=self.fig_size)
        plt.plot(
            chart_df["frame_idx"],
            chart_df[metric_name],
            color="blue",
            linewidth=line_cfg["trend_line_width"],
            alpha=0.8,
            label=metric_name,
        )

        outlier_points = chart_df[chart_df["is_outlier"]]
        if not outlier_points.empty:
            plt.scatter(
                outlier_points["frame_idx"],
                outlier_points[metric_name],
                color=marker_cfg["color"],
                marker=marker_cfg["marker"],
                s=marker_cfg["size"],
                label="Outliers",
                zorder=5,
            )

        plt.axhline(
            y=iqr_result["upper_bound"],
            color="red",
            linestyle=line_cfg["bound_line_style"],
            label=f"Upper Bound: {iqr_result['upper_bound']:.2f}",
            alpha=0.7,
        )
        plt.axhline(
            y=iqr_result["lower_bound"],
            color="green",
            linestyle=line_cfg["bound_line_style"],
            label=f"Lower Bound: {iqr_result['lower_bound']:.2f}",
            alpha=0.7,
        )

        plt.title(title, fontsize=14)
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi)
        plt.close()
