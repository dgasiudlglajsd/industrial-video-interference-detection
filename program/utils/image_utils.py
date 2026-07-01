import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

current_file_path = os.path.abspath(__file__)
plotters_dir = os.path.dirname(current_file_path)
program_dir = os.path.dirname(plotters_dir)
if program_dir not in sys.path:
    sys.path.insert(0, program_dir)

from detectors.outlier_detector import detect_outliers


class ResultPlotter:
    """Generate trend charts with outlier highlighting."""

    def __init__(self, fig_size: tuple = (12, 6), dpi: int = 300):
        self.fig_size = fig_size
        self.dpi = dpi

    def plot_trend_with_outliers(self, df: pd.DataFrame, metric_name: str, save_path: str, title: str, x_label: str = "Frame Index"):
        if df.empty or metric_name not in df.columns:
            print(f"Data is empty or the '{metric_name}' column is missing. Plotting skipped.")
            return

        iqr_result = detect_outliers(df[metric_name])
        df["is_outlier"] = iqr_result["is_outlier"]

        plt.figure(figsize=self.fig_size)
        plt.plot(
            df["frame_idx"],
            df[metric_name],
            color="blue",
            linewidth=1.5,
            alpha=0.8,
            label=metric_name,
        )

        outlier_points = df[df["is_outlier"]]
        if not outlier_points.empty:
            plt.scatter(
                outlier_points["frame_idx"],
                outlier_points[metric_name],
                color="red",
                marker="^",
                s=60,
                label="Outliers",
                zorder=5,
            )

        plt.axhline(
            y=iqr_result["upper_bound"],
            color="red",
            linestyle="--",
            label=f"Upper Bound (Q3+1.5IQR): {iqr_result['upper_bound']:.2f}",
            alpha=0.7,
        )

        plt.axhline(
            y=iqr_result["lower_bound"],
            color="green",
            linestyle="--",
            label=f"Lower Bound (Q1-1.5IQR): {iqr_result['lower_bound']:.2f}",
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

    def plot_comparison(self, dfs: list, metric_name: str, labels: list, save_path: str, title: str, x_label: str = "Frame Index"):
        if not dfs or len(dfs) != len(labels):
            print("Data and label counts do not match. Plotting skipped.")
            return

        plt.figure(figsize=self.fig_size)
        colors = ["blue", "green", "orange", "purple", "red"]
        for i, (df, label) in enumerate(zip(dfs, labels)):
            if not df.empty and metric_name in df.columns:
                plt.plot(
                    df["frame_idx"],
                    df[metric_name],
                    color=colors[i % len(colors)],
                    linewidth=1.5,
                    alpha=0.8,
                    label=label,
                )

        plt.title(title, fontsize=14)
        plt.xlabel(x_label, fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=self.dpi)
        plt.close()
