from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import yaml

from detectors.outlier_detector import detect_outliers
from frame_detector import FrameDetector
from plotters.result_plotter import ResultPlotter


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception as exc:
        print(f"Warning: failed to load config file: {exc}. Falling back to defaults.")
        return {}


def run_image_detection(
    img_folder: str,
    config_path: str = "config.yaml",
    show: bool = True,
) -> None:
    config = load_config(config_path)
    global_config = config.get("global", {})
    output_config = global_config.get("output", {})
    image_config = config.get("image_detection", {})
    frame_annot_config = config.get("frame_detection", {}).get("annotation", {})

    output_dir = output_config.get("image_results_dir", "image_results")
    iqr_factor = image_config.get("iqr_factor", 1.5)
    supported_img_extensions = tuple(global_config.get("supported_img_extensions", [".jpg", ".jpeg", ".png", ".bmp"]))
    show_process = global_config.get("show_process", True)

    print("=== Image Folder Detection Started ===")
    detector = FrameDetector(config_path=config_path)

    output_path = Path(output_dir)
    abnormal_dir = output_path / "abnormal"
    abnormal_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be saved to: {output_path}")

    image_dir = Path(img_folder)
    img_paths = sorted(
        path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in supported_img_extensions
    )
    if not img_paths:
        print(f"Warning: no supported image files found in {img_folder}")
        return

    total = len(img_paths)
    print(f"Discovered {total} images.")

    if show_process:
        print("Step 1: collecting metrics for threshold estimation...")

    all_metrics: list[dict[str, Any]] = []
    for idx, img_path in enumerate(img_paths):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: skipped unreadable image: {img_path}")
            continue

        result = detector.detect(frame, frame_idx=idx, need_annotate=False)
        all_metrics.append(
            {
                "img_path": str(img_path),
                "frame_idx": idx,
                "snow_ratio": result["snow"]["snow_ratio"],
                "stripe_count": result["stripe"]["stripe_count"],
            }
        )
        if show_process:
            print(f"Collecting metrics: {idx + 1}/{total}", end="\r")

    if show_process:
        print("\nMetric collection complete.")

    metrics_df = pd.DataFrame(all_metrics)
    if metrics_df.empty:
        print("No readable images were processed.")
        return

    snow_iqr = detect_outliers(metrics_df["snow_ratio"], iqr_factor=iqr_factor)
    stripe_iqr = detect_outliers(metrics_df["stripe_count"], iqr_factor=iqr_factor)
    if show_process:
        print(f"Snow upper threshold: {snow_iqr['upper_bound']:.4f}")
        print(f"Stripe upper threshold: {stripe_iqr['upper_bound']:.1f}")

    if show_process:
        print("Step 2: annotating and saving abnormal images...")

    abnormal_count = 0
    abnormal_data: list[list[Any]] = []
    csv_header = [
        "img_name",
        "img_path",
        "frame_idx",
        "snow_ratio",
        "snow_threshold",
        "is_snow_abnormal",
        "stripe_count",
        "stripe_threshold",
        "is_stripe_abnormal",
        "is_abnormal",
    ]

    for idx, metric in enumerate(all_metrics):
        img_path = metric["img_path"]
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        snow_ratio = metric["snow_ratio"]
        stripe_count = metric["stripe_count"]
        frame_idx = metric["frame_idx"]
        img_name = Path(img_path).name

        is_snow_abnormal = snow_ratio > snow_iqr["upper_bound"]
        is_stripe_abnormal = stripe_count > stripe_iqr["upper_bound"]
        is_abnormal = is_snow_abnormal or is_stripe_abnormal

        annotated_frame = detector.detect(frame, frame_idx=frame_idx)["annotated_frame"]
        annotated_frame = add_iqr_annotation(
            frame=annotated_frame,
            snow_ratio=snow_ratio,
            snow_threshold=snow_iqr["upper_bound"],
            stripe_count=stripe_count,
            stripe_threshold=stripe_iqr["upper_bound"],
            is_abnormal=is_abnormal,
            annot_config=frame_annot_config,
        )

        if is_abnormal:
            abnormal_count += 1
            abnormal_save_path = abnormal_dir / f"abnormal_{img_name}"
            cv2.imwrite(str(abnormal_save_path), annotated_frame)
            abnormal_data.append(
                [
                    img_name,
                    img_path,
                    frame_idx,
                    round(snow_ratio, 4),
                    round(snow_iqr["upper_bound"], 4),
                    is_snow_abnormal,
                    stripe_count,
                    round(stripe_iqr["upper_bound"], 1),
                    is_stripe_abnormal,
                    is_abnormal,
                ]
            )

        if show_process:
            print(f"Detection progress: {idx + 1}/{total} | Abnormal images: {abnormal_count}", end="\r")

    csv_save_path = output_path / "abnormal_images_data.csv"
    if abnormal_data:
        with open(csv_save_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(csv_header)
            writer.writerows(abnormal_data)
        print(f"\nSaved abnormal image report to: {csv_save_path}")
    else:
        print("\nNo abnormal images detected. CSV report was not generated.")

    plotter = ResultPlotter(fig_size=(12, 6), dpi=300)
    snow_plot_path = output_path / "snow_ratio_trend.png"
    plotter.plot_trend_with_outliers(
        df=metrics_df,
        metric_name="snow_ratio",
        save_path=str(snow_plot_path),
        title="snow",
    )
    print(f"Saved snow trend plot to: {snow_plot_path}")

    stripe_plot_path = output_path / "stripe_count_trend.png"
    plotter.plot_trend_with_outliers(
        df=metrics_df,
        metric_name="stripe_count",
        save_path=str(stripe_plot_path),
        title="stripe",
    )
    print(f"Saved stripe trend plot to: {stripe_plot_path}")

    print("\n=== Image Detection Completed ===")
    print(f"Processed: {total} | Abnormal: {abnormal_count} | IQR factor: {iqr_factor}")
    print(f"Output directory: {output_path}")
    if show:
        cv2.destroyAllWindows()


def add_iqr_annotation(
    frame,
    snow_ratio: float,
    snow_threshold: float,
    stripe_count: int,
    stripe_threshold: float,
    is_abnormal: bool,
    annot_config: dict[str, Any],
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = annot_config.get("font_scale", 0.7)
    thickness = annot_config.get("thickness", 2)
    normal_color = tuple(annot_config.get("normal_color", [0, 255, 0]))
    abnormal_color = tuple(annot_config.get("abnormal_color", [0, 0, 255]))
    color = abnormal_color if is_abnormal else normal_color

    cv2.putText(frame, f"Snow: {snow_ratio:.2f}/{snow_threshold:.2f}", (10, 30), font, font_scale, color, thickness)
    cv2.putText(frame, f"Stripe: {stripe_count}/{stripe_threshold:.0f}", (10, 70), font, font_scale, color, thickness)

    if is_abnormal:
        cv2.putText(
            frame,
            "ABNORMAL (IQR)",
            (10, frame.shape[0] - 20),
            font,
            font_scale,
            abnormal_color,
            thickness,
        )

    return frame


if __name__ == "__main__":
    run_image_detection(
        img_folder="../assets/samples",
        config_path="config.yaml",
        show=True,
    )
