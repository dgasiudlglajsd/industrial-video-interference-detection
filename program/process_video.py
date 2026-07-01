from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from frame_detector import FrameDetector
from plotters.result_plotter import ResultPlotter


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception as exc:
        print(f"Warning: failed to load config file: {exc}. Falling back to defaults.")
        return {}


def calculate_iqr_threshold(data, iqr_factor: float = 1.5) -> float:
    if len(data) < 4:
        return 0.0
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    return float(q3 + iqr_factor * iqr)


def run_video_detection(
    video_path: str,
    config_path: str = "config.yaml",
    show: bool = True,
) -> None:
    config = load_config(config_path)
    global_config = config.get("global", {})
    output_config = global_config.get("output", {})
    video_config = config.get("video_detection", {})
    frame_annot_config = config.get("frame_detection", {}).get("annotation", {})

    output_dir = output_config.get("video_results_dir", "video_results")
    iqr_factor = video_config.get("iqr_factor", 3.0)
    default_fps = video_config.get("default_fps", 15)
    show_process = global_config.get("show_process", True)

    print("=== Video File Detection Started ===")
    print("Step 1/2: scanning the full video and collecting metrics...")

    detector = FrameDetector(config_path=config_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: unable to open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or default_fps
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    print(f"Video info: FPS={fps:.1f} | Total frames={total_frames}")

    all_snow_ratios: list[float] = []
    all_stripe_counts: list[float] = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.detect(frame, need_annotate=False)
        all_snow_ratios.append(result["snow"]["snow_ratio"])
        all_stripe_counts.append(result["stripe"]["stripe_count"])

        if show_process and total_frames > 0:
            progress = f"{frame_idx}/{total_frames} ({frame_idx / total_frames * 100:.1f}%)"
            print(f"Collecting data: {progress}", end="\r")
        frame_idx += 1

    snow_upper = calculate_iqr_threshold(all_snow_ratios, iqr_factor)
    stripe_upper = calculate_iqr_threshold(all_stripe_counts, iqr_factor)
    print(f"\nStep 1 complete: snow upper threshold={snow_upper:.4f} | stripe upper threshold={stripe_upper:.1f}")

    output_path = Path(output_dir)
    abnormal_dir = output_path / "abnormal"
    abnormal_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / "abnormal_frames_data.csv"
    csv_header = [
        "frame_index",
        "snow_ratio",
        "is_snow_abnormal",
        "stripe_count",
        "is_stripe_abnormal",
        "is_abnormal",
    ]
    abnormal_data: list[list[Any]] = []

    print("\nStep 2/2: re-reading the video and annotating abnormal frames...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    abnormal_count = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result = detector.detect(frame, frame_idx=frame_idx, need_annotate=False)
            current_snow = result["snow"]["snow_ratio"]
            current_stripe = result["stripe"]["stripe_count"]

            is_snow_abnormal = current_snow > snow_upper
            is_stripe_abnormal = current_stripe > stripe_upper
            is_abnormal = is_snow_abnormal or is_stripe_abnormal

            annotated_frame = frame.copy()
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = frame_annot_config.get("font_scale", 0.8)
            thickness = frame_annot_config.get("thickness", 2)
            normal_color = tuple(frame_annot_config.get("normal_color", [0, 255, 0]))
            abnormal_color = tuple(frame_annot_config.get("abnormal_color", [0, 0, 255]))

            snow_color = abnormal_color if is_snow_abnormal else normal_color
            stripe_color = abnormal_color if is_stripe_abnormal else normal_color
            cv2.putText(annotated_frame, f"Snow: {current_snow:.4f}/{snow_upper:.4f}", (10, 30), font, font_scale, snow_color, thickness)
            cv2.putText(annotated_frame, f"Stripe: {current_stripe:.1f}/{stripe_upper:.1f}", (10, 70), font, font_scale, stripe_color, thickness)

            if is_abnormal:
                abnormal_count += 1
                abnormal_path = abnormal_dir / f"abnormal_frame_{frame_idx}.jpg"
                cv2.imwrite(str(abnormal_path), annotated_frame)
                abnormal_data.append(
                    [
                        frame_idx,
                        current_snow,
                        is_snow_abnormal,
                        current_stripe,
                        is_stripe_abnormal,
                        is_abnormal,
                    ]
                )

            if show:
                cv2.imshow("Video Detection", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nDetection stopped by user.")
                    break

            if show_process and total_frames > 0:
                progress = f"{frame_idx}/{total_frames} ({frame_idx / total_frames * 100:.1f}%)"
                print(f"Processing progress: {progress} | Abnormal frames: {abnormal_count}", end="\r")
            frame_idx += 1

    finally:
        cap.release()

        if abnormal_data:
            with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(csv_header)
                writer.writerows(abnormal_data)
            print(f"\nSaved abnormal frame report to: {csv_path}")
        else:
            print("\nNo abnormal frames detected. CSV report was not generated.")

    if all_snow_ratios and all_stripe_counts:
        plot_data = pd.DataFrame(
            {
                "frame_idx": list(range(len(all_snow_ratios))),
                "snow_ratio": all_snow_ratios,
                "stripe_count": all_stripe_counts,
            }
        )

        plotter = ResultPlotter(fig_size=(12, 6), dpi=300)

        snow_plot_path = output_path / "snow_ratio_trend.png"
        plotter.plot_trend_with_outliers(
            df=plot_data,
            metric_name="snow_ratio",
            save_path=str(snow_plot_path),
            title="snow",
        )
        print(f"Saved snow trend plot to: {snow_plot_path}")

        stripe_plot_path = output_path / "stripe_count_trend.png"
        plotter.plot_trend_with_outliers(
            df=plot_data,
            metric_name="stripe_count",
            save_path=str(stripe_plot_path),
            title="stripe",
        )
        print(f"Saved stripe trend plot to: {stripe_plot_path}")

    print("\n=== Video Detection Completed ===")
    print(f"Processed frames: {frame_idx} | Abnormal frames: {abnormal_count}")
    print(f"Output directory: {output_path}")
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_video_detection(
        video_path="../assets/samples/normal_monitoring_sample.mp4",
        config_path="config.yaml",
        show=True,
    )
