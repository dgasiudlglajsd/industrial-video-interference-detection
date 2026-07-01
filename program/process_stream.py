from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import yaml

from detectors.outlier_detector import detect_outliers
from frame_detector import FrameDetector


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception as exc:
        print(f"Warning: failed to load config file: {exc}. Falling back to defaults.")
        return {}


def run_stream_detection(
    config_path: str = "config.yaml",
    show: bool = True,
) -> None:
    config = load_config(config_path)
    global_config = config.get("global", {})
    output_config = global_config.get("output", {})
    stream_config = config.get("stream_detection", {})
    frame_annot_config = config.get("frame_detection", {}).get("annotation", {})

    stream_url = stream_config.get("stream_url", 0)
    buffer_seconds = stream_config.get("buffer_seconds", 10)
    fps = stream_config.get("fps", 15)
    iqr_factor = stream_config.get("iqr_factor", 1.5)
    save_threshold = stream_config.get("save_threshold", 3.0)
    threshold_smooth = stream_config.get("threshold_smooth", 0.8)
    min_threshold_factor = stream_config.get("min_threshold_factor", 1.2)
    output_dir = output_config.get("stream_results_dir", "stream_results")
    show_process = global_config.get("show_process", True)

    print("=== Stream Detection Started ===")
    detector = FrameDetector(config_path=config_path)
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print(f"Warning: unable to open stream source: {stream_url}")
        return

    output_path = Path(output_dir)
    abnormal_dir = output_path / "abnormal"
    abnormal_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / "abnormal_stream_data.csv"
    abnormal_data: list[list[Any]] = []
    csv_header = [
        "timestamp",
        "frame_idx",
        "snow_ratio",
        "snow_update_threshold",
        "snow_save_threshold",
        "is_snow_above_save",
        "stripe_count",
        "stripe_update_threshold",
        "stripe_save_threshold",
        "is_stripe_above_save",
        "abnormal_image_path",
    ]

    buffer_size = max(1, int(buffer_seconds * fps))
    print(f"Initializing baseline buffer with {buffer_size} frames...")
    snow_buffer: list[float] = []
    stripe_buffer: list[float] = []

    while len(snow_buffer) < buffer_size:
        ret, frame = cap.read()
        if not ret:
            print("Warning: stream ended during baseline initialization.")
            cap.release()
            return
        result = detector.detect(frame, need_annotate=False)
        snow_buffer.append(result["snow"]["snow_ratio"])
        stripe_buffer.append(result["stripe"]["stripe_count"])
        if show_process:
            print(f"Buffering baseline: {len(snow_buffer)}/{buffer_size}", end="\r")

    if show_process:
        print(f"\nBaseline initialization complete with {len(snow_buffer)} frames.")

    frame_idx = 0
    abnormal_count = 0
    start_time = time.time()
    prev_snow_update = None
    prev_stripe_update = None
    prev_snow_save = None
    prev_stripe_save = None

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("\nStream ended or became unavailable.")
                break

            result = detector.detect(frame, frame_idx=frame_idx)
            current_snow = result["snow"]["snow_ratio"]
            current_stripe = result["stripe"]["stripe_count"]
            annotated_frame = result["annotated_frame"]

            snow_iqr_update = detect_outliers(snow_buffer, iqr_factor=iqr_factor)
            stripe_iqr_update = detect_outliers(stripe_buffer, iqr_factor=iqr_factor)
            snow_iqr_save = detect_outliers(snow_buffer, iqr_factor=save_threshold)
            stripe_iqr_save = detect_outliers(stripe_buffer, iqr_factor=save_threshold)

            update_snow_threshold = snow_iqr_update["upper_bound"]
            update_stripe_threshold = stripe_iqr_update["upper_bound"]
            save_snow_raw = snow_iqr_save["upper_bound"]
            save_stripe_raw = stripe_iqr_save["upper_bound"]

            snow_min_threshold = update_snow_threshold * min_threshold_factor
            stripe_min_threshold = update_stripe_threshold * min_threshold_factor

            save_snow_threshold = max(save_snow_raw, snow_min_threshold)
            save_stripe_threshold = max(save_stripe_raw, stripe_min_threshold)

            smooth = threshold_smooth
            if prev_snow_update is not None:
                update_snow_threshold = smooth * prev_snow_update + (1 - smooth) * update_snow_threshold
                save_snow_threshold = smooth * prev_snow_save + (1 - smooth) * save_snow_threshold
            prev_snow_update = update_snow_threshold
            prev_snow_save = save_snow_threshold

            if prev_stripe_update is not None:
                update_stripe_threshold = smooth * prev_stripe_update + (1 - smooth) * update_stripe_threshold
                save_stripe_threshold = smooth * prev_stripe_save + (1 - smooth) * save_stripe_threshold
            prev_stripe_update = update_stripe_threshold
            prev_stripe_save = save_stripe_threshold

            is_above_update = current_snow > update_snow_threshold or current_stripe > update_stripe_threshold
            is_above_save = current_snow > save_snow_threshold or current_stripe > save_stripe_threshold

            if not is_above_update:
                snow_buffer.append(current_snow)
                stripe_buffer.append(current_stripe)
                if len(snow_buffer) > buffer_size:
                    snow_buffer.pop(0)
                    stripe_buffer.pop(0)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = frame_annot_config.get("font_scale", 0.7)
            thickness = frame_annot_config.get("thickness", 2)
            normal_color = tuple(frame_annot_config.get("normal_color", [0, 255, 0]))
            abnormal_color = tuple(frame_annot_config.get("abnormal_color", [0, 0, 255]))
            warning_color = (0, 255, 255)
            color = abnormal_color if is_above_save else warning_color if is_above_update else normal_color

            cv2.putText(
                annotated_frame,
                f"Snow: {current_snow:.2f} (update {update_snow_threshold:.2f}, alarm {save_snow_threshold:.2f})",
                (10, 30),
                font,
                font_scale,
                color,
                thickness,
            )
            cv2.putText(
                annotated_frame,
                f"Stripe: {current_stripe:.0f} (update {update_stripe_threshold:.0f}, alarm {save_stripe_threshold:.0f})",
                (10, 70),
                font,
                font_scale,
                color,
                thickness,
            )

            if is_above_save:
                cv2.putText(
                    annotated_frame,
                    f"ALARM (> {save_threshold}xIQR)",
                    (10, frame.shape[0] - 20),
                    font,
                    1.0,
                    abnormal_color,
                    thickness,
                )
            elif is_above_update:
                cv2.putText(
                    annotated_frame,
                    f"ABOVE UPDATE THRESHOLD (> {iqr_factor}xIQR)",
                    (10, frame.shape[0] - 20),
                    font,
                    0.8,
                    warning_color,
                    thickness,
                )

            abnormal_image_path = ""
            if is_above_save:
                abnormal_count += 1
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                abnormal_image_path = str(abnormal_dir / f"abnormal_{ts}_frame{frame_idx}.jpg")
                cv2.imwrite(abnormal_image_path, annotated_frame)
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                abnormal_data.append(
                    [
                        current_time,
                        frame_idx,
                        round(current_snow, 4),
                        round(update_snow_threshold, 4),
                        round(save_snow_threshold, 4),
                        current_snow > save_snow_threshold,
                        current_stripe,
                        round(update_stripe_threshold, 4),
                        round(save_stripe_threshold, 4),
                        current_stripe > save_stripe_threshold,
                        abnormal_image_path,
                    ]
                )

            elapsed = time.time() - start_time
            current_fps = frame_idx / elapsed if elapsed > 0 else 0
            if show_process:
                print(
                    f"Frames: {frame_idx} | Alarms: {abnormal_count} | FPS: {current_fps:.1f} | Above update threshold: {is_above_update}",
                    end="\r",
                )

            if show:
                cv2.imshow("Stream Detection", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nDetection stopped by user.")
                    break

            frame_idx += 1

    finally:
        cap.release()
        if abnormal_data:
            with open(csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(csv_header)
                writer.writerows(abnormal_data)
            print(f"\nSaved abnormal stream report to: {csv_path}")
        else:
            print("\nNo abnormal stream frames detected. CSV report was not generated.")

    print("\n=== Stream Detection Completed ===")
    print(f"Processed frames: {frame_idx} | Alarms: {abnormal_count} | Alarm threshold: > {save_threshold}xIQR")
    print(f"Output directory: {output_path}")
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_stream_detection(
        config_path="config.yaml",
        show=True,
    )
