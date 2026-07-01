from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Callable

import cv2
import pandas as pd

from .app_config import load_config, resolve_output_dir
from .detectors.outlier_detector import detect_outliers
from .frame_detector import FrameDetector
from .plotters.result_plotter import ResultPlotter


ProgressCallback = Callable[[str], None]


@dataclass
class DetectionSummary:
    mode: str
    input_source: str
    output_dir: Path
    total_items: int
    abnormal_items: int
    csv_path: Path | None = None


class DetectionService:
    def __init__(self, config_path: str | Path | None = None, config_override: dict | None = None) -> None:
        self.config_path = Path(config_path) if config_path else None
        self.config = load_config(self.config_path, overrides=config_override)
        self.detector = FrameDetector(
            config_path=str(self.config_path) if self.config_path else None,
            config_override=config_override,
        )
        plotter_cfg = self.config.get("plotter", {})
        self.plotter = ResultPlotter(
            fig_size=tuple(plotter_cfg.get("fig_size", [12, 6])),
            dpi=plotter_cfg.get("dpi", 300),
        )

    def detect_images(
        self,
        image_dir: str | Path,
        output_dir: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ) -> DetectionSummary:
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image folder not found: {image_dir}")

        result_dir = self._prepare_output_dir("image", output_dir)
        abnormal_dir = result_dir / "abnormal"
        abnormal_dir.mkdir(parents=True, exist_ok=True)

        image_paths = self._collect_image_paths(image_dir)
        if not image_paths:
            raise ValueError(f"No supported image files found in {image_dir}")

        rows: list[dict[str, object]] = []
        for index, image_path in enumerate(image_paths, start=1):
            frame = cv2.imread(str(image_path))
            if frame is None:
                self._emit(progress, f"Skipped unreadable image: {image_path.name}")
                continue

            result = self.detector.detect(frame, frame_idx=index - 1, need_annotate=False)
            rows.append(
                {
                    "frame_idx": index - 1,
                    "file_name": image_path.name,
                    "file_path": str(image_path),
                    "snow_ratio": result["snow"]["snow_ratio"],
                    "stripe_count": result["stripe"]["stripe_count"],
                }
            )
            self._emit(progress, f"Collected image {index}/{len(image_paths)}")

        if not rows:
            raise ValueError("No readable images were processed")

        metrics_df = pd.DataFrame(rows)
        iqr_factor = self.config.get("image_detection", {}).get("iqr_factor", 1.5)
        snow_iqr = detect_outliers(metrics_df["snow_ratio"], iqr_factor=iqr_factor)
        stripe_iqr = detect_outliers(metrics_df["stripe_count"], iqr_factor=iqr_factor)

        abnormal_rows: list[list[object]] = []
        for index, row in metrics_df.iterrows():
            frame = cv2.imread(row["file_path"])
            if frame is None:
                continue

            result = self.detector.detect(frame, frame_idx=int(row["frame_idx"]), need_annotate=True)
            is_snow_abnormal = row["snow_ratio"] > snow_iqr["upper_bound"]
            is_stripe_abnormal = row["stripe_count"] > stripe_iqr["upper_bound"]
            is_abnormal = is_snow_abnormal or is_stripe_abnormal
            annotated = self._add_threshold_overlay(
                frame=result["annotated_frame"],
                snow_ratio=float(row["snow_ratio"]),
                snow_threshold=float(snow_iqr["upper_bound"]),
                stripe_count=int(row["stripe_count"]),
                stripe_threshold=float(stripe_iqr["upper_bound"]),
                status_text="ABNORMAL (IQR)" if is_abnormal else "NORMAL",
                is_abnormal=is_abnormal,
            )

            if is_abnormal:
                abnormal_path = abnormal_dir / f"abnormal_{row['file_name']}"
                cv2.imwrite(str(abnormal_path), annotated)
                abnormal_rows.append(
                    [
                        row["file_name"],
                        row["file_path"],
                        int(row["frame_idx"]),
                        round(float(row["snow_ratio"]), 4),
                        round(float(snow_iqr["upper_bound"]), 4),
                        is_snow_abnormal,
                        int(row["stripe_count"]),
                        round(float(stripe_iqr["upper_bound"]), 1),
                        is_stripe_abnormal,
                        True,
                    ]
                )
            self._emit(progress, f"Annotated image {index + 1}/{len(metrics_df)}")

        csv_path = result_dir / "abnormal_images_data.csv"
        self._write_csv(
            csv_path,
            [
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
            ],
            abnormal_rows,
        )
        self._save_trend_plots(metrics_df, result_dir)

        return DetectionSummary(
            mode="image",
            input_source=str(image_dir),
            output_dir=result_dir,
            total_items=len(metrics_df),
            abnormal_items=len(abnormal_rows),
            csv_path=csv_path if abnormal_rows else None,
        )

    def detect_video(
        self,
        video_path: str | Path,
        output_dir: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ) -> DetectionSummary:
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        result_dir = self._prepare_output_dir("video", output_dir)
        abnormal_dir = result_dir / "abnormal"
        abnormal_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        rows: list[dict[str, float | int]] = []
        frame_idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            result = self.detector.detect(frame, frame_idx=frame_idx, need_annotate=False)
            rows.append(
                {
                    "frame_idx": frame_idx,
                    "snow_ratio": result["snow"]["snow_ratio"],
                    "stripe_count": result["stripe"]["stripe_count"],
                }
            )
            frame_idx += 1
            if total_frames:
                self._emit(progress, f"Collected frame {frame_idx}/{total_frames}")

        cap.release()
        if not rows:
            raise ValueError("Video contained no readable frames")

        metrics_df = pd.DataFrame(rows)
        iqr_factor = self.config.get("video_detection", {}).get("iqr_factor", 3.0)
        snow_iqr = detect_outliers(metrics_df["snow_ratio"], iqr_factor=iqr_factor)
        stripe_iqr = detect_outliers(metrics_df["stripe_count"], iqr_factor=iqr_factor)

        cap = cv2.VideoCapture(str(video_path))
        abnormal_rows: list[list[object]] = []
        frame_idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            row = metrics_df.iloc[frame_idx]
            is_snow_abnormal = row["snow_ratio"] > snow_iqr["upper_bound"]
            is_stripe_abnormal = row["stripe_count"] > stripe_iqr["upper_bound"]
            is_abnormal = is_snow_abnormal or is_stripe_abnormal

            result = self.detector.detect(frame, frame_idx=frame_idx, need_annotate=True)
            annotated = self._add_threshold_overlay(
                frame=result["annotated_frame"],
                snow_ratio=float(row["snow_ratio"]),
                snow_threshold=float(snow_iqr["upper_bound"]),
                stripe_count=int(row["stripe_count"]),
                stripe_threshold=float(stripe_iqr["upper_bound"]),
                status_text="ABNORMAL (IQR)" if is_abnormal else "NORMAL",
                is_abnormal=is_abnormal,
            )

            if is_abnormal:
                abnormal_path = abnormal_dir / f"abnormal_frame_{frame_idx}.jpg"
                cv2.imwrite(str(abnormal_path), annotated)
                abnormal_rows.append(
                    [
                        frame_idx,
                        round(float(row["snow_ratio"]), 4),
                        is_snow_abnormal,
                        int(row["stripe_count"]),
                        is_stripe_abnormal,
                        True,
                    ]
                )
            frame_idx += 1
            if total_frames:
                self._emit(progress, f"Annotated frame {frame_idx}/{total_frames}")

        cap.release()
        csv_path = result_dir / "abnormal_frames_data.csv"
        self._write_csv(
            csv_path,
            [
                "frame_index",
                "snow_ratio",
                "is_snow_abnormal",
                "stripe_count",
                "is_stripe_abnormal",
                "is_abnormal",
            ],
            abnormal_rows,
        )
        self._save_trend_plots(metrics_df, result_dir)

        return DetectionSummary(
            mode="video",
            input_source=str(video_path),
            output_dir=result_dir,
            total_items=len(metrics_df),
            abnormal_items=len(abnormal_rows),
            csv_path=csv_path if abnormal_rows else None,
        )

    def detect_stream(
        self,
        stream_source: str,
        output_dir: str | Path | None = None,
        progress: ProgressCallback | None = None,
        stop_event: Event | None = None,
        show_preview: bool = False,
    ) -> DetectionSummary:
        source: int | str
        source = int(stream_source) if str(stream_source).isdigit() else stream_source

        result_dir = self._prepare_output_dir("stream", output_dir)
        abnormal_dir = result_dir / "abnormal"
        abnormal_dir.mkdir(parents=True, exist_ok=True)

        stream_cfg = self.config.get("stream_detection", {})
        buffer_seconds = stream_cfg.get("buffer_seconds", 10)
        fps = stream_cfg.get("fps", 15)
        iqr_factor = stream_cfg.get("iqr_factor", 2.0)
        save_factor = stream_cfg.get("save_threshold", 6.0)
        smooth_factor = stream_cfg.get("threshold_smooth", 0.9)
        min_threshold_factor = stream_cfg.get("min_threshold_factor", 1.2)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open stream source: {stream_source}")

        buffer_size = max(1, int(buffer_seconds * fps))
        snow_buffer: list[float] = []
        stripe_buffer: list[float] = []
        self._emit(progress, f"Initializing stream baseline with {buffer_size} frames")
        while len(snow_buffer) < buffer_size:
            if stop_event and stop_event.is_set():
                cap.release()
                return DetectionSummary(
                    mode="stream",
                    input_source=str(stream_source),
                    output_dir=result_dir,
                    total_items=0,
                    abnormal_items=0,
                    csv_path=None,
                )
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError("Stream ended during baseline initialization")
            result = self.detector.detect(frame, need_annotate=False)
            snow_buffer.append(result["snow"]["snow_ratio"])
            stripe_buffer.append(result["stripe"]["stripe_count"])
            self._emit(progress, f"Buffered {len(snow_buffer)}/{buffer_size}")

        csv_path = result_dir / "abnormal_stream_data.csv"
        abnormal_rows: list[list[object]] = []
        total_frames = 0
        abnormal_count = 0
        prev_update_snow: float | None = None
        prev_update_stripe: float | None = None
        prev_save_snow: float | None = None
        prev_save_stripe: float | None = None
        start_time = time.time()

        try:
            while cap.isOpened():
                if stop_event and stop_event.is_set():
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                result = self.detector.detect(frame, frame_idx=total_frames, need_annotate=True)
                current_snow = result["snow"]["snow_ratio"]
                current_stripe = result["stripe"]["stripe_count"]
                annotated = result["annotated_frame"]

                update_snow = detect_outliers(snow_buffer, iqr_factor=iqr_factor)["upper_bound"]
                update_stripe = detect_outliers(stripe_buffer, iqr_factor=iqr_factor)["upper_bound"]
                save_snow = detect_outliers(snow_buffer, iqr_factor=save_factor)["upper_bound"]
                save_stripe = detect_outliers(stripe_buffer, iqr_factor=save_factor)["upper_bound"]

                save_snow = max(save_snow, update_snow * min_threshold_factor)
                save_stripe = max(save_stripe, update_stripe * min_threshold_factor)

                if prev_update_snow is not None:
                    update_snow = smooth_factor * prev_update_snow + (1 - smooth_factor) * update_snow
                    save_snow = smooth_factor * prev_save_snow + (1 - smooth_factor) * save_snow
                if prev_update_stripe is not None:
                    update_stripe = smooth_factor * prev_update_stripe + (1 - smooth_factor) * update_stripe
                    save_stripe = smooth_factor * prev_save_stripe + (1 - smooth_factor) * save_stripe

                prev_update_snow = update_snow
                prev_update_stripe = update_stripe
                prev_save_snow = save_snow
                prev_save_stripe = save_stripe

                above_update = current_snow > update_snow or current_stripe > update_stripe
                above_save = current_snow > save_snow or current_stripe > save_stripe

                if not above_update:
                    snow_buffer.append(current_snow)
                    stripe_buffer.append(current_stripe)
                    if len(snow_buffer) > buffer_size:
                        snow_buffer.pop(0)
                        stripe_buffer.pop(0)

                status_text = "ALARM" if above_save else "WARNING" if above_update else "NORMAL"
                annotated = self._add_threshold_overlay(
                    frame=annotated,
                    snow_ratio=current_snow,
                    snow_threshold=save_snow,
                    stripe_count=int(current_stripe),
                    stripe_threshold=save_stripe,
                    status_text=status_text,
                    is_abnormal=above_save,
                )

                if above_save:
                    abnormal_count += 1
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    abnormal_path = abnormal_dir / f"abnormal_{timestamp}_frame{total_frames}.jpg"
                    cv2.imwrite(str(abnormal_path), annotated)
                    abnormal_rows.append(
                        [
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            total_frames,
                            round(current_snow, 4),
                            round(update_snow, 4),
                            round(save_snow, 4),
                            current_snow > save_snow,
                            int(current_stripe),
                            round(update_stripe, 4),
                            round(save_stripe, 4),
                            current_stripe > save_stripe,
                            str(abnormal_path),
                        ]
                    )

                total_frames += 1
                elapsed = time.time() - start_time
                fps_text = total_frames / elapsed if elapsed > 0 else 0.0
                self._emit(progress, f"Frames: {total_frames} | Alarms: {abnormal_count} | FPS: {fps_text:.1f}")

                if show_preview:
                    cv2.imshow("Noise Detect Stream", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()

        self._write_csv(
            csv_path,
            [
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
            ],
            abnormal_rows,
        )

        return DetectionSummary(
            mode="stream",
            input_source=str(stream_source),
            output_dir=result_dir,
            total_items=total_frames,
            abnormal_items=abnormal_count,
            csv_path=csv_path if abnormal_rows else None,
        )

    def _collect_image_paths(self, image_dir: Path) -> list[Path]:
        extensions = tuple(self.config.get("global", {}).get("supported_img_extensions", [".jpg", ".jpeg", ".png", ".bmp"]))
        return sorted(path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions)

    def _prepare_output_dir(self, mode: str, output_dir: str | Path | None) -> Path:
        result_dir = resolve_output_dir(self.config, mode, output_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        return result_dir

    def _write_csv(self, csv_path: Path, header: list[str], rows: list[list[object]]) -> None:
        if not rows:
            return
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def _save_trend_plots(self, metrics_df: pd.DataFrame, output_dir: Path) -> None:
        if metrics_df.empty:
            return
        self.plotter.plot_trend_with_outliers(
            df=metrics_df.copy(),
            metric_name="snow_ratio",
            save_path=str(output_dir / "snow_ratio_trend.png"),
            title="Snow Ratio Trend",
        )
        self.plotter.plot_trend_with_outliers(
            df=metrics_df.copy(),
            metric_name="stripe_count",
            save_path=str(output_dir / "stripe_count_trend.png"),
            title="Stripe Count Trend",
        )

    def _emit(self, progress: ProgressCallback | None, message: str) -> None:
        if progress:
            progress(message)

    def _add_threshold_overlay(
        self,
        frame,
        snow_ratio: float,
        snow_threshold: float,
        stripe_count: int,
        stripe_threshold: float,
        status_text: str,
        is_abnormal: bool,
    ):
        annotation_cfg = self.config.get("frame_detection", {}).get("annotation", {})
        font_scale = annotation_cfg.get("font_scale", 0.7)
        thickness = annotation_cfg.get("thickness", 2)
        normal_color = tuple(annotation_cfg.get("normal_color", [0, 255, 0]))
        abnormal_color = tuple(annotation_cfg.get("abnormal_color", [0, 0, 255]))
        color = abnormal_color if is_abnormal else normal_color

        cv2.putText(frame, f"Snow: {snow_ratio:.2f}/{snow_threshold:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        cv2.putText(frame, f"Stripe: {stripe_count}/{stripe_threshold:.0f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        cv2.putText(frame, status_text, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        return frame
