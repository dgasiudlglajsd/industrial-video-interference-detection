from __future__ import annotations

import cv2

from .app_config import load_config
from .detectors.snow_detector import SnowDetector
from .detectors.stripe_detector import StripeDetector


class FrameDetector:
    def __init__(self, config_path: str | None = None, config_override: dict | None = None) -> None:
        self.config = load_config(config_path, overrides=config_override)
        annotation_cfg = self.config.get("frame_detection", {}).get("annotation", {})
        self.annotation_config = {
            "font_scale": annotation_cfg.get("font_scale", 0.7),
            "thickness": annotation_cfg.get("thickness", 2),
            "normal_color": annotation_cfg.get("normal_color", [0, 255, 0]),
            "abnormal_color": annotation_cfg.get("abnormal_color", [0, 0, 255]),
        }

        snow_cfg = self.config.get("snow_detector", {})
        laplacian_depth_name = str(snow_cfg.get("laplacian_depth", "cv2.CV_32F")).split(".")[-1]
        laplacian_depth = getattr(cv2, laplacian_depth_name, cv2.CV_32F)
        self.snow_detector = SnowDetector(
            residual_k=snow_cfg.get("residual_k", 1.0),
            laplacian_k=snow_cfg.get("laplacian_k", 1.0),
            median_blur_kernel=snow_cfg.get("median_blur_kernel", 3),
            laplacian_depth=laplacian_depth,
        )

        stripe_cfg = self.config.get("stripe_detector", {})
        self.stripe_detector = StripeDetector(
            grid_size=tuple(stripe_cfg.get("grid_size", [30, 30])),
            manual_extra=stripe_cfg.get("manual_extra", 20),
            area_threshold=stripe_cfg.get("area_threshold", 10),
            fft_shift=stripe_cfg.get("fft_shift", True),
        )

    def detect(self, frame, frame_idx: int = 0, need_annotate: bool = True) -> dict:
        snow_result = self.snow_detector.detect(frame, frame_idx)
        stripe_result = self.stripe_detector.detect(frame, frame_idx)
        annotated_frame = frame.copy()
        if need_annotate:
            annotated_frame = self._annotate(annotated_frame, snow_result, stripe_result)
        return {
            "frame_idx": frame_idx,
            "snow": snow_result,
            "stripe": stripe_result,
            "annotated_frame": annotated_frame,
        }

    def _annotate(self, frame, snow_result: dict, stripe_result: dict):
        font_scale = self.annotation_config["font_scale"]
        thickness = self.annotation_config["thickness"]
        color = tuple(self.annotation_config["normal_color"])
        cv2.putText(frame, f"Snow: {snow_result['snow_ratio']:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        cv2.putText(frame, f"Stripe: {stripe_result['stripe_count']}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        return frame
