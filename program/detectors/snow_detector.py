import cv2
import numpy as np
from typing import Dict


class SnowDetector:
    """Detect snowflake-like noise using residual and Laplacian analysis."""

    def __init__(
        self,
        residual_k: float = 1.0,
        laplacian_k: float = 1.0,
        median_blur_kernel: int = 3,
        laplacian_depth: int = cv2.CV_32F,
    ):
        self.residual_k = residual_k
        self.laplacian_k = laplacian_k
        self.median_blur_kernel = median_blur_kernel
        self.laplacian_depth = laplacian_depth

    def detect(self, frame: np.ndarray, frame_idx: int) -> Dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        median = cv2.medianBlur(gray, self.median_blur_kernel)
        residual = cv2.absdiff(gray, median)
        res_mean = np.mean(residual)
        res_std = np.std(residual)
        res_threshold = res_mean + self.residual_k * res_std
        residual_mask = (residual > res_threshold).astype(np.uint8) * 255

        laplacian = cv2.Laplacian(gray, self.laplacian_depth)
        laplacian_abs = np.abs(laplacian)
        lap_mean = np.mean(laplacian_abs)
        lap_std = np.std(laplacian_abs)
        lap_threshold = lap_mean + self.laplacian_k * lap_std
        laplacian_mask = (laplacian_abs > lap_threshold).astype(np.uint8) * 255

        snow_mask = cv2.bitwise_or(residual_mask, laplacian_mask)

        snow_pixel_count = np.sum(snow_mask > 0)
        total_pixels = gray.shape[0] * gray.shape[1]
        snow_ratio = (snow_pixel_count / total_pixels) * 100

        return {
            "frame_idx": frame_idx,
            "snow_ratio": snow_ratio,
        }
