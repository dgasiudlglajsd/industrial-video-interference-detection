import cv2
import numpy as np
from typing import Dict


class StripeDetector:
    """Detect stripe interference using FFT analysis and connected components."""

    def __init__(
        self,
        grid_size: tuple = (30, 30),
        manual_extra: int = 20,
        area_threshold: int = 10,
        fft_shift: bool = True,
    ):
        self.grid_size = grid_size
        self.manual_extra = manual_extra
        self.area_threshold = area_threshold
        self.fft_shift = fft_shift

    def detect(self, frame: np.ndarray, frame_idx: int) -> Dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f) if self.fft_shift else f
        magnitude = np.abs(fshift)
        log_magnitude = np.log1p(magnitude)
        spec_norm = cv2.normalize(log_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        binary_otsu = self._blockwise_binarization(spec_norm)
        stripe_count = self._count_large_components(binary_otsu)

        return {
            "frame_idx": frame_idx,
            "stripe_count": stripe_count,
        }

    def _blockwise_binarization(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        h_grid, w_grid = self.grid_size
        h_step = h // h_grid
        w_step = w // w_grid
        result = np.zeros_like(image)

        for i in range(h_grid):
            for j in range(w_grid):
                y1 = i * h_step
                y2 = (i + 1) * h_step if i < h_grid - 1 else h
                x1 = j * w_step
                x2 = (j + 1) * w_step if j < w_grid - 1 else w
                block = image[y1:y2, x1:x2]

                otsu_thresh, _ = cv2.threshold(block, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                adjusted_thresh = min(255, otsu_thresh + self.manual_extra)
                _, bin_block = cv2.threshold(block, adjusted_thresh, 255, cv2.THRESH_BINARY)

                result[y1:y2, x1:x2] = bin_block
        return result

    def _count_large_components(self, binary_image: np.ndarray) -> int:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_image)
        return np.sum(stats[1:, cv2.CC_STAT_AREA] >= self.area_threshold)
