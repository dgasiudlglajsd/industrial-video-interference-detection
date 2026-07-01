from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "global": {
        "output": {
            "stream_results_dir": "stream_results",
            "video_results_dir": "video_results",
            "image_results_dir": "image_results",
        },
        "show_process": True,
        "supported_img_extensions": [".jpg", ".jpeg", ".png", ".bmp"],
    },
    "stream_detection": {
        "stream_url": 0,
        "buffer_seconds": 10,
        "fps": 15,
        "iqr_factor": 2.0,
        "save_threshold": 6.0,
        "threshold_smooth": 0.9,
        "min_threshold_factor": 1.2,
    },
    "video_detection": {
        "iqr_factor": 3.0,
        "default_fps": 15,
        "min_data_length": 4,
    },
    "image_detection": {
        "iqr_factor": 1.5,
    },
    "frame_detection": {
        "annotation": {
            "font_scale": 0.7,
            "thickness": 2,
            "normal_color": [0, 255, 0],
            "abnormal_color": [0, 0, 255],
        }
    },
    "snow_detector": {
        "residual_k": 1.0,
        "laplacian_k": 1.0,
        "median_blur_kernel": 3,
        "laplacian_depth": "cv2.CV_32F",
    },
    "stripe_detector": {
        "grid_size": [30, 30],
        "manual_extra": 20,
        "area_threshold": 10,
        "fft_shift": True,
    },
    "outlier_detection": {
        "iqr_factor": 1.5,
    },
    "plotter": {
        "fig_size": [12, 6],
        "dpi": 300,
        "outlier_marker": {
            "size": 60,
            "color": "red",
            "marker": "^",
        },
        "line_style": {
            "trend_line_width": 1.5,
            "bound_line_style": "--",
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    if not config_path:
        return _deep_merge(config, overrides) if overrides else config

    path = Path(config_path)
    if not path.exists():
        return _deep_merge(config, overrides) if overrides else config

    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}

    if not isinstance(loaded, dict):
        return _deep_merge(config, overrides) if overrides else config

    config = _deep_merge(config, loaded)
    return _deep_merge(config, overrides) if overrides else config


def resolve_output_dir(config: dict[str, Any], mode: str, base_dir: str | Path | None = None) -> Path:
    output_config = config.get("global", {}).get("output", {})
    defaults = {
        "image": output_config.get("image_results_dir", "image_results"),
        "video": output_config.get("video_results_dir", "video_results"),
        "stream": output_config.get("stream_results_dir", "stream_results"),
    }
    relative_dir = defaults[mode]
    if base_dir:
        return Path(base_dir)
    return Path(relative_dir)
