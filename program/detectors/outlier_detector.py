import os
from typing import Dict, List, Union

import pandas as pd
import yaml


def _get_default_iqr_factor(config_path="config.yaml"):
    """Read the default IQR factor from the config file."""
    try:
        if not os.path.exists(config_path):
            return 1.5

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        return config.get("outlier_detection", {}).get("iqr_factor", 1.5)
    except Exception as e:
        print(f"Warning: failed to load outlier config: {e}. Falling back to IQR factor 1.5.")
        return 1.5


def detect_outliers(
    data: Union[List[float], pd.Series],
    iqr_factor: float = None,
    config_path="config.yaml",
) -> Dict:
    """Detect outliers using the interquartile range method."""
    if iqr_factor is None:
        iqr_factor = _get_default_iqr_factor(config_path)

    if not isinstance(data, pd.Series):
        data = pd.Series(data)

    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - iqr_factor * iqr
    upper_bound = q3 + iqr_factor * iqr

    outliers = data[(data < lower_bound) | (data > upper_bound)]
    is_outlier = data.index.isin(outliers.index)

    return {
        "outliers": outliers,
        "is_outlier": is_outlier,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "used_iqr_factor": iqr_factor,
    }
