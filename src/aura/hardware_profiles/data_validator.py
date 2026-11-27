import pandas as pd
from .schema import PROFILE_COLUMNS, NUMERIC_COLUMNS, OPTIONAL_PROFILE_COLUMNS


def validate_profiles(frame, require_targets=True):
    missing_cols = sorted(set(PROFILE_COLUMNS) - set(frame.columns))
    if missing_cols:
        raise ValueError(f"Missing profile columns: {missing_cols}")
    data = frame.copy()
    for col in OPTIONAL_PROFILE_COLUMNS:
        if col not in data:data[col]=None
    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    required = ["device_id", "model_depth", "model_width", "inference_latency"] if require_targets else ["device_id", "model_depth", "model_width"]
    data = data.dropna(subset=required)
    data = data[(data.inference_latency > 0) & (data.model_depth >= 1) & (data.model_width >= 1)]
    for col, lo, hi in [("battery_level", 0, 1), ("cpu_utilization", 0, 100), ("memory_pressure", 0, 1), ("prediction_accuracy", 0, 1)]:
        data = data[data[col].isna() | data[col].between(lo, hi)]
    return data.reset_index(drop=True)
