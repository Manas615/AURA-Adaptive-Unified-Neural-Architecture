"""Build timestamped CSV/Parquet profile tables from raw benchmark records."""
from pathlib import Path
import pandas as pd
from .schema import PROFILE_COLUMNS
from .data_validator import validate_profiles


def write_profiles(records, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    if "measurement_timestamp" not in frame:
        frame["measurement_timestamp"] = pd.Timestamp.now(tz="UTC").isoformat()
    for column in PROFILE_COLUMNS:
        if column not in frame: frame[column] = None
    clean = validate_profiles(frame)
    clean.to_csv(out / "hardware_profiles.csv", index=False)
    try: clean.to_parquet(out / "hardware_profiles.parquet", index=False)
    except (ImportError, ModuleNotFoundError): pass
    frame.to_csv(out / "hardware_profiles_raw.csv", index=False)
    clean[["device_id", "device_family", "processor", "cpu_cores", "ram_total", "gpu_available", "npu_available"]].drop_duplicates("device_id").to_csv(out / "devices.csv", index=False)
    clean[["model_depth", "model_width", "precision", "execution_backend"]].drop_duplicates().to_csv(out / "configurations.csv", index=False)
    return clean
