# AURA Phase 2: Hardware Compatibility Predictor

Phase 2 consumes the Phase 1 shared-weight checkpoint and configuration catalog. It does not recreate or retrain Phase 1. Hardware capability fields that cannot be accessed are recorded as unavailable; energy and GPU utilization remain null unless a supported measurement source is added.

## Collect measurements

From repository root, run `python -m aura.profiling.benchmark_collector --help` for module context, or use:

```python
from aura.profiling.benchmark_collector import benchmark_all
benchmark_all("checkpoints/aura_phase1_best.pt", warmup=10, repeats=50)
```

The collector benchmarks every entry from `configs/model.yaml`, synchronizes CUDA, preserves per-run raw latency/RSS records, and writes validated CSV plus Parquet when a Parquet engine is installed. Process RSS is a process-level memory observation, not device peak allocation. Accuracy requires running Phase 1 evaluation and is not fabricated by this timing collector.

## Train and predict

```powershell
python -m aura.hardware_predictor.train_hcp results/hardware_profiles/hardware_profiles.csv
```

Training uses a device-group holdout, a multi-output dropout MLP, and Random Forest/Gradient Boosting comparisons (XGBoost when installed). It emits `checkpoints/hcp/hcp.pt`, `preprocessor.joblib`, and `evaluation.json`. Very small datasets may not contain enough distinct devices for a meaningful holdout; the report's device lists make that limitation visible. The target set includes only columns with enough measured observations. Monte Carlo dropout intervals describe model uncertainty, not a calibrated guarantee.

## Selection API

`aura.optimization.select_configurations(candidates, hcp, constraints, weights)` screens resource limits, retains the non-dominated Pareto set, then minimizes configurable normalized objectives. Candidate dicts must include the same input fields used at training. Add strict safety margins to constraints when operating in production.

## Method and limits

Each run records UTC timestamp, checkpoint, backend, host profile, warm-up/repeat counts, latency distribution, RSS, and thermal/resource snapshot. `device_id` is a stable host-derived pseudonymous identifier used for device-level splits. CPU/GPU utilization sampled by this portable collector is point-in-time host utilization, not isolated per-inference attribution. Energy, NPU availability, temperature, Android version, and GPU utilization are explicitly unavailable when unsupported. Keep raw data and rerun under controlled idle/load conditions for thermal experiments. Experiment comparisons are meaningful only with multiple device families and repeated conditions.

CSV is always emitted. Parquet emission requires `pyarrow` or `fastparquet`. Install `psutil`, `pandas`, `joblib`, and optionally `xgboost` via requirements.
