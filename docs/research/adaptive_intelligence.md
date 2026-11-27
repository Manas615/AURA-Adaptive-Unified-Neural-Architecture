# AURA 2.0 research extensions

For the broader AURA 3 platform audit and dependency-ordered roadmap, see
[`AURA3_IMPLEMENTATION_AUDIT.md`](../AURA3_IMPLEMENTATION_AUDIT.md).
The first AURA 3 addition is `aura.digital_twin.environment.digital_twin`: it provides
configurable heterogeneous profiles, first-order RC thermal/power dynamics,
resource/workload traces, and an optional Gymnasium wrapper. It is explicitly a
simulator and must not be reported as Android measurements. Optional packages
are listed in the repository-level `requirements-research.txt`.

These are opt-in research modules layered on the existing Phase 2/3 implementations. They do not replace the original HCP or runtime behavior. None of the new predictors has been trained from the repository's present measurements: `results/hardware_profiles/smoke` is a single-host, four-configuration timing sample, not a temporal trace or multi-device training set. There are no measured phone traces, energy labels, sustained thermal traces, or trained Phase 2 HCP artifact. The modules therefore fail or return explicit unavailable states when their required measurements are missing.

## Component architecture

```mermaid
flowchart LR
  subgraph collect[Measured data and split boundaries]
    SENSOR[Hardware/resource samples]
    BENCH[Per-configuration inference outcomes]
    TRACE[Sustained thermal and battery traces]
    SENSOR --> PROFILE[Timestamped device profiles]
    BENCH --> PROFILE
    TRACE --> PROFILE
    PROFILE --> SPLIT[Device / family grouped splits]
  end
  subgraph learn[Predictors and calibration]
    SPLIT --> TEMP[GRU / LSTM / TCN forecaster]
    SPLIT --> HCP[Phase 2 HCP]
    HCP --> MC[MC-dropout predictive draws]
    CAL[Calibration-only devices] --> CONF[Conformal intervals]
    MC --> CONF
    SPLIT --> EMB[Hardware device embedding]
    EMB --> LOCAL[Few-shot local residual]
    SPLIT --> THERM[Thermal cost predictor]
  end
  subgraph request[Per-request decision]
    STATE[Live context] --> CTRL[MultiObjectiveSafeController]
    TEMP --> CTRL
    CONF --> CTRL
    LOCAL --> CTRL
    THERM --> CTRL
    INPUT[Input tensor] --> DIFF[Complexity / shift]
    DIFF --> CTRL
    CTRL --> SAFE[Hard limits + chance constraints]
    SAFE --> PARETO[Pareto front + weighted utility]
    PARETO --> STABLE[Cooldown / hysteresis]
    STABLE --> EXEC[Phase 1 executor / optional early exit]
    EXEC --> EXPL[Explanation and outcome record]
    EXPL --> STATE
  end
```

### Interfaces and ownership

| Component | Module | Interface | Training/evaluation split |
|---|---|---|---|
| Resource forecast | `temporal.py` | `train_temporal(frame, architecture, ...) -> (model, report)`; `TemporalForecastAdapter(context, history) -> {horizon: targets}` | Entire devices held out; scaler statistics are fit on train windows and saved with the model |
| HCP uncertainty | `src/aura/hardware_predictor/inference.py` | `HCP.predict(rows, samples) -> targets + intervals + predictive draws` | HCP train devices, held-out evaluation devices, and conformal calibration devices must be distinct |
| Risk gate | `src/aura/optimization/chance_constraints.py` | `chance_constrained(candidates, draws, limits, risk)` | Required constraints with missing/insufficient draws reject the candidate |
| Device calibration | `few_shot.py` | `DeviceEmbedding.fit_base(...)`; `calibrate_device(..., safe_limits=...)` | Train on known devices; reserve an unseen family and later operations for evaluation |
| Input difficulty and exits | `input_difficulty.py`, `checkpoints/hcp/adaptive_supernetwork.py` | `estimate(tensor, logits)` and `forward_adaptive(...)` | Distribution-shift references must be fit on a declared in-distribution calibration set |
| Thermal forecast | `thermal.py` | `build_sustained_thermal_rows(...)`; `ThermalCostPredictor.fit/predict` | Requires explicitly measured rows and held-out devices; same-config adjacent temperature samples form labels |
| Joint controller | `multi_objective.py` | `select(context, candidates, hcp_predictions, forecasts, input_tensor, ...)` | Enforces configured safety/risk limits before Pareto ranking |
| Runtime integration | `src/aura/runtime/aura_controller.py` | Optional `research_controller`, `resource_forecaster`, `thermal_predictor`, `adaptive_exit` arguments | Existing static/rule/HCP/bandit paths remain available as baselines/fallbacks |

The controller accepts predictor objects through explicit interfaces instead of importing training code into the inference hot path. Runtime feedback can be consumed by the temporal adapter; training and recalibration remain offline operations. Phase 1 weights are never updated during inference.

## Extension modules

- `temporal.py`: GRU, LSTM and TCN multi-horizon forecasters. Windows are grouped by device and hold out entire devices. Horizons are sample steps, not assumed seconds. Missing target sensors are masked instead of filled with fabricated labels. Use `save_forecaster`/`load_forecaster` to preserve train-only scaling metadata with the checkpoint; the adapter consumes runtime history only after that artifact is supplied.
- `src/aura/hardware_predictor/uncertainty.py`: MC dropout and split conformal intervals. MC dropout alone is marked uncalibrated. `calibrate_hcp.py` requires separate calibration devices that do not overlap HCP train or held-out evaluation devices; `src/aura/experiments/hcp/uncertainty_evaluation.py` compares deterministic point prediction, MC mean error, interval coverage and width.
- `src/aura/optimization/chance_constraints.py`: empirical predictive violation probability for memory/latency risk limits.
- `few_shot.py`: hardware feature embedding with a device-local ridge residual; `few_shot_evaluation.py` requires unseen device families, explicit safe-operation latency/memory limits, and measures calibration overhead and operations.
- `input_difficulty.py`: image statistics, prediction entropy/margin, reference Mahalanobis shift and early-exit decision helper. Phase 1 now has a separate `forward_adaptive` method that can stop at trained exits and abstain; the existing `forward` API is unchanged.
- `thermal.py`: sustained measured temperature change target construction and model. Simulated rows are rejected; fit reports held-out device MAE and residual spread. Real traces must include temperature, timestamps, configuration and repeated sustained conditions.
- `multi_objective.py`: forecast-aware Pareto selection, chance constraints, switching cost and an explicit capacity prior for difficult inputs. That prior is a policy heuristic until task accuracy is measured.
- `experiments.py`: seeded device-held-out GRU/LSTM/TCN comparisons and real event-based adaptation lead time.

## Connecting to Phase 3

Pass `research_controller=MultiObjectiveSafeController(...)` to `AURARuntimeController`. A `resource_forecaster` callback can be a `TemporalForecastAdapter` with the measured window length and trained scaling metadata. A fitted `ThermalCostPredictor` can be passed as `thermal_predictor`. Set `adaptive_exit=True` to use the Phase 1 dynamic early-exit path. `AdaptationScheduler` optionally records timestamped measured resource samples at its configured interval. The controller keeps existing HCP/rule fallback behavior when optional artifacts are absent and records structured explanations, constraints, uncertainty, predicted benefit, actual latency and switching outcomes.

The default risk allowance is 1%; set it from the application's safety budget and calibrate probabilities against a device-disjoint calibration set. The empirical chance-constraint path requires at least `ceil(1 / risk_budget)` predictive draws for each required metric and conformal calibration; for a 1% risk budget that means at least 100 draws. Missing metrics, insufficient draws, or uncalibrated intervals fail closed to the Phase 3 rule fallback. Never interpret an uncalibrated MC-dropout interval as a guaranteed risk bound.

## Data preparation and training workflow

Each measurement row should identify its device, family, timestamp, workload, candidate network configuration, backend, and actual measured targets. Keep device IDs stable across rows. Mark real observations `measurement_type=measured`; keep simulation outputs in separate files and label them `simulated`. Do not fill unsupported battery, temperature, energy, accuracy, or memory fields with invented values. The temporal loader masks absent target sensors and reports which targets were trainable.

The profiling collector can create initial real rows on the current host:

```powershell
python -m aura.profiling.benchmark_collector `
  --checkpoint checkpoints/aura_phase1_best.pt `
  --warmup 10 --repeats 50 `
  --output results/hardware_profiles/device_a
```

This is per-configuration benchmarking, not yet a temporal trace. For forecasting, record live resource samples at a controlled interval over varied workloads on several devices, join actual inference outcomes by timestamp/device/configuration, then train with the device-group split:

```python
import pandas as pd
from aura.resource_prediction.temporal import train_temporal

history = pd.read_csv("measured_device_timeseries.csv")
model, report = train_temporal(
    history, architecture="gru", window=16,
    horizons=(1, 2, 4), epochs=30, seed=17,
    save_path="checkpoints/forecasting/resource_gru.pt",
)
print(report)
```

Run `temporal_ablation(history, seeds=(17, 29, 43))` to compare GRU, LSTM and TCN with grouped device holdout. The report includes per-horizon/per-target MAE, across-seed standard deviation and a 95% interval for the mean. Horizons are sample indices; record the sample interval alongside the experiment before converting them to elapsed-time horizons.

HCP model training and interval calibration are distinct steps. The calibration file is accepted only when device IDs do not overlap HCP training or HCP held-out evaluation devices:

```powershell
python -m aura.hardware_predictor.train_hcp results/hardware_profiles/combined_measured_profiles.csv
python -m aura.hardware_predictor.calibrate_hcp separate_calibration_devices.csv --coverage 0.95
```

The supplied HCP data must have enough devices for the grouped train/evaluation split and enough nonmissing rows for each target. Calibrate only after the training report exists. To compare deterministic point prediction against MC-dropout estimates, call `compare_hcp_uncertainty` with a device-disjoint evaluation set.

Few-shot evaluation requires a held-out hardware family and explicit safety bounds for calibration operations. The calibration measurements are taken from the start of that device trace; later operations are used for error measurement. The returned record includes operation count and calibration runtime. Thermal labels can be derived with `build_sustained_thermal_rows` only from adjacent measured temperatures for the same device and network configuration, within the configured sample gap.

## Joint decision semantics

`MultiObjectiveSafeController` first uses the most restrictive forecasted available RAM and resource state across supplied horizons. It rejects point-estimated memory overruns, configured quality-floor failures, predicted extreme CPU/thermal states, and chance-constraint failures. It then forms a Pareto set over whichever measured/predicted objectives exist and applies normalized configurable weights for latency, memory, energy, thermal cost, quality, and switching cost. Unknown objective values are omitted from utility; they are not silently treated as measurements. When uncertainty is required, missing conformal calibration or missing predictive draws returns no advanced recommendation so Phase 3 can use its safe fallback.

Input complexity adds a small documented capacity prior to the utility. It is a heuristic encouraging larger subnets on difficult inputs, not an accuracy prediction. Measured prediction quality, input entropy and shift are included in the decision explanation when available. `forward_adaptive` evaluates trained exit heads and runs deeper when confidence/entropy criteria fail or distribution shift is detected; it returns exit depth and abstention status for each sample.

Every runtime result can record previous and selected configuration, resource state before and after a switch, HCP predictions, uncertainty, the triggering constraint, expected benefit, actual latency/memory, switch count and switching overhead. Use `event["explanation"]` for the structured reason and `event["context"]` for the input state.

## Validation status and protocol

Run `python -m pytest tests/unit tests/integration -q -p no:cacheprovider` for component checks. `temporal_ablation` needs continuous timestamped histories from multiple devices, split by device, and reports results by seed. For few-shot tests, reserve entire hardware families, use only safe calibration operations, and evaluate on later unseen operations. For thermal tests, collect measured temperature over sustained inference; simulations must be reported separately. The current workspace cannot complete multiple real-device, thermal, battery, energy, distribution-shift, or significance experiments. No research performance claims are made from unit fixtures or the prior single-host smoke benchmark.

### Implementation and evidence status

| Extension | Code path | Current evidence |
|---|---|---|
| Temporal GRU/LSTM/TCN | `temporal.py`, `experiments.py` | Model-shape/checkpoint unit tests only; no timestamped multi-device training set |
| HCP uncertainty/calibration | `src/aura/hardware_predictor/uncertainty.py`, `calibrate_hcp.py` | Utilities implemented; HCP and calibration artifacts absent |
| Few-shot device calibration | `few_shot.py`, `few_shot_evaluation.py` | Calibration logic tested with explicitly labeled unit fixtures; no real unseen family |
| Difficulty-aware inference | `input_difficulty.py`, Phase 1 `forward_adaptive` | Exit behavior and utility tests; no shifted real image evaluation |
| Thermal management | `thermal.py` | Requires real adjacent temperature traces on at least two devices; none available |
| Joint safety/explanations | `multi_objective.py`, Phase 3 controller | Constraint/explanation unit tests; no calibrated runtime HCP input |
| Multi-device ablations | `ablation_suite.py`, `experiments.py` | Experiment definitions/helpers only; no research result table generated |
