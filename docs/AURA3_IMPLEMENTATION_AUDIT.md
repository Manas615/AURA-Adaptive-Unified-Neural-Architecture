# AURA 3.0 implementation audit and dependency map

Audit baseline: consolidated AURA source tree as inspected on 2026-11-19. This document distinguishes implemented code from artifacts and evidence; code presence does not establish a trained predictor or measured research result.

## Current architecture and status

| Area | Existing implementation | Status / evidence gap |
|---|---|---|
| Adaptive model | Shared-weight 12-block PyTorch supernetwork, width/depth slices, exits, distillation, progressive shrinking, quantization and ONNX export | Trained checkpoint and twelve validated ONNX subnets exist. Optuna/Ray hardware-aware constrained NAS and requested precision/backend search pipeline are absent. |
| Phase 2 HCP | Profiling, schema validation, device-grouped HCP training/inference, MC-dropout uncertainty, conformal calibration, chance constraints and few-shot device correction | Source and smoke profile exist; no fitted HCP checkpoint or separate calibration-device artifact. Smoke data is single-host and must not be presented as cross-device evidence. |
| Phase 3 adaptation | Runtime controller, switching hysteresis/cache, feedback, bandit/rule paths and simulated scenario runner | Existing controller remains the safe baseline. |
| AURA 2 research modules | GRU/LSTM/TCN forecasting, input difficulty/shift, few-shot calibration, thermal predictor, Pareto safe controller, explanations and ablation manifest | Implemented as opt-in modules. No real multi-device time series, energy labels, sustained phone thermal traces, or measured ablation study is present. Current forecast horizons are sample steps unless data is sampled at specified intervals. |
| Phase 4 Android | Kotlin/Compose source, CPU ONNX Runtime Mobile path, local model assets, basic monitoring/adaptation, Python parity validation | ONNX parity is measured on the host. No Android SDK, Gradle executable, ADB device, or APK build validation is available in this workspace. GPU/NPU provider is not claimed. |
| Digital twin / RL | Small simulated CPU, memory and workload stress helpers | No heterogeneous hardware twin, Gymnasium environment, SB3 PPO/A2C/DQN training or policy evaluation. |
| Federated learning | None | Flower client/server, client sampling, non-IID simulation, privacy and communication experiments absent. |
| Research platform | CSV/JSON reports, experiment helper code, YAML configuration | FastAPI service, PostgreSQL metadata, MLflow, DVC pipelines, Docker Compose, Prometheus/Grafana and OpenTelemetry are absent. |
| Validation | Existing unit/integration tests and host ONNX parity report | No property-based suite, CI pipeline, real-device sustained workload, cross-family split results, multi-seed significance report or measured energy comparison. |

## Dependency map and implementation order

```mermaid
flowchart TD
  A[Phase 1 supernetwork and exported candidates] --> B[Validated device/workload dataset]
  B --> C[Digital twin and workload models]
  B --> D[HCP uncertainty and temporal forecasting]
  C --> E[Gymnasium environment and hard safety shield]
  D --> E
  A --> F[Input difficulty and candidate quality]
  D --> G[Constrained NAS and configuration profiles]
  F --> H[Unified predictive safe controller]
  G --> H
  E --> H
  H --> I[Android adapter and offline deployment]
  B --> J[Experiment tracking, versioning, reports]
  C --> J
  D --> J
  E --> J
  J --> K[Real-device evaluation and statistical analysis]
  B --> L[Optional federated HCP]
```

Recommended delivery order: (1) data contracts and measurement provenance; (2) configurable simulator validated against collected real traces; (3) predictive/HCP artifacts with device-family splits; (4) safety shield and rule/predictive baselines; (5) RL only after simulator and shield validation; (6) constrained NAS and experiment tracking; (7) optional federated HCP; (8) Android build/device validation; (9) multi-seed measured evaluation. Offline inference remains independent of backend services.

## Evidence policy

Rows and reports must carry `measurement_type=measured` or `simulated`. Simulated twin output is useful for controlled policy development, not evidence of real-device performance. Unsupported sensors/objectives remain unavailable. Claims of calibration, safety probability, device generalization, thermal stability or energy savings require their corresponding held-out measured data. The environment currently lacks the device population and Android toolchain needed to complete those evaluations.
