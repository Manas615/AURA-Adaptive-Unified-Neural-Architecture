# AURA functional source layout

Python source is organized by technical function beneath `src/aura/`. There
are no source subtrees for Phase 1, Phase 2, Phase 3, or Phase 4. The phases
remain useful milestones in the project history, but their code now shares
functional packages.

```text
AURA/
├── configs/                       # shared model, hardware, training, NAS, RL, twin, etc.
├── data/                           # raw, processed, external, measured, simulated
├── checkpoints/                    # supernetwork, HCP, forecast, NAS, RL, federated
├── src/aura/
│   ├── models/                     # adaptive shared-weight neural network
│   ├── training/                   # training, distillation, shrinking
│   ├── quantization/               # quantization and calibration
│   ├── evaluation/                 # accuracy and model benchmarks
│   ├── datasets/                   # CIFAR-100 loader and metadata
│   ├── profiling/                  # hardware detection and benchmark collection
│   ├── hardware_profiles/          # dataset schema, validation, profile builder
│   ├── hardware_predictor/         # HCP, uncertainty, training, calibration
│   ├── resource_prediction/        # temporal forecasting
│   ├── optimization/               # candidate constraints and Pareto utilities
│   ├── intelligence/               # input difficulty, few-shot and thermal models
│   ├── runtime/                    # orchestration and inference execution
│   ├── policy_engine/              # rule and contextual bandit policies
│   ├── safety_controller/          # joint constrained controller
│   ├── feedback/                   # runtime feedback and history
│   ├── switching/                  # hysteresis, cooldown and model cache
│   ├── digital_twin/               # device and workload simulation
│   ├── nas/                        # architecture search interfaces
│   ├── autonomous_agent/           # RL environment and agent interfaces
│   ├── federated/                  # optional federated HCP interfaces
│   ├── mlops/                      # experiment tracking and data pipelines
│   ├── backend/                    # optional research API and persistence
│   ├── monitoring/                 # resource and performance monitoring
│   ├── onnx/                       # fixed-subnetwork export wrapper
│   └── deployment/onnx/            # export, validation, and readiness tools
├── android_app/                    # standalone offline Kotlin/Compose application
├── experiments/                    # HCP, runtime, Android, and ablation experiments
├── results/                        # benchmark data, metrics, figures, reports
├── research/                       # methodology and literature records
├── infrastructure/                 # Docker, Prometheus, Grafana, deployment
├── tests/                           # unit and feature-grouped integration checks
├── scripts/                         # user-facing entrypoints
└── docs/                            # architecture, research, setup, API and guides
```

## Ownership and import examples

The shared-weight model is `aura.models.AdaptiveSuperNetwork`; training
is owned by `aura.training`. HCP training is `aura.hardware_predictor`, while
measured profile validation and collection belong to `aura.hardware_profiles`
and `aura.profiling`. Runtime orchestration is in `aura.runtime`; policy choice,
safe objective ranking, and switching are separate `policy_engine`,
`safety_controller`, and `switching` packages. Android source remains separate
in the root `android_app/`; Python model export and parity checks live in
`aura.deployment.onnx`.

```python
from aura.models import AdaptiveSuperNetwork
from aura.digital_twin import HardwareDigitalTwin
from aura.runtime import AURARuntimeController
```

Install the repository editable with `python -m pip install -e . --no-deps`.
For a source checkout without installation, set `PYTHONPATH=src` (or
`$env:PYTHONPATH = (Join-Path (Get-Location) 'src')` in PowerShell).

Some directories are reserved for planned modules. A directory does not mean
that its service or experiment is implemented. For current implementation and
evidence status, see the [AURA 3 audit](../AURA3_IMPLEMENTATION_AUDIT.md).
