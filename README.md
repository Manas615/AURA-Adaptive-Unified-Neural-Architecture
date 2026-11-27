# AURA

**Adaptive Unified Neural Architecture** is a research codebase for resource-aware image classification. Its working path combines a shared-weight PyTorch supernetwork, measured hardware profiling interfaces, runtime configuration selection, fixed ONNX exports, and a standalone Android inference app.

The Python package is under `src/aura/`; install the project before using the `aura.*` imports and commands below. The Android app is a separate Kotlin/Jetpack Compose project in `android_app/` and does not call into the Python runtime.

## What is implemented

- A 12-block shared-weight image classification supernetwork with width slices of 64, 128, 256, and 512 channels, selectable depth, and exits at depths 3, 6, 9, and 12.
- CIFAR-100 training, progressive shrinking, distillation, checkpointing, evaluation, dynamic INT8 evaluation, and fixed-subnetwork ONNX export.
- Hardware/resource profiling interfaces, validated hardware-profile data contracts, HCP training/inference code, runtime policies, safe configuration selection, switching controls, and feedback collection.
- Optional research modules for temporal resource forecasts, input difficulty, few-shot calibration, thermal prediction, digital-twin simulations, and constrained multi-objective control.
- A local Android app that runs bundled ONNX models on CPU, collects available device signals, and switches among configurations at request boundaries.

Code availability does not mean every optional model is trained or every experiment has been evaluated. See [current implementation and evidence status](docs/AURA3_IMPLEMENTATION_AUDIT.md) before interpreting research results.

## Quick start

Commands below assume PowerShell and a working directory of `AURA/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For Linux or macOS, activate the environment with `source .venv/bin/activate`. The core project requires Python 3.10 or newer. PyTorch installation may need a platform-specific wheel; use the appropriate [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) if the default pip resolution does not match your CPU/GPU setup.

The base dependency file covers the currently used Python workflow. Add the larger optional research/simulation stack only when you need it:

```powershell
python -m pip install -r requirements-research.txt
```

## Train the supernetwork

Training downloads CIFAR-100 through `torchvision` on first use, creates a seeded 45,000/5,000 train/validation split, and records dataset metadata in `data/dataset_metadata.json`.

Run a one-epoch smoke pass or a full run:

```powershell
python -m aura.training.train_supernetwork --smoke
python -m aura.training.train_supernetwork
```

By default, training reads `configs/model.yaml` and `configs/training.yaml`, writes `checkpoints/aura_phase1.pt`, and writes the best validation checkpoint to `checkpoints/aura_phase1_best.pt`. Use `--cpu` to force CPU execution or `--resume <checkpoint>` to resume a saved run. The smoke option is for checking the training path; it is not a quality benchmark.

## Evaluate and export

Evaluate a checkpoint on CIFAR-100 and write a JSON report:

```powershell
python -m aura.evaluation.evaluate_configs `
  --checkpoint checkpoints/aura_phase1_best.pt
```

The default report path is `results/evaluation.json`. Use `--cpu` for CPU evaluation and `--smoke` for a short execution check. The report covers configuration accuracy and timing, model size/parameter information, and available precision paths. FLOPs are estimates; energy is reported as unavailable rather than inferred. FP16 is tested only on CUDA in the current evaluator. Dynamic INT8 applies to the linear heads while convolution weights remain FP32.

Export fixed ONNX graphs for the Android app and compare them with the source checkpoint:

```powershell
python -m aura.deployment.onnx.model_export
python -m aura.deployment.onnx.model_validator
```

The exporter defaults to `checkpoints/aura_phase1_best.pt` and writes model assets under `android_app/app/src/main/assets/models/`. It can also export to a different location with `--checkpoint` and `--output`. The validator checks numerical parity on the host; passing parity does not establish model accuracy or Android performance.

## Android app

Open `android_app/` in Android Studio and build the `app` module. The app runs local image inference through ONNX Runtime Mobile on CPU, displays available device/resource information and latency history, and supports fixed and adaptive configuration selection. User-selected images are resized and normalized to the model's CIFAR-100 input format. Large ONNX model assets are not tracked in this source-only repository; train a checkpoint and export the models to `android_app/app/src/main/assets/models/` before running inference in the app.

The Android project is not connected to the Python runtime. Its current adaptive behavior uses a deterministic resource/thermal/battery fallback because no trained HCP checkpoint and preprocessing artifact are bundled. GPU/NPU execution and energy measurement are not claimed. The repository's ONNX parity report is host-side validation; an APK build, installation, and physical-device evaluation have not been completed in this environment. See [Android deployment notes](docs/deployment/android.md) and [Android research status](docs/deployment/android_research_status.md).

## Repository map

```text
AURA/
├── android_app/          # Standalone Kotlin/Compose Android app
├── checkpoints/          # Local model checkpoints (not tracked)
├── configs/              # Model, training, runtime, hardware, and research settings
├── data/                 # Local dataset files, metadata, and profile samples (not tracked)
├── docs/                 # Architecture, research, deployment, and status notes
├── experiments/          # Reserved experiment groupings and runnable studies
├── infrastructure/       # Research/deployment infrastructure area
├── results/              # Local evaluation reports, runtime traces, and exported models (not tracked)
├── research/             # Research notes and records
├── src/aura/             # Python package, organized by technical function
└── tests/                 # Unit and integration checks
```

The Python packages include `models`, `training`, `datasets`, `evaluation`, `quantization`, `profiling`, `hardware_profiles`, `hardware_predictor`, `resource_prediction`, `intelligence`, `optimization`, `runtime`, `policy_engine`, `safety_controller`, `switching`, `feedback`, `digital_twin`, `nas`, `federated`, `mlops`, `backend`, and `deployment/onnx`. Some package and directory areas are interfaces or scaffolding; a directory name alone does not mean that its service or research pipeline is complete. See the [repository layout guide](docs/architecture/repository_layout.md) for ownership and imports.

## Hardware profiling and runtime adaptation

The relevant implementation lives in `src/aura/profiling/`, `src/aura/hardware_profiles/`, `src/aura/hardware_predictor/`, `src/aura/runtime/`, `src/aura/policy_engine/`, and `src/aura/safety_controller/`. Research extensions are in `src/aura/resource_prediction/`, `src/aura/intelligence/`, and `src/aura/digital_twin/`.

Hardware predictors need representative measured device profiles. The checked-in smoke profile describes one host and a small number of configurations; it is useful for exercising ingestion and validation, but cannot support cross-device generalization claims. Simulated twin samples must remain labeled `simulated` and must not be treated as measured results. Thermal, battery, and energy outputs remain unavailable where the required sensors or measurements do not exist. Temporal forecast horizons are sample steps unless the trace sampling interval is controlled and documented.

For module requirements, commands, and evaluation limits, read [adaptive intelligence research notes](docs/research/adaptive_intelligence.md), [runtime adaptation notes](docs/research/runtime_adaptation.md), and [hardware compatibility notes](docs/research/hardware_compatibility.md).

## Tests

Run the existing test suite from the repository root:

```powershell
python -m pytest
```

The suite includes unit checks and grouped integration checks. Results in a local environment depend on installed optional dependencies and available device capabilities.

## Configuration, data, and outputs

- `configs/` contains YAML configuration for model/training, runtime, hardware profiles, deployment, and research features.
- Training and evaluation may download CIFAR-100 into `data/` and create `data/dataset_metadata.json`.
- Training writes checkpoints under `checkpoints/`; evaluation writes `results/evaluation.json` by default.
- ONNX export writes fixed configuration graphs and metadata in the requested output directory.
- Runtime experiment outputs and reports belong under `results/`; retain measurement provenance (`measured` or `simulated`) with collected data.

Dataset archives, checkpoints, evaluation outputs, and ONNX graphs are intentionally excluded from version control. Generate or download them locally as needed; their availability should not be taken as a claim that optional hardware predictors or research models have been trained.

## Research scope and limitations

AURA is an evolving research platform. The current checkout does not provide trained cross-device HCP artifacts, multi-device temporal traces, calibrated thermal/energy datasets, a completed Android APK/device study, or evidence for federated learning and production MLOps services. The digital twin is for controlled simulation, not a substitute for device measurements. Safety, calibration, generalization, latency, and energy claims require corresponding held-out measured data.

Read the [AURA 3 implementation audit](docs/AURA3_IMPLEMENTATION_AUDIT.md) for the module-by-module status and recommended implementation order. The architecture overview and its data contracts are described in [adaptive intelligence research notes](docs/research/adaptive_intelligence.md).
