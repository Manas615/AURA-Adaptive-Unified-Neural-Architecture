# AURA Phase 4: Android deployment

The Android Studio project is in `android_app/`. It is an offline Kotlin/Compose app that runs configuration-specific ONNX models through ONNX Runtime Mobile on CPU. It reports Android device/RAM/battery/thermal information where APIs provide it, accepts a local image, runs inference, supports fixed-config and adaptive mode, displays latency percentiles/history, and benchmarks each exported configuration on the same selected input. Unsupported GPU, NPU, energy, accuracy, or early-exit features are shown as unavailable.

## Export and verify models

From repository root, with the existing Phase 1 checkpoint:

```powershell
python -m aura.deployment.onnx.model_export
python -m aura.deployment.onnx.model_validator
```

This generated `ultra-light`, `lightweight`, `balanced`, and `performance` graphs in `android_app/app/src/main/assets/models/`. The graphs are configuration-specific exports of the Phase 1 shared-weight checkpoint; shared weights remain the training artifact. The validation compares ONNX Runtime CPU output against the actual checkpoint and writes `validation.json`.

When Phase 2 has been trained on enough real device profiles, package its actual MLP without fabricating a fallback model:

```powershell
python -m aura.deployment.onnx.hcp_export
```

This command fails explicitly if the Phase 2 checkpoint or fitted preprocessing pipeline is absent. If present, it exports both to ONNX/JSON assets for the Android `OnDeviceHcp` adapter.

Open `android_app/` in Android Studio and build/install the `app` module. The environment that generated these files does not have Android SDK, Gradle or ADB, so APK build and physical-device validation remain outstanding. ORT Android CPU dependency is pinned in the app Gradle file; no network permission is requested.

## HCP and runtime behavior

Phase 2 has not produced `checkpoints/hcp/hcp.pt` or its preprocessor, so no trained HCP can honestly be bundled. The Android app uses an explicit conservative resource/thermal/battery rule policy. Phase 3 Python runtime remains integrated in the repository; Android does not call Python and thus uses the same configuration catalog and analogous safety fallback, not the Python HCP controller. The application states this limitation in its dashboard.

The app keeps one ONNX session in an LRU cache to bound memory, switches only between requests, and falls back to CPU. The current Phase 1 exports support FP32 and fixed depth/width only. User-picked images are resized to CIFAR's 32x32 input and normalized using Phase 1 CIFAR statistics. The optional class labels come from the local CIFAR-100 metadata included in the repository.

## Evaluation

Cross-device scripts consume only records labeled `measurement_type=measured`; simulated records are excluded. The cross-device summarizer reports device/configuration mean, standard deviation and 95% CI. Paired static/adaptive significance testing requires real paired `device_id` and `sample_id` records. Until low-, mid-, and high-RAM Android phones are available, the report in `reports/research_status.md` is the full research status: model parity is validated on desktop CPU, but Android build, HCP integration and cross-device experiments are not complete.
