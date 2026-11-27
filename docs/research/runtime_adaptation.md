# AURA Phase 3: Dynamic Runtime Adaptation

Source packages are consolidated under the repository's `src/` directory. Run module commands from the project root; `sitecustomize.py` configures the import path.

Optional predictive/uncertainty-aware research extensions are under [`research/`](research/README.md). They require measured multi-device time series and a separately calibrated HCP; the current workspace does not contain these training artifacts.

`AURARuntimeController` connects the actual Phase 1 shared-weight checkpoint, Phase 2 HCP inference adapter, hardware/resource monitors, and runtime policy. It switches depth and width at request boundaries by passing a different Phase 1 subnet to the same loaded supernetwork; weights are not reloaded. PyTorch FP32 is the only execution mode offered by the current Phase 1 implementation, so unsupported precision/backend switching is not advertised.

## Run

From the repository root:

```python
import torch
from aura.runtime.aura_controller import AURARuntimeController

runtime = AURARuntimeController(policy="hcp_pareto")
logits, event = runtime.infer(torch.randn(1, 3, 32, 32))
print(runtime.status(), event)
```

The controller checks for `checkpoints/hcp/hcp.pt` and its preprocessing pipeline. If those artifacts do not exist, it reports HCP unavailable and uses the explicit rule fallback. Once trained Phase 2 artifacts exist, `hcp_pareto` calls the HCP and selects among its safe predicted Pareto candidates. Other policies are `static`, `rule`, and `bandit`. The contextual bandit filters hard-unsafe candidates before exploration and learns a latency reward from real inference feedback.

Runtime settings are in `configs/default.yaml`; the low-rate monitor defaults to two seconds and its optional scheduler only observes state. The next inference request applies a changed choice. The executor serializes model calls and performs all switching between requests. Shared model weights are retained, so configuration switching overhead is a request-boundary bookkeeping measurement, not graph compilation time.

## Demonstration and experiments

Run `python -m aura.experiments.runtime.run_scenarios` to execute the real Phase 1 network under stable, low-memory, high-CPU, low-battery, thermal-stress, and recovery contexts. Those resource contexts are explicitly simulated; reported inference latency is measured on the local machine. Results are written to `results/runtime/scenarios.json`, with feedback in `results/runtime/scenario_feedback.jsonl`. Use separate repeated runs and real device telemetry for hardware claims. `monitoring/resource_monitor.py` and the optional scheduler provide real host observations; this host may not expose battery or thermal sensors.

The runtime records selected configuration, state, decision source, actual inference latency, process RSS, switches, and switching overhead. Energy and accuracy remain unavailable unless external measurement/evaluation data supplies them. It never updates Phase 1 neural weights during inference.

## Android handoff

The narrow runtime interface is `infer(torch.Tensor) -> (Phase1 output, event)` plus `status()`. An Android host can implement the same monitor interface and supply its execution backend later; this repository currently executes PyTorch on the local CPU/CUDA backend only.
