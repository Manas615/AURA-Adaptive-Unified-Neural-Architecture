"""Benchmark real Phase 1 configurations and preserve raw observations."""
import json
import argparse
import time
from pathlib import Path
import numpy as np
import psutil
import torch
import yaml
from aura.models import AdaptiveSuperNetwork
from aura.hardware_profiles.profile_builder import write_profiles
from .hardware_detector import detect_hardware
from .resource_monitor import sample_resources
from .thermal_monitor import thermal_status


def load_phase1(checkpoint, config_path="configs/model.yaml", device="cpu"):
    cfg = yaml.safe_load(Path(config_path).read_text())["model"]
    model = AdaptiveSuperNetwork(**cfg)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    state = saved.get("model_state_dict", saved.get("model_state", saved.get("state_dict", saved))) if isinstance(saved, dict) else saved
    model.load_state_dict(state); return model.to(device).eval()


@torch.inference_mode()
def benchmark_all(checkpoint="checkpoints/aura_phase1_best.pt", output="results/hardware_profiles", warmup=10, repeats=50, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hw = detect_hardware(); model = load_phase1(checkpoint, device=device)
    config = yaml.safe_load(Path("configs/model.yaml").read_text())["configurations"]
    records, raw = [], []
    for name, cfg in config.items():
        sample = torch.randn(1, 3, 32, 32, device=device)
        for _ in range(warmup): model(sample, depth=cfg["depth"], channels=cfg["width"])
        if device.type == "cuda": torch.cuda.synchronize()
        latencies=[]
        process=psutil.Process()
        for _ in range(repeats):
            before=process.memory_info().rss
            t=time.perf_counter(); model(sample, depth=cfg["depth"], channels=cfg["width"])
            if device.type == "cuda": torch.cuda.synchronize()
            latencies.append((time.perf_counter()-t)*1000)
            raw.append({"configuration":name,"latency_ms":latencies[-1],"rss_bytes":process.memory_info().rss,"timestamp":time.time()})
        res=sample_resources(); thermo=thermal_status(); vals=np.asarray(latencies)
        records.append({**hw, **res, **thermo, "measurement_type":"measured","execution_backend":device.type,"workload_type":"cifar100_inference","model_depth":cfg["depth"],"model_width":cfg["width"],"precision":"fp32","inference_latency":float(vals.mean()),"p50_latency":float(np.percentile(vals,50)),"p95_latency":float(np.percentile(vals,95)),"peak_memory":max(x["rss_bytes"] for x in raw[-repeats:]),"energy_per_inference":None,"prediction_accuracy":None,"measurement_timestamp":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"measurement_method":"warmup_then_repeated_wall_clock; synchronized CUDA when applicable; RSS process memory"})
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    (out/"raw_benchmark.json").write_text(json.dumps(raw,indent=2))
    write_profiles(records,out)
    (out/"benchmark_metadata.json").write_text(json.dumps({"checkpoint":checkpoint,"device":str(device),"warmup":warmup,"repeats":repeats,"hardware":hw},indent=2))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/aura_phase1_best.pt")
    parser.add_argument("--output", default="results/hardware_profiles")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    benchmark_all(args.checkpoint, args.output, args.warmup, args.repeats, args.device)
