"""Execute simulated condition transitions through the actual Phase 1 executor."""
import json
from pathlib import Path
import torch
from aura.runtime.aura_controller import AURARuntimeController
from aura.digital_twin.workload_generator.memory_pressure import SimulatedMonitor

def run(checkpoint="checkpoints/aura_phase1_best.pt",output="results/runtime/scenarios.json"):
    monitor=SimulatedMonitor();engine=AURARuntimeController(checkpoint,policy="rule",monitor=monitor,cooldown_seconds=0,feedback_path="results/runtime/scenario_feedback.jsonl")
    x=torch.randn(1,3,32,32);rows=[]
    cases=[("stable",{}),("low_memory",{"available":int(monitor.total*.06)}),("high_cpu",{"available":int(monitor.total*.7),"cpu":92}),("low_battery",{"cpu":10,"battery":.08,"charging":False}),("thermal_stress",{"thermal":"critical"}),("recovered",{"available":int(monitor.total*.8),"cpu":10,"battery":.7,"charging":True,"thermal":"nominal"})]
    for name,changes in cases:
        monitor.set(**changes);_,event=engine.infer(x);rows.append({"scenario":name,"measurement_type":"simulated_conditions_with_actual_local_inference","selected":event["selected"],"latency_ms":event["actual_latency_ms"],"outcome":event["outcome"],"switch_count":engine.switch_count})
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps({"scenarios":rows,"runtime_status":engine.status()},indent=2));return rows

if __name__=="__main__": print(json.dumps(run(),indent=2))
