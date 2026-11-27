"""Seeded ablation runners. They require supplied real measured traces."""
import numpy as np
from aura.resource_prediction.temporal import train_temporal

def temporal_ablation(frame,seeds=(17,29,43),architectures=("gru","lstm","tcn")):
    if "measurement_type" in frame and not (frame.measurement_type=="measured").all():raise ValueError("research evaluation accepts measured rows only")
    results=[]
    for seed in seeds:
        for architecture in architectures:
            _,report=train_temporal(frame,architecture,seed=seed);results.append(report)
    summary={}
    for architecture in architectures:
        runs=[r for r in results if r["architecture"]==architecture];arr=np.asarray([r["mae_by_horizon_target"] for r in runs],dtype=float);mean=np.nanmean(arr,axis=0);std=np.nanstd(arr,axis=0,ddof=1) if len(arr)>1 else np.zeros_like(mean);ci=1.96*std/np.sqrt(len(arr));summary[architecture]={"seeds":list(seeds),"mean_mae":mean.tolist(),"std_mae":std.tolist(),"ci95_half_width":ci.tolist(),"runs":len(runs)}
    return {"measurement_type":"measured","device_split":"grouped","results":results,"summary":summary}

def adaptation_lead_time(events,forecast_trigger="forecast_warning",actual_trigger="resource_limit"):
    """Compute lead time from timestamped real trigger events; return None when missing."""
    groups={}
    for event in events:groups.setdefault((event.get("device_id"),event.get("trace_id")),[]).append(event)
    leads=[]
    for trace in groups.values():
        warnings=[float(e["timestamp"]) for e in trace if e.get("event_type")==forecast_trigger]
        failures=[float(e["timestamp"]) for e in trace if e.get("event_type")==actual_trigger]
        if warnings and failures:
            lead=min(failures)-min(warnings)
            if lead>=0:leads.append(lead)
    if not leads:return {"lead_time_seconds":None,"status":"insufficient matched real trigger events"}
    return {"lead_time_seconds":float(np.mean(leads)),"lead_time_std_seconds":float(np.std(leads,ddof=1)) if len(leads)>1 else 0.0,"matched_traces":len(leads),"status":"measured_from_event_timestamps"}
