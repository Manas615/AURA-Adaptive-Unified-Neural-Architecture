"""Summarize actual phone-collected CSV rows without generating synthetic results."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

def summarize(path):
    df=pd.read_csv(path)
    required={"device_id","device_category","configuration","latency_ms","measurement_type"}
    if missing:=required-set(df):raise ValueError(f"missing columns: {sorted(missing)}")
    real=df[df.measurement_type=="measured"].copy()
    groups=[]
    for (device,category,config),g in real.groupby(["device_id","device_category","configuration"]):
        x=g.latency_ms.dropna().to_numpy(float)
        if not len(x):continue
        sd=float(np.std(x,ddof=1)) if len(x)>1 else None
        half=1.96*sd/np.sqrt(len(x)) if sd is not None else None
        groups.append({"device_id":device,"device_category":category,"configuration":config,"n":len(x),"mean_latency_ms":float(np.mean(x)),"std_latency_ms":sd,"ci95":[float(np.mean(x)-half),float(np.mean(x)+half)] if half is not None else None})
    return {"source":str(path),"real_measurements_only":True,"device_count":real.device_id.nunique(),"groups":groups}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--output",default="results/reports/android/cross_device.json");a=p.parse_args();r=summarize(a.csv);Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
