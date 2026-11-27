"""Measured sustained-load thermal cost model; no simulated labels are accepted."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor

FEATURES=["device_family","cpu_cores","ram_total","thermal_status","cpu_utilization","model_depth","model_width","inference_latency"]
THERMAL_LEVEL={"nominal":0,"unavailable":0,"warm":1,"moderate":1,"severe":2,"hot":3,"critical":4}

def build_sustained_thermal_rows(frame,max_gap_seconds=5):
    """Derive next-sample temperature deltas only from measured, same-config device traces."""
    if "measurement_type" not in frame or not (frame.measurement_type=="measured").all():raise ValueError("thermal target construction requires measurement_type=measured")
    frame=frame.copy()
    required={"device_id","measurement_timestamp","device_temperature_c","model_depth","model_width"}
    if required-set(frame):raise ValueError(f"missing measured thermal fields: {sorted(required-set(frame))}")
    import pandas as pd
    x=frame.copy();x["measurement_timestamp"]=pd.to_datetime(x.measurement_timestamp,utc=True,errors="coerce");x=x.dropna(subset=["measurement_timestamp","device_temperature_c"]).sort_values(["device_id","measurement_timestamp"])
    groups=x.groupby("device_id",sort=False)
    x["next_temp"]=groups.device_temperature_c.shift(-1);x["next_depth"]=groups.model_depth.shift(-1);x["next_width"]=groups.model_width.shift(-1);x["next_timestamp"]=groups.measurement_timestamp.shift(-1)
    if "workload_type" in x:x["next_workload"]=groups.workload_type.shift(-1)
    x=x[(x.model_depth==x.next_depth)&(x.model_width==x.next_width)].copy();x["thermal_delta_c"]=x.next_temp-x.device_temperature_c
    x["sample_gap_seconds"]=(x.next_timestamp-x.measurement_timestamp).dt.total_seconds()
    x=x[x.sample_gap_seconds.between(0,max_gap_seconds)]
    if "workload_type" in x and "next_workload" in x:x=x[x.workload_type==x.next_workload]
    return x.dropna(subset=["thermal_delta_c"])

def _features(frame):
    import pandas as pd
    if isinstance(frame,dict):frame=pd.DataFrame([frame])
    x=frame[FEATURES].copy();return pd.get_dummies(x,columns=["device_family","thermal_status"],dtype=float)

class ThermalCostPredictor:
    def __init__(self,seed=17):self.model=RandomForestRegressor(n_estimators=100,random_state=seed,min_samples_leaf=2);self.residual_std=None;self.ready=False
    def fit(self,frame):
        if "measurement_type" not in frame or not (frame.measurement_type=="measured").all():raise ValueError("thermal model accepts explicitly measured rows only")
        if "thermal_delta_c" not in frame:raise ValueError("measured thermal_delta_c target is required")
        if "device_id" not in frame or frame.device_id.nunique()<2:raise ValueError("thermal model needs at least two devices for held-out validation")
        from sklearn.model_selection import GroupShuffleSplit
        indices=np.arange(len(frame));train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=17).split(indices,groups=frame.device_id.astype(str)))
        all_x=_features(frame);x=all_x.iloc[train];y=np.asarray(frame.thermal_delta_c,float);self.model.fit(x,y[train]);validation_prediction=self.model.predict(all_x.iloc[test]);residual=y[test]-validation_prediction;self.residual_std=float(np.std(residual));self.validation_mae=float(np.mean(np.abs(residual)));self.columns=list(x.columns);self.validation_devices=sorted(set(frame.iloc[test].device_id.astype(str)));self.ready=True;return self
    def predict(self,candidate):
        if not self.ready:raise RuntimeError("thermal predictor needs real sustained-load training records")
        x=_features(candidate).reindex(columns=self.columns,fill_value=0);pred=self.model.predict(x)
        return {"thermal_delta_c":float(pred[0]),"uncertainty_std_c":self.residual_std}
