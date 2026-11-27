"""Zero-shot/few-shot held-out-family evaluation on real benchmark profiles."""
import numpy as np
from sklearn.metrics import mean_absolute_error
from aura.intelligence.few_shot_adaptation.calibration import DeviceEmbedding

def evaluate_device_calibration(train,unseen,shots=(0,1,3,5),target="inference_latency",seed=17,safe_limits=None):
    if "measurement_type" not in train or not (train.measurement_type=="measured").all():raise ValueError("measured training profiles required")
    if "measurement_type" not in unseen or not (unseen.measurement_type=="measured").all():raise ValueError("measured unseen-device profiles required")
    if set(train.device_family.astype(str))&set(unseen.device_family.astype(str)):raise ValueError("unseen device families overlap training families")
    model=DeviceEmbedding().fit_base(train,target);rows=[];profile=unseen.iloc[[0]][["device_family","processor","cpu_cores","ram_total","ram_available","execution_backend"]]
    if max(shots)>=len(unseen):raise ValueError("unseen trace must contain more rows than the maximum calibration-shot count")
    if any(shots) and not safe_limits:raise ValueError("few-shot evaluation needs explicit safe operation limits")
    y=np.asarray(unseen[target],float)
    for k in shots:
        local=unseen.head(k)
        if k:
            fit=model.calibrate_device(profile,local,target,safe_limits=safe_limits);test_frame=unseen.iloc[k:][["device_family","processor","cpu_cores","ram_total","ram_available","execution_backend"]]
            p=np.asarray(model.predict(test_frame)).reshape(-1)+fit["calibrator"].predict(model.features.transform(test_frame));test=y[k:];overhead=fit["calibration_overhead_seconds"]
        else:p=np.asarray(model.predict(unseen[["device_family","processor","cpu_cores","ram_total","ram_available","execution_backend"]])).reshape(-1);test=y;overhead=0.
        # Calibrate against a future chronological suffix, not the calibration observations.
        rows.append({"few_shot_operations":k,"mae":float(mean_absolute_error(test,p)),"calibration_overhead_seconds":float(overhead),"test_rows":len(test)})
    return {"device_family":str(unseen.device_family.iloc[0]),"measurement_type":"measured","results":rows}
