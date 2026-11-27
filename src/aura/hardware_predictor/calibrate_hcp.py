"""Calibrate HCP prediction intervals on an explicit, device-disjoint measurement set."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from .inference import HCP
from .uncertainty import ConformalIntervals

def calibrate(profiles,model_path="checkpoints/hcp/hcp.pt",preprocessor_path="checkpoints/hcp/preprocessor.joblib",output="checkpoints/hcp/hcp_calibration.json",coverage=.95):
    frame=pd.read_csv(profiles);training=Path(model_path).with_name("evaluation.json")
    if not training.exists():raise FileNotFoundError("HCP training/evaluation metadata is required to verify device-disjoint calibration")
    if "measurement_type" not in frame or not (frame.measurement_type=="measured").all():raise ValueError("conformal calibration requires measured rows")
    if frame.device_id.astype(str).nunique()<2:raise ValueError("conformal calibration requires at least two separate calibration devices")
    report=json.loads(training.read_text())
    train_devices=set(map(str,report.get("train_devices",[])))
    evaluation_devices=set(map(str,report.get("heldout_devices",[])))
    overlap=(train_devices|evaluation_devices) & set(frame.device_id.astype(str))
    if overlap:raise ValueError(f"Calibration devices overlap training devices: {sorted(overlap)}")
    predictor=HCP(model_path,preprocessor_path);predictions=predictor.predict(frame,samples=100)
    actual=frame[predictor.targets].to_numpy(float);mean=np.asarray([[p[k] for k in predictor.targets] for p in predictions])
    calibrator=ConformalIntervals(coverage).fit(mean,actual);lower,upper=calibrator.interval(mean)
    quantiles=np.asarray(calibrator.quantiles).reshape(-1).tolist()
    result={"coverage":coverage,"nominal_coverage":coverage,"n_calibration_rows":len(frame),"calibration_devices":sorted(set(frame.device_id.astype(str))),"quantiles":dict(zip(predictor.targets,map(float,quantiles))),"empirical_marginal_coverage":dict(zip(predictor.targets,map(float,np.mean((actual>=lower)&(actual<=upper),axis=0))))}
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(result,indent=2));return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("profiles");p.add_argument("--coverage",type=float,default=.95);a=p.parse_args();print(json.dumps(calibrate(a.profiles,coverage=a.coverage),indent=2))
