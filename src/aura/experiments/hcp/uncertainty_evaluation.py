"""Compare point predictions with calibrated predictive intervals on device-disjoint data."""
import numpy as np
from sklearn.metrics import mean_absolute_error

def evaluate_uncertainty(actual,predicted,intervals,violation_draws=None,limits=None):
    y=np.asarray(actual,float);p=np.asarray(predicted,float);lo=np.asarray(intervals[0],float);hi=np.asarray(intervals[1],float)
    result={"mae":float(mean_absolute_error(y,p)),"interval_coverage":float(np.mean((y>=lo)&(y<=hi))),"mean_interval_width":float(np.mean(hi-lo)),"rows":len(y),"uncertainty_estimated":True}
    if violation_draws is not None and limits:
        draws=np.asarray(violation_draws,float);result["constraint_violation_probability"]=float(np.mean(draws>limits["max"]))
    return result

def compare_hcp_uncertainty(predictor,features,actual,calibration_devices=None,evaluation_devices=None,samples=256):
    """Point HCP versus MC-dropout HCP; interval calibration must be on separate devices."""
    if calibration_devices is not None and evaluation_devices is not None and set(calibration_devices)&set(evaluation_devices):raise ValueError("calibration and evaluation devices must be disjoint")
    point=predictor.predict_point(features);uncertain=predictor.predict(features,samples=samples);report={"samples":samples,"targets":{}}
    y=np.asarray(actual,float)
    for j,target in enumerate(predictor.targets):
        point_values=np.asarray([r[target] for r in point]);uncertain_values=np.asarray([r[target] for r in uncertain]);low=np.asarray([r["uncertainty_95"][target][0] for r in uncertain]);high=np.asarray([r["uncertainty_95"][target][1] for r in uncertain])
        report["targets"][target]={"point_mae":float(np.mean(np.abs(y[:,j]-point_values))),"mc_mean_mae":float(np.mean(np.abs(y[:,j]-uncertain_values))),"interval_coverage":float(np.mean((y[:,j]>=low)&(y[:,j]<=high))),"mean_interval_width":float(np.mean(high-low)),"interval_status":uncertain[0]["uncertainty_status"] if uncertain else "unavailable"}
    return report
