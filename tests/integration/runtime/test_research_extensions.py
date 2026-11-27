import numpy as np
import pandas as pd
import pytest
import torch
from aura.hardware_predictor.uncertainty import ConformalIntervals,violation_probability
from aura.optimization.chance_constraints import chance_constrained
from aura.resource_prediction.temporal import TemporalForecaster,WindowDataset,save_forecaster,load_forecaster
from aura.intelligence.input_difficulty.estimator import InputDifficultyEstimator
from aura.intelligence.thermal_prediction import ThermalCostPredictor
from aura.safety_controller.multi_objective import MultiObjectiveSafeController
from aura.intelligence.few_shot_adaptation.calibration import DeviceEmbedding
from aura.models import AdaptiveSuperNetwork

@pytest.mark.parametrize("architecture",["gru","lstm","tcn"])
def test_temporal_models_return_multihorizon_outputs(architecture):
    model=TemporalForecaster(architecture,input_size=6,output_size=5,horizons=3)
    assert model(torch.zeros(2,8,6)).shape==(2,3,5)

def test_temporal_checkpoint_preserves_preprocessing():
    from pathlib import Path
    model=TemporalForecaster("gru");model.forecast_scaling={"x_mean":[0.]*7,"x_scale":[1.]*7,"y_mean":[0.]*6,"y_scale":[1.]*6};model.forecast_target_mask=[True]*6
    path=Path(__file__).with_name("_forecast_test.pt")
    try:
        save_forecaster(model,path,"gru",(1,2,4));loaded,horizons=load_forecaster(path)
        assert horizons==[1,2,4] and loaded.forecast_target_mask==[True]*6
    finally:path.unlink(missing_ok=True)

def test_conformal_intervals_and_constraint_probability():
    p=np.array([[1.],[2.],[3.],[4.]])
    calibration=ConformalIntervals(.75).fit(p,p+np.array([[.1],[-.2],[.2],[-.1]]))
    lo,hi=calibration.interval(p)
    assert np.all(lo<=p) and np.all(hi>=p)
    assert violation_probability([1,2,3],2,"max")==pytest.approx(1/3)
    result=chance_constrained([{"name":"a"}],{"a":{"mem":[1,3,4]}},{"mem":(2,"max")},.5)
    assert not result["accepted"]

def test_difficulty_and_shifted_exit_go_deeper():
    estimator=InputDifficultyEstimator();x=torch.rand(1,3,32,32)
    assert 0<=estimator.estimate(x)["input_complexity"]<=1
    logits={3:torch.tensor([[8.,0.]]),6:torch.tensor([[0.,8.]])}
    assert estimator.choose_exit(logits,shifted=True)["depth"]==6

def test_thermal_predictor_rejects_simulated_measurements():
    frame=pd.DataFrame({"measurement_type":["simulated"],"thermal_delta_c":[0.],"device_family":["x"],"cpu_cores":[4],"ram_total":[100],"thermal_status":["warm"],"cpu_utilization":[50],"model_depth":[3],"model_width":[64],"inference_latency":[10]})
    with pytest.raises(ValueError,match="measured rows only"):ThermalCostPredictor().fit(frame)

def test_safe_controller_emits_explanation():
    candidates=[{"name":"small","depth":3,"width":64},{"name":"large","depth":12,"width":512}]
    preds=[{"inference_latency":2.,"peak_memory":100.,"prediction_accuracy":.7,"uncertainty_status":"conformal_calibrated","draws":{"peak_memory":[100.]*256,"inference_latency":[2.]*256}},{"inference_latency":1.,"peak_memory":200.,"prediction_accuracy":.9,"uncertainty_status":"conformal_calibrated","draws":{"peak_memory":[200.]*256,"inference_latency":[1.]*256}}]
    result=MultiObjectiveSafeController().select({"ram_available":150,"cpu_utilization":10},candidates,preds)
    assert result["selected"]["name"]=="small"
    assert result["explanation"]["triggering_constraint"]
    assert result["explanation"]["expected_benefit"]["peak_memory"]==100.

def test_phase1_adaptive_exit_executes_selected_exit():
    model=AdaptiveSuperNetwork(num_classes=3,max_channels=64,exit_depths=(3,))
    out=model.forward_adaptive(torch.randn(1,3,32,32),depth=3,channels=64,minimum_confidence=0.0,maximum_entropy=1.0)
    assert out["logits"].shape==(1,3) and out["exit_depths"]==[3]

def test_few_shot_calibration_uses_later_unseen_operations():
    train=pd.DataFrame({"device_family":["a"]*6,"processor":["p"]*6,"cpu_cores":[4]*6,"ram_total":[8]*6,"ram_available":[4]*6,"execution_backend":["cpu"]*6,"inference_latency":[10,11,9,10,12,9],"measurement_type":["unit_test_fixture"]*6})
    unseen=pd.DataFrame({"device_family":["b"]*3,"processor":["q"]*3,"cpu_cores":[8]*3,"ram_total":[16]*3,"ram_available":[8,7,6],"execution_backend":["cpu"]*3,"inference_latency":[8,9,10],"measurement_type":["unit_test_fixture"]*3})
    model=DeviceEmbedding().fit_base(train);profile=unseen.iloc[[0]][["device_family","processor","cpu_cores","ram_total","ram_available","execution_backend"]]
    result=model.calibrate_device(profile,unseen.iloc[[0]],safe_limits={"inference_latency":20})
    assert result["operations"]==1 and result["calibration_overhead_seconds"]>=0
