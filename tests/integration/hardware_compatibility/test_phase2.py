import pandas as pd
import pytest
from aura.hardware_profiles.data_validator import validate_profiles
from aura.hardware_profiles.schema import PROFILE_COLUMNS
from aura.optimization.pareto_optimizer import pareto_front
from aura.experiments.hcp.unseen_device_test import split_by_device

def test_validator_rejects_invalid_latency():
    row={k:None for k in PROFILE_COLUMNS};row.update(device_id="d",model_depth=3,model_width=64,inference_latency=-1)
    assert validate_profiles(pd.DataFrame([row])).empty

def test_pareto_preserves_tradeoff():
    rows=[{"latency":1,"accuracy":.7},{"latency":2,"accuracy":.9},{"latency":3,"accuracy":.6}]
    assert pareto_front(rows,{"latency":True,"accuracy":False})==rows[:2]

def test_split_has_disjoint_devices():
    df=pd.DataFrame({"device_id":["a"]*4+["b"]*4+["c"]*4+["d"]*4})
    tr,te=split_by_device(df)
    assert set(df.iloc[tr].device_id).isdisjoint(set(df.iloc[te].device_id))
