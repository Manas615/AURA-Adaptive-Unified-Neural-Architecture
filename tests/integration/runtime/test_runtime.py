import pandas as pd
from aura.policy_engine.decision_policy import RulePolicy
from aura.policy_engine.contextual_bandit import ContextualBandit
from aura.runtime.configuration_manager import ConfigurationManager
from aura.digital_twin.workload_generator.memory_pressure import SimulatedMonitor

def test_rule_degrades_under_low_memory_and_thermal():
    cs=ConfigurationManager().all();p=RulePolicy()
    high={"ram_available":8,"ram_total":10,"cpu_utilization":10,"thermal_status":"nominal"}
    low={"ram_available":1,"ram_total":10,"cpu_utilization":10,"thermal_status":"nominal"}
    assert p.choose(cs,high)["name"]=="performance"
    assert p.choose(cs,low)["name"]=="ultra-light"
    high["thermal_status"]="critical"
    assert p.choose(cs,high)["name"]=="ultra-light"

def test_bandit_never_selects_unsafe_arm():
    cs=ConfigurationManager().all();bandit=ContextualBandit(epsilon=1,seed=1)
    safe=lambda c:c["name"]=="ultra-light"
    assert bandit.choose(cs,{},safe)["name"]=="ultra-light"

def test_simulated_monitor_marks_synthetic_state():
    m=SimulatedMonitor();m.set(available=100,cpu=95)
    s=m.sample()
    assert s["device_family"]=="SIMULATED" and s["cpu_utilization"]==95
