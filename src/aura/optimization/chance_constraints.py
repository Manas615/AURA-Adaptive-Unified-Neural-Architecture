"""Reject candidates whose empirical predictive violation probability exceeds risk budget."""
import math
from aura.hardware_predictor.uncertainty import violation_probability

def chance_constrained(candidates,draws_by_name,limits,max_violation_probability=.01):
    if not 0<=max_violation_probability<=1:raise ValueError("risk budget must be in [0,1]")
    accepted=[];rejected={}
    for candidate in candidates:
        name=candidate["name"];draws=draws_by_name.get(name,{});violations={}
        for metric,(limit,direction) in limits.items():
            # Missing uncertainty for a required safety metric fails closed.
            required=math.inf if max_violation_probability==0 else math.ceil(1/max_violation_probability)
            violations[metric]=violation_probability(draws[metric],limit,direction) if metric in draws and len(draws[metric])>=required else 1.0
        if any(p>max_violation_probability for p in violations.values()):rejected[name]=violations
        else:accepted.append(candidate)
    return {"accepted":accepted,"rejected":rejected,"risk_budget":max_violation_probability}
