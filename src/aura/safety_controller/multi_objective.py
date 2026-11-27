"""Forecast-aware, chance-constrained Pareto controller with structured explanations."""
from aura.optimization.pareto_optimizer import pareto_front
from aura.optimization.chance_constraints import chance_constrained
from aura.intelligence.input_difficulty.estimator import InputDifficultyEstimator

class MultiObjectiveSafeController:
    def __init__(self,max_violation_probability=.01,quality_floor=0.0,weights=None,thermal_limit_c=None,require_uncertainty=True,require_calibrated=True):
        self.risk=max_violation_probability;self.quality_floor=quality_floor;self.thermal_limit_c=thermal_limit_c;self.require_uncertainty=require_uncertainty;self.require_calibrated=require_calibrated
        self.weights=weights or {"latency":.25,"memory":.2,"energy":.15,"thermal":.15,"quality":.2,"switching":.05};self.difficulty=InputDifficultyEstimator()
    def select(self,context,candidates,hcp_predictions,forecasts=None,input_tensor=None,active_name=None,switch_costs=None):
        forecasts=forecasts or {};switch_costs=switch_costs or {};difficulty=self.difficulty.estimate(input_tensor) if input_tensor is not None else {"input_complexity":0.0}
        future_ram=min([context.get("ram_available",float("inf"))]+[f.get("ram_available",context.get("ram_available",float("inf"))) for f in forecasts.values()])
        future_cpu=max([context.get("cpu_utilization",0)]+[f.get("cpu_utilization",context.get("cpu_utilization",0)) for f in forecasts.values()])
        future_thermal=max([0]+[f.get("thermal_level",0) for f in forecasts.values()])
        rows=[];draws={}
        for c,p in zip(candidates,hcp_predictions):
            row={**c,**p};row["future_ram_available"]=future_ram;row["future_cpu_utilization"]=future_cpu;row["thermal_cost"]=p.get("thermal_delta_c",0.0);row["switching_cost"]=switch_costs.get(c["name"],0.0)
            if row.get("expected_memory",row.get("peak_memory",0))>future_ram:continue
            compute_fraction=c.get("depth",12)*c.get("width",512)/(12*512)
            if future_cpu>=97 and compute_fraction>=.35:continue
            if future_thermal>=3 and compute_fraction>=.35:continue
            if future_thermal>=2 and compute_fraction>=.70:continue
            current_temp=context.get("device_temperature_c")
            if self.thermal_limit_c is not None and current_temp is not None and current_temp+row["thermal_cost"]>self.thermal_limit_c:continue
            if self.quality_floor>0 and (p.get("prediction_accuracy") is None or p["prediction_accuracy"]<self.quality_floor):continue
            rows.append(row)
            if "draws" in p:draws[c["name"]]=p["draws"]
        if not rows:return {"selected":None,"pareto":[],"explanation":{"triggering_constraint":"no candidate safe under forecast resource limits"}}
        if self.require_calibrated and any(r.get("uncertainty_status")!="conformal_calibrated" for r in rows):
            return {"selected":None,"pareto":[],"explanation":{"triggering_constraint":"conformal calibration is required for chance-constrained selection"}}
        if self.require_uncertainty and not draws:return {"selected":None,"pareto":[],"explanation":{"triggering_constraint":"predictive uncertainty draws missing; chance-constrained selection fails closed"}}
        if draws:
            rows=[r for r in rows if r["name"] in draws]
        if draws and rows:
            drawmap={name:{key:values for key,values in (("memory",d.get("peak_memory",[])),("latency",d.get("inference_latency",[]))) if len(values)} for name,d in draws.items()}
            limits={"memory":(future_ram,"max")}
            if context.get("latency_budget_ms") is not None:limits["latency"]=(context["latency_budget_ms"],"max")
            cc=chance_constrained(rows,drawmap,limits,self.risk);safe_names={c["name"] for c in cc["accepted"]};rows=[r for r in rows if r["name"] in safe_names]
        if not rows:return {"selected":None,"pareto":[],"explanation":{"triggering_constraint":"chance constraint rejected all candidates"}}
        directions={"inference_latency":True,"expected_memory":True,"peak_memory":True,"energy_per_inference":True,"thermal_cost":True,"prediction_accuracy":False,"switching_cost":True}
        objectives={k:v for k,v in directions.items() if all(k in r and r[k] is not None for r in rows)};front=pareto_front(rows,objectives) if objectives else rows
        weighted=[("inference_latency","latency",True),("expected_memory","memory",True),("peak_memory","memory",True),("energy_per_inference","energy",True),("thermal_cost","thermal",True),("prediction_accuracy","quality",False),("switching_cost","switching",True)]
        def utility(row):
            score=0.0
            for key,weight,direction in weighted:
                vals=[float(r[key]) for r in front if r.get(key) is not None]
                if key not in row or row[key] is None or not vals:continue
                lo,hi=min(vals),max(vals);value=(float(row[key])-lo)/(hi-lo) if hi>lo else 0.;score+=self.weights[weight]*(value if direction else 1-value)
            if row.get("prediction_accuracy") is not None:score-=difficulty["input_complexity"]*.2*float(row["prediction_accuracy"])
            # Explicit capacity prior for difficult inputs; report this as a heuristic until task-level accuracy is measured.
            compute=float(row.get("depth",1)*row.get("width",1));max_compute=max(float(r.get("depth",1)*r.get("width",1)) for r in front)
            if difficulty["input_complexity"] and max_compute:score-=difficulty["input_complexity"]*.05*compute/max_compute
            return score
        selected=min(front,key=utility)
        uncertainty=selected.get("uncertainty") or {}
        if selected.get("uncertainty_std_c") is not None:uncertainty={**uncertainty,"thermal_delta_std_c":selected["uncertainty_std_c"]}
        explanation={"previous_configuration":active_name,"selected_configuration":selected["name"],"resource_conditions":{"available_ram":context.get("ram_available"),"future_min_ram":future_ram,"cpu_utilization":context.get("cpu_utilization"),"future_max_cpu":future_cpu,"thermal_status":context.get("thermal_status"),"forecast_thermal_level":future_thermal},"predicted_performance":{k:selected.get(k) for k in ("inference_latency","expected_memory","peak_memory","energy_per_inference","thermal_cost")},"uncertainty":uncertainty,"triggering_constraint":"forecast-aware Pareto utility and chance constraints","expected_benefit":{k:selected.get(k) for k in ("inference_latency","peak_memory","energy_per_inference","thermal_cost","prediction_accuracy") if selected.get(k) is not None},"input_difficulty":difficulty,"risk_budget":self.risk}
        return {"selected":selected,"pareto":front,"explanation":explanation}
