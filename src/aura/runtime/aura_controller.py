"""AURA Runtime Controller: monitor, choose, switch at request boundary, learn."""
import logging, time
import torch
from aura.optimization.pareto_optimizer import pareto_front
from aura.runtime.configuration_manager import ConfigurationManager
from aura.runtime.inference_executor import InferenceExecutor
from aura.monitoring.resource_monitor import ResourceMonitor
from aura.monitoring.workload_monitor import WorkloadMonitor
from aura.monitoring.performance_tracker import PerformanceTracker
from aura.policy_engine.hcp_interface import HCPInterface
from aura.policy_engine.contextual_bandit import ContextualBandit
from aura.policy_engine.decision_policy import RulePolicy
from aura.switching.cooldown_manager import CooldownManager
from aura.switching.hysteresis import Hysteresis
from aura.feedback.feedback_collector import FeedbackCollector
from aura.feedback.policy_updater import PolicyUpdater
from aura.safety_controller.multi_objective import MultiObjectiveSafeController

log=logging.getLogger("aura.runtime")

class AURARuntimeController:
    def __init__(self,checkpoint="checkpoints/aura_phase1_best.pt",policy="hcp_pareto",device=None,monitor=None,executor=None,hcp=None,feedback_path="results/runtime/feedback.jsonl",cooldown_seconds=5,quality_floor=.0,research_controller=None,resource_forecaster=None,thermal_predictor=None,adaptive_exit=False):
        self.configs=ConfigurationManager();self.executor=executor or InferenceExecutor(checkpoint,device);self.monitor=monitor or ResourceMonitor();self.hcp=hcp or HCPInterface();self.policy=policy
        self.rule=RulePolicy();self.bandit=ContextualBandit();self.updater=PolicyUpdater(self.bandit);self.workload=WorkloadMonitor();self.history=PerformanceTracker();self.feedback=FeedbackCollector(feedback_path);self.cooldown=CooldownManager(cooldown_seconds);self.hysteresis=Hysteresis(.10)
        self.active=None;self.switch_count=0;self.switch_overhead_ms=0.0;self.quality_floor=quality_floor;self.policy_status="rule_fallback" if self.hcp.predictor is None else "hcp_ready"
        self.research_controller=research_controller;self.resource_forecaster=resource_forecaster;self.thermal_predictor=thermal_predictor;self.adaptive_exit=adaptive_exit
        self._config_since=time.monotonic();self._time_by_config={};self._last_change_time=None
    @staticmethod
    def _cost(cfg): return cfg["depth"]*cfg["width"]
    def _safe(self,cfg,context):
        # Apply the same resource limits to every catalog item by normalized compute cost.
        compute_fraction=self._cost(cfg)/(12*512)
        if context.get("thermal_status") in ("critical","hot","severe") and compute_fraction>=.35:return False
        if context.get("cpu_utilization",0)>=97 and compute_fraction>=.35:return False
        total=max(1,context.get("ram_total") or 1);available=context.get("ram_available") or 0
        ratio=available/total
        minimum_ram=.035+.265*compute_fraction
        return ratio>=minimum_ram
    def _choose(self,context,inputs=None):
        candidates=self.configs.all();safe=[c for c in candidates if self._safe(c,context)]
        if not safe: return self.configs.get("ultra-light"),{},"emergency_fallback"
        if self.research_controller is not None and self.hcp.predictor is not None:
            try:
                predictions=self.hcp.predict(context,safe)
                for cfg,p in zip(safe,predictions):
                    p["uncertainty"]=p.get("uncertainty_95");p["draws"]=p.get("predictive_samples",{})
                    if self.thermal_predictor is not None:
                        profile={**context,"model_depth":cfg["depth"],"model_width":cfg["width"],"inference_latency":p.get("inference_latency",0)}
                        p.update(self.thermal_predictor.predict(profile))
                forecasts=self.resource_forecaster(context,self.history.snapshot()) if callable(self.resource_forecaster) else {}
                result=self.research_controller.select(context,safe,predictions,forecasts,inputs,self.active["name"] if self.active else None)
                if result.get("selected"):
                    chosen={k:v for k,v in result["selected"].items() if k not in ("draws","predictive_samples")};return self.configs.get(chosen["name"]),{**chosen,"explanation":result["explanation"]},"research_safe_controller"
                return self.rule.choose(safe,context),{"explanation":result.get("explanation")},"research_safe_constraint_fallback"
            except Exception as exc:log.warning("Research controller falling back to standard policy: %s",exc)
        if self.policy=="static": candidate=self.configs.get("balanced") if any(c["name"]=="balanced" for c in safe) else safe[0];return candidate,{},"static"
        if self.policy=="rule" or self.hcp.predictor is None:
            return self.rule.choose(safe,context),{},"rule_fallback" if self.policy!="rule" else "rule"
        if self.policy=="bandit":
            c=self.bandit.choose(safe,context,lambda x:x in safe);return c,{},"contextual_bandit"
        try:
            predictions=self.hcp.predict(context,safe)
            rows=[{**c,**p} for c,p in zip(safe,predictions)]
            # Missing targets are excluded from objectives instead of guessed.
            keys=[k for k in ("inference_latency","peak_memory","energy_per_inference","prediction_accuracy") if all(r.get(k) is not None for r in rows)]
            if not keys: raise ValueError("HCP has no comparable predicted targets")
            objectives={k:k!="prediction_accuracy" for k in keys};front=pareto_front(rows,objectives)
            chosen=min(front,key=lambda r:sum((float(r[k]) if k!="prediction_accuracy" else -float(r[k])) for k in keys))
            report={k:v for k,v in chosen.items() if k not in ("predictive_samples","draws")}
            return self.configs.get(chosen["name"]),report,"hcp_pareto"
        except Exception as exc:
            log.warning("HCP prediction unavailable for current features; using rule policy: %s",exc)
            return self.rule.choose(safe,context),{},"rule_fallback"
    def _emergency(self,context,candidate):
        return not self._safe(candidate,context)
    def infer(self,inputs):
        """Select and run one inference; all architecture changes occur between calls."""
        self.workload.begin();context={**self.monitor.sample(),**self.workload.snapshot()}
        previous_configuration=self.active["name"] if self.active else None
        proposed,prediction,decision=self._choose(context,inputs);emergency=self._emergency(context,self.active) if self.active else False
        switched=False;switch_start=time.perf_counter()
        if self.active is None or self.active["name"]!=proposed["name"]:
            cur_cost=self._cost(self.active) if self.active else float("inf");new_cost=self._cost(proposed)
            resource_recovered=(context.get("ram_available",0)/max(1,context.get("ram_total",1))>.45 and context.get("cpu_utilization",100)<50 and context.get("thermal_status") in ("nominal","unavailable","unsupported_or_unavailable"))
            improvement=self.hysteresis.allow(self.active,proposed,cur_cost,new_cost,emergency)
            if new_cost>cur_cost and resource_recovered: improvement=True
            can_switch=self.cooldown.allowed(emergency) and improvement
            if can_switch:
                now=time.monotonic()
                if self.active:self._time_by_config[self.active["name"]]=self._time_by_config.get(self.active["name"],0.0)+(now-self._config_since)
                self.active=proposed;self.cooldown.switched();self.switch_count+=1;switched=True
                self._config_since=now;self._last_change_time=now
        switch_ms=(time.perf_counter()-switch_start)*1000 if switched else 0.;self.switch_overhead_ms+=switch_ms
        start=time.perf_counter()
        try:
            shifted=False;minimum_confidence=.80;maximum_entropy=.50
            if self.adaptive_exit and self.research_controller is not None:
                difficulty=self.research_controller.difficulty.estimate(inputs);shift=difficulty.get("distribution_shift")
                shifted=shift is not None and shift>3.0
                complexity=difficulty.get("input_complexity",0.0);minimum_confidence=min(.99,.80+.15*complexity);maximum_entropy=max(.15,.50-.25*complexity)
            result,latency=self.executor.infer(inputs,self.active or proposed,adaptive_exit=self.adaptive_exit,distribution_shift=shifted,minimum_confidence=minimum_confidence,maximum_entropy=maximum_entropy)
            prediction_difficulty=self.research_controller.difficulty.estimate(inputs,result.get("logits")) if self.research_controller is not None and isinstance(result,dict) and "logits" in result else None
            actual_mem=None
            try:
                import psutil;actual_mem=psutil.Process().memory_info().rss
            except Exception: pass
            after_context=None
            if switched:
                try:after_context=self.monitor.sample()
                except Exception:after_context={"status":"unavailable"}
            if self.policy=="bandit":self.updater.update(self.active or proposed,latency)
            selected=(self.active or proposed)
            explanation=prediction.get("explanation") if isinstance(prediction,dict) else None
            if explanation and explanation.get("selected_configuration")!=selected["name"]:
                explanation=dict(explanation);explanation["proposed_configuration"]=explanation.get("selected_configuration");explanation["selected_configuration"]=selected["name"];explanation["triggering_constraint"]="switching cooldown or hysteresis retained the active configuration"
            explanation=explanation or {"previous_configuration":previous_configuration,"selected_configuration":selected["name"],"resource_conditions_before":context,"resource_conditions_after":after_context,"predicted_performance":prediction,"uncertainty":(prediction or {}).get("uncertainty_95") if isinstance(prediction,dict) else None,"triggering_constraint":decision,"expected_benefit":None}
            event={"timestamp":time.time(),"context":context,"resource_conditions_after":after_context,"previous_configuration":previous_configuration,"selected_configuration":selected["name"],"selected":selected["name"],"prediction":prediction,"input_difficulty":prediction_difficulty,"actual_latency_ms":latency,"actual_memory_bytes":actual_mem,"exit_depths":result.get("exit_depths") if isinstance(result,dict) else None,"abstain":result.get("abstain") if isinstance(result,dict) else None,"decision":decision,"triggering_constraint":explanation.get("triggering_constraint",decision),"expected_benefit":explanation.get("expected_benefit"),"uncertainty":explanation.get("uncertainty"),"explanation":explanation,"switched":switched,"switch_overhead_ms":switch_ms,"outcome":"success"}
            self.history.record(event);self.feedback.record(event)
            return result,event
        except Exception as exc:
            log.exception("Inference failed; attempting ultra-light fallback")
            fallback=self.configs.get("ultra-light")
            try:
                result,latency=self.executor.infer(inputs,fallback);self.active=fallback
                event={"timestamp":time.time(),"selected":fallback["name"],"actual_latency_ms":latency,"decision":"inference_failure_fallback","outcome":"recovered","error":str(exc)}
                self.history.record(event);self.feedback.record(event);return result,event
            except Exception:
                self.workload.end();raise
        finally:self.workload.end()
    def status(self):
        spent=dict(self._time_by_config)
        if self.active:spent[self.active["name"]]=spent.get(self.active["name"],0.0)+(time.monotonic()-self._config_since)
        return {"policy":self.policy,"policy_status":self.policy_status,"hcp_status":self.hcp.status,"active_configuration":self.active["name"] if self.active else None,"switch_count":self.switch_count,"switch_overhead_ms":self.switch_overhead_ms,"time_by_configuration_seconds":spent}
