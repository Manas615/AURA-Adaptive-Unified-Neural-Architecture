from .constraint_manager import feasible
from .pareto_optimizer import pareto_front

def select_configurations(candidates, predictor, constraints=None, weights=None):
    constraints=constraints or {};weights=weights or {"inference_latency":.35,"peak_memory":.2,"energy_per_inference":.15,"prediction_accuracy":.3}
    preds=predictor.predict(candidates); scored=[]
    for config,pred in zip(candidates,preds):
        row={**config,**pred}
        if feasible(pred,**constraints): scored.append(row)
    if not scored: return {"selected":None,"pareto":[],"reason":"no feasible configuration"}
    objectives={k:k!="prediction_accuracy" for k in weights if any(k in x for x in scored)}
    front=pareto_front(scored,objectives)
    def norm(key):
        vals=[float(r[key]) for r in front]; lo=min(vals); hi=max(vals);return lambda x:(float(x[key])-lo)/(hi-lo) if hi>lo else 0.0
    norms={k:norm(k) for k in weights if k in objectives}
    def score(r): return sum(w*(1-norms[k](r) if k=="prediction_accuracy" else norms[k](r)) for k,w in weights.items() if k in norms)
    selected=min(front,key=score)
    return {"selected":selected,"pareto":front,"reason":"lowest configured weighted objective among feasible Pareto candidates"}
