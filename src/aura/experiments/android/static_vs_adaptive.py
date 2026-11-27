"""Paired significance test over actual per-run measurements, if supplied."""
import pandas as pd
from scipy.stats import wilcoxon

def compare(path,static_name="performance",adaptive_name="adaptive"):
    df=pd.read_csv(path);real=df[df.measurement_type=="measured"]
    piv=real.pivot_table(index=["device_id","sample_id"],columns="strategy",values="latency_ms",aggfunc="mean")
    if static_name not in piv or adaptive_name not in piv:raise ValueError("paired static and adaptive measured rows are required")
    paired=piv[[static_name,adaptive_name]].dropna()
    if len(paired)<2:raise ValueError("at least two paired observations are required")
    test=wilcoxon(paired[static_name],paired[adaptive_name])
    return {"n_pairs":len(paired),"static_mean_ms":float(paired[static_name].mean()),"adaptive_mean_ms":float(paired[adaptive_name].mean()),"wilcoxon_statistic":float(test.statistic),"p_value":float(test.pvalue)}
