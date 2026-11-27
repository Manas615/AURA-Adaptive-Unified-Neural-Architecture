"""MC-dropout intervals and held-out conformal calibration for HCP."""
import numpy as np
import torch

class ConformalIntervals:
    def __init__(self,coverage=.95):
        if not 0<coverage<1:raise ValueError("coverage must be in (0,1)")
        self.coverage=coverage;self.quantiles=None
    def fit(self,prediction,actual):
        residual=np.abs(np.asarray(actual)-np.asarray(prediction));n=len(residual);q=min(1.0,np.ceil((n+1)*self.coverage)/n)
        self.quantiles=np.quantile(residual,q,axis=0,method="higher");return self
    def interval(self,prediction):
        if self.quantiles is None:raise RuntimeError("fit calibration residuals first")
        p=np.asarray(prediction);return p-self.quantiles,p+self.quantiles

def mc_dropout(model,x,samples=100,device="cpu"):
    """Return mean/std over dropout passes; keep batchnorm layers in eval mode."""
    was_training=model.training;model.eval()
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.train()
    with torch.no_grad():draws=torch.stack([model(x.to(device)) for _ in range(samples)])
    model.train(was_training);return draws.mean(0),draws.std(0,unbiased=samples>1)

def violation_probability(draws,limit,direction="max"):
    values=np.asarray(draws)
    if values.size==0:raise ValueError("predictive draws are required for chance constraints")
    if direction=="max":return float(np.mean(values>limit))
    if direction=="min":return float(np.mean(values<limit))
    raise ValueError("direction must be max or min")
