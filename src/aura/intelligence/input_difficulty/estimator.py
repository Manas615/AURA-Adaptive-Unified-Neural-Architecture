"""Input and prediction difficulty metrics for allocation and adaptive early exits."""
import numpy as np
import torch

class InputDifficultyEstimator:
    def __init__(self):self.reference_mean=None;self.reference_precision=None
    def fit_reference(self,features):
        x=np.asarray(features,float);self.reference_mean=x.mean(0);cov=np.cov(x,rowvar=False)+np.eye(x.shape[1])*1e-5;self.reference_precision=np.linalg.pinv(cov);return self
    @staticmethod
    def image_features(x):
        a=x.detach().float().cpu().numpy()
        if a.ndim==4:a=a[0]
        flat=a.reshape(-1);return np.array([float(np.std(a)),float(np.mean(np.abs(np.diff(a,axis=-1)))),float(np.mean(np.abs(np.diff(a,axis=-2)))),float(np.mean(np.abs(flat))),float(np.percentile(flat,95)-np.percentile(flat,5))])
    def estimate(self,x,logits=None):
        feat=self.image_features(x);shift=None
        if self.reference_mean is not None:
            d=feat-self.reference_mean;shift=float(np.sqrt(max(0,d@self.reference_precision@d)))
        uncertainty=None;entropy=None;margin=None
        if logits is not None:
            probs=torch.softmax(logits.float(),dim=-1);top=probs.topk(min(2,probs.shape[-1]),dim=-1).values
            entropy=float((-(probs*probs.clamp_min(1e-12).log()).sum(-1).mean()/np.log(probs.shape[-1])).item())
            margin=float((top[...,0]-top[...,1]).mean().item()) if top.shape[-1]>1 else float(top[...,0].mean().item());uncertainty=1-margin
        complexity=float(np.clip(.45*feat[0]+.25*feat[1]+.2*feat[2]+.1*min(1,feat[4]),0,1))
        return {"input_complexity":complexity,"prediction_entropy":entropy,"prediction_uncertainty":uncertainty,"distribution_shift":shift}
    @staticmethod
    def choose_exit(logits_by_depth,min_confidence=.65,max_entropy=.55,shifted=False):
        if not logits_by_depth:raise ValueError("at least one exit prediction is required")
        depths=sorted((int(k),v) for k,v in logits_by_depth.items())
        for depth,logits in depths:
            p=torch.softmax(logits.float(),dim=-1);confidence=p.max(-1).values.mean().item();entropy=(-(p*p.clamp_min(1e-12).log()).sum(-1).mean()/np.log(p.shape[-1])).item()
            if not shifted and confidence>=min_confidence and entropy<=max_entropy:return {"depth":depth,"logits":logits,"abstain":False}
        depth,logits=depths[-1];p=torch.softmax(logits.float(),dim=-1);confidence=p.max(-1).values.mean().item()
        return {"depth":depth,"logits":logits,"abstain":confidence<min_confidence}
