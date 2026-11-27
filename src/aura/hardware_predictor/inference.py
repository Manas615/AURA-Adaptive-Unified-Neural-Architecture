"""Inference API with Monte Carlo dropout confidence intervals."""
import joblib
import numpy as np
import torch
from .hcp_model import HCPModel

class HCP:
    def __init__(self, model_path="checkpoints/hcp/hcp.pt", preprocessor_path="checkpoints/hcp/preprocessor.joblib", device="cpu"):
        self.device=device; payload=torch.load(model_path,map_location=device,weights_only=False); self.targets=payload["targets"];self.mean=np.asarray(payload["y_mean"]);self.scale=np.asarray(payload["y_scale"]);self.preprocessor=joblib.load(preprocessor_path);self.model=HCPModel(payload["input_dim"],len(self.targets));self.model.load_state_dict(payload["state_dict"]);self.model.to(device)
        calibration_path=__import__("pathlib").Path(model_path).with_name("hcp_calibration.json")
        self.calibration_quantiles=__import__("json").loads(calibration_path.read_text()).get("quantiles") if calibration_path.exists() else None
    def predict_point(self,rows):
        x=torch.tensor(self.preprocessor.transform(rows),dtype=torch.float32,device=self.device);self.model.eval()
        with torch.no_grad():normalized=self.model(x).cpu().numpy()
        values=normalized*self.scale+self.mean
        return [{k:float(v) for k,v in zip(self.targets,row)} for row in values]
    def predict(self, rows, samples=256):
        x=torch.tensor(self.preprocessor.transform(rows),dtype=torch.float32,device=self.device);self.model.train()
        with torch.no_grad(): draws=np.stack([self.model(x).cpu().numpy() for _ in range(samples)])*self.scale+self.mean
        self.model.eval(); avg=draws.mean(0); std=draws.std(0)
        calibration=getattr(self,"calibration_quantiles",None)
        quantiles=np.asarray([calibration.get(k,1.96*std[:,i].mean()) for i,k in enumerate(self.targets)]) if calibration else None
        outputs=[]
        for index,(row,srow) in enumerate(zip(avg,std)):
            intervals={}
            calibrated_draws=draws[:,index,:].copy()
            for j,(key,value,sigma) in enumerate(zip(self.targets,row,srow)):
                radius=float(quantiles[j]) if quantiles is not None else float(1.96*sigma)
                intervals[key]=[float(value-radius),float(value+radius)]
                if calibration:
                    raw_radius=float(np.quantile(np.abs(calibrated_draws[:,j]-value),.95))
                    calibrated_draws[:,j]=value+(calibrated_draws[:,j]-value)*(radius/raw_radius if raw_radius>1e-12 else 1.0)
            outputs.append({**{k:float(v) for k,v in zip(self.targets,row)},"uncertainty_95":intervals,"uncertainty_status":"conformal_calibrated" if calibration else "mc_dropout_uncalibrated","predictive_samples":{k:calibrated_draws[:,j].astype(float).tolist() for j,k in enumerate(self.targets)}})
        return outputs
