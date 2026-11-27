"""Adapter to the Phase 2 HCP predictor; absent artifacts are reported clearly."""
import pandas as pd

class HCPInterface:
    def __init__(self,model_path="checkpoints/hcp/hcp.pt",preprocessor_path="checkpoints/hcp/preprocessor.joblib"):
        self.predictor=None;self.status="unavailable"
        try:
            from aura.hardware_predictor.inference import HCP
            self.predictor=HCP(model_path,preprocessor_path);self.status="ready"
        except (FileNotFoundError,ImportError,ValueError) as exc: self.status=f"unavailable: {exc}"
    def predict(self,context,candidates):
        if self.predictor is None: raise RuntimeError("HCP is not trained/available")
        rows=[]
        for cfg in candidates:
            row={**context,"model_depth":cfg["depth"],"model_width":cfg["width"],"precision":cfg.get("precision","fp32"),"execution_backend":cfg.get("backend","pytorch")}
            rows.append(row)
        return self.predictor.predict(pd.DataFrame(rows))
