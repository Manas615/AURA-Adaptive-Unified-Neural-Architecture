"""Python-side bridge metadata and cross-phase artifact readiness check."""
from pathlib import Path
import json

def readiness(root="."):
    root=Path(root)
    checks={"phase1_checkpoint":(root/"checkpoints/aura_phase1_best.pt").exists(),"phase2_hcp":(root/"checkpoints/hcp/hcp.pt").exists(),"phase2_preprocessor":(root/"checkpoints/hcp/preprocessor.joblib").exists(),"phase3_runtime":(root/"src/aura/runtime/aura_controller.py").exists(),"android_models":(root/"android_app/app/src/main/assets/models/models.json").exists()}
    return {"checks":checks,"ready_for_hcp_android":checks["phase1_checkpoint"] and checks["phase2_hcp"] and checks["phase2_preprocessor"],"fallback":"rule-based" if not checks["phase2_hcp"] else None}
