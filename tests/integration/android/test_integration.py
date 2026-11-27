from pathlib import Path
from aura.deployment.onnx.runtime_bridge import readiness

def test_android_models_exported_and_validated():
    root=Path(__file__).resolve().parents[3]
    result=readiness(root)
    assert result["checks"]["android_models"]
    assert (root/"android_app/app/src/main/assets/models/validation.json").exists()


