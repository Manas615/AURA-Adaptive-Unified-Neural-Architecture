"""Compare exported ONNX CPU logits with the matching actual Phase 1 subnet."""
import json,sys
from pathlib import Path
import numpy as np,torch,onnxruntime as ort
ROOT=Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from aura.deployment.onnx.model_export import export
from aura.profiling.benchmark_collector import load_phase1

def validate(checkpoint=ROOT/"checkpoints/aura_phase1_best.pt",model_dir=ROOT/"android_app/app/src/main/assets/models",atol=2e-4,rtol=2e-4):
    model_dir=Path(model_dir);manifest=json.loads((model_dir/"models.json").read_text());model=load_phase1(checkpoint)
    rng=np.random.default_rng(177);rows=[]
    for name,cfg in manifest["configurations"].items():
        x=rng.standard_normal((1,3,32,32),dtype=np.float32)
        with torch.inference_mode(): expected=model(torch.from_numpy(x),depth=cfg["depth"],channels=cfg["width"])["logits"].numpy()
        session=ort.InferenceSession(str(model_dir/cfg["file"]),providers=["CPUExecutionProvider"]);actual=session.run(["logits"],{"images":x})[0]
        max_abs=float(np.max(np.abs(expected-actual)));ok=bool(np.allclose(expected,actual,atol=atol,rtol=rtol))
        rows.append({"configuration":name,"passed":ok,"max_abs_error":max_abs,"atol":atol,"rtol":rtol,"providers":session.get_providers()})
    report={"source":"actual Phase 1 checkpoint","runtime":"ONNX Runtime CPU","cases":rows,"passed":all(r["passed"] for r in rows)}
    (model_dir/"validation.json").write_text(json.dumps(report,indent=2))
    if not report["passed"]:raise AssertionError(report)
    return report
if __name__=="__main__":print(json.dumps(validate(),indent=2))

