"""Export each shared-weight catalog configuration as a fixed mobile ONNX graph."""
import argparse, hashlib, json, sys
import pickle
from pathlib import Path
import torch
import yaml
ROOT=Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from aura.models import AdaptiveSuperNetwork
from aura.onnx.export_model import FixedAURA

def export(checkpoint=ROOT/"checkpoints/aura_phase1_best.pt",output=ROOT/"android_app/app/src/main/assets/models"):
    checkpoint=Path(checkpoint);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    model=AdaptiveSuperNetwork().eval();model.load_state_dict(payload.get("model_state",payload.get("state_dict",payload)))
    # The shared root catalog is authoritative; checkpoint metadata may have
    # been produced before the catalog was expanded.
    configs=yaml.safe_load((ROOT/"configs/model.yaml").read_text())["configurations"]
    rows={}
    for name,cfg in configs.items():
        target=output/f"{name}.onnx"
        wrapper=FixedAURA(model,int(cfg["depth"]),int(cfg["width"])).eval()
        torch.onnx.export(wrapper,torch.zeros(1,3,32,32),target,input_names=["images"],output_names=["logits"],dynamic_axes={"images":{0:"batch"},"logits":{0:"batch"}},opset_version=18,dynamo=False)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        rows[name]={**cfg,"file":target.name,"sha256":digest,"precision":"fp32","backend":"onnxruntime-cpu"}
    class_names=None
    labels=ROOT/"data/cifar-100-python/meta"
    if labels.exists():
        with labels.open("rb") as f: meta=pickle.load(f,encoding="bytes")
        class_names=[x.decode("utf-8") if isinstance(x,bytes) else str(x) for x in meta.get(b"fine_label_names",[])]
    if class_names:(output/"class_names.json").write_text(json.dumps(class_names,indent=2))
    (output/"models.json").write_text(json.dumps({"source_checkpoint":str(checkpoint),"classes":100,"input":{"shape":[1,3,32,32],"layout":"NCHW","normalization":{"mean":[0.5071,0.4867,0.4408],"std":[0.2675,0.2565,0.2761]}},"configurations":rows},indent=2))
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",default=str(ROOT/"checkpoints/aura_phase1_best.pt"));p.add_argument("--output",default=str(ROOT/"android_app/app/src/main/assets/models"));a=p.parse_args();print(json.dumps(export(a.checkpoint,a.output),indent=2))

