"""Package an existing Phase 2 HCP checkpoint and sklearn preprocessing for Android ORT."""
import argparse,json,sys
from pathlib import Path
import joblib,numpy as np,torch
ROOT=Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from aura.hardware_predictor.hcp_model import HCPModel

def export(model_path=ROOT/"checkpoints/hcp/hcp.pt",prep_path=ROOT/"checkpoints/hcp/preprocessor.joblib",output=ROOT/"android_app/app/src/main/assets/models"):
    model_path,prep_path,output=Path(model_path),Path(prep_path),Path(output)
    if not model_path.exists() or not prep_path.exists():raise FileNotFoundError("A trained Phase 2 HCP checkpoint and preprocessor are required; no synthetic HCP is exported")
    payload=torch.load(model_path,map_location="cpu",weights_only=False);prep=joblib.load(prep_path)
    model=HCPModel(payload["input_dim"],len(payload["targets"]));model.load_state_dict(payload["state_dict"]);model.eval()
    named={name:transformer for name,transformer,cols in prep.transformers_ if name!="remainder"}
    nums=list(prep.transformers_[0][2]);cats=list(prep.transformers_[1][2])
    npipe=named["num"];imputer=npipe.named_steps["impute"];scaler=npipe.named_steps["scale"]
    cpipe=named["cat"];cat_imputer=cpipe.named_steps["impute"];encoder=cpipe.named_steps["encode"]
    meta={"numeric_columns":nums,"numeric_medians":[float(x) for x in imputer.statistics_],"numeric_indicator_indices":[int(x) for x in imputer.indicator_.features_],"numeric_scale_mean":[float(x) for x in scaler.mean_],"numeric_scale_scale":[float(x) for x in scaler.scale_],"categorical_columns":cats,"categorical_fill":[str(x) for x in cat_imputer.statistics_],"categorical_levels":[[str(x) for x in col] for col in encoder.categories_],"targets":payload["targets"],"target_mean":np.asarray(payload["y_mean"]).tolist(),"target_scale":np.asarray(payload["y_scale"]).tolist(),"input_dim":payload["input_dim"]}
    output.mkdir(parents=True,exist_ok=True);(output/"hcp_features.json").write_text(json.dumps(meta,indent=2))
    torch.onnx.export(model,torch.zeros(1,payload["input_dim"]),output/"hcp.onnx",input_names=["features"],output_names=["normalized_predictions"],dynamic_axes={"features":{0:"batch"},"normalized_predictions":{0:"batch"}},opset_version=18,dynamo=False)
    return meta
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",default=str(ROOT/"checkpoints/hcp/hcp.pt"));p.add_argument("--preprocessor",default=str(ROOT/"checkpoints/hcp/preprocessor.joblib"));p.add_argument("--output",default=str(ROOT/"android_app/app/src/main/assets/models"));a=p.parse_args();export(a.model,a.preprocessor,a.output);print("Exported trained HCP")

