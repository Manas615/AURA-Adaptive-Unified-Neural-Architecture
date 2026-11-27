"""Train HCP and device-held-out baseline comparisons."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error
from .hcp_model import HCPModel

TARGETS=["inference_latency","peak_memory","prediction_accuracy","energy_per_inference"]
CATEGORICAL=["device_family","processor","execution_backend","thermal_status","workload_type","precision"]
DROP=["device_id","measurement_timestamp","measurement_type","measurement_method"]

def train(path, output="checkpoints/hcp", epochs=250, seed=17):
    df=pd.read_csv(path)
    if "measurement_type" not in df or not (df.measurement_type=="measured").all():raise ValueError("HCP training requires rows explicitly labeled measurement_type=measured")
    targets=[x for x in TARGETS if x in df and df[x].notna().sum() >= 3]
    if not targets: raise ValueError("Need at least one measured target with three nonmissing rows")
    y=df[targets].copy()
    for c in y: y[c]=pd.to_numeric(y[c],errors="coerce")
    valid=y.notna().all(axis=1); df=df[valid].reset_index(drop=True); y=y[valid].to_numpy(dtype=float)
    X=df.drop(columns=[c for c in TARGETS+DROP if c in df]); cats=[c for c in CATEGORICAL if c in X]; nums=[c for c in X if c not in cats]
    prep=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=True)),("scale",StandardScaler())]),nums),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),cats)])
    groups=df.device_id.astype(str).to_numpy(); splitter=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed)
    tr,te=next(splitter.split(X,y,groups)); xx=prep.fit_transform(X.iloc[tr]); xt=prep.transform(X.iloc[te]);
    ys=np.nanmean(y[tr],axis=0); yscale=np.nanstd(y[tr],axis=0); yscale[yscale==0]=1
    yt=(y[tr]-ys)/yscale
    torch.manual_seed(seed); model=HCPModel(xx.shape[1],len(targets)); opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-4); tx=torch.tensor(xx,dtype=torch.float32); ty=torch.tensor(yt,dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad(); loss=torch.nn.functional.mse_loss(model(tx),ty); loss.backward(); opt.step()
    model.eval(); pred=(model(torch.tensor(xt,dtype=torch.float32)).detach().numpy()*yscale)+ys
    report={"targets":targets,"heldout_devices":sorted(set(groups[te])),"train_devices":sorted(set(groups[tr])),"mlp_mae":{k:float(mean_absolute_error(y[te,j],pred[:,j])) for j,k in enumerate(targets)},"baselines":{},"rows_train":len(tr),"rows_test":len(te)}
    models={"random_forest":MultiOutputRegressor(RandomForestRegressor(n_estimators=200,random_state=seed)),"gradient_boosting":MultiOutputRegressor(GradientBoostingRegressor(random_state=seed))}
    try:
        from xgboost import XGBRegressor
        models["xgboost"]=MultiOutputRegressor(XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,objective="reg:squarederror",n_jobs=1,verbosity=0))
    except ImportError: report["xgboost_status"]="not_installed"
    for name,baseline in models.items():
        baseline.fit(xx,y[tr]); bp=baseline.predict(xt); report["baselines"][name]={k:float(mean_absolute_error(y[te,j],bp[:,j])) for j,k in enumerate(targets)}
    out=Path(output);out.mkdir(parents=True,exist_ok=True); torch.save({"state_dict":model.state_dict(),"input_dim":xx.shape[1],"targets":targets,"y_mean":ys,"y_scale":yscale},out/"hcp.pt")
    import joblib
    joblib.dump(prep,out/"preprocessor.joblib");(out/"evaluation.json").write_text(json.dumps(report,indent=2));return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("profiles");p.add_argument("--output",default="checkpoints/hcp");p.add_argument("--epochs",type=int,default=250);a=p.parse_args();print(json.dumps(train(a.profiles,a.output,a.epochs),indent=2))
