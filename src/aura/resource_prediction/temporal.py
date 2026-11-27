"""Multi-horizon GRU/LSTM/TCN resource forecasting from timestamped device history."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

FEATURES=["ram_available","cpu_utilization","thermal_level","device_temperature_c","battery_level","inference_latency","memory_pressure"]
TARGETS=["ram_available","cpu_utilization","thermal_level","device_temperature_c","battery_discharge_rate","inference_latency"]
THERMAL={"nominal":0,"warm":1,"moderate":1,"severe":2,"hot":3,"critical":4}

def prepare_history(frame):
    data=frame.copy();data["measurement_timestamp"]=pd.to_datetime(data.measurement_timestamp,utc=True,errors="coerce")
    data=data.dropna(subset=["device_id","measurement_timestamp"]).sort_values(["device_id","measurement_timestamp"])
    if "thermal_status" in data:data["thermal_level"]=data.thermal_status.map(THERMAL)
    if "battery_level" in data and "measurement_timestamp" in data:
        elapsed=data.groupby("device_id").measurement_timestamp.diff().dt.total_seconds().replace(0,np.nan)
        drop=-data.groupby("device_id").battery_level.diff().div(elapsed)*3600
        data["battery_discharge_rate"]=drop.clip(lower=0)
        if "charging_status" in data:data.loc[data.charging_status.astype("boolean").fillna(False),"battery_discharge_rate"]=np.nan
    return data

class WindowDataset(Dataset):
    def __init__(self,frame,window=16,horizons=(1,2,4)):
        self.frame=prepare_history(frame);self.window=window;self.horizons=tuple(horizons);self.samples=[]
        for _,group in self.frame.groupby("device_id",sort=False):
            group=group.reset_index(drop=True);x=group.reindex(columns=FEATURES).apply(pd.to_numeric,errors="coerce").ffill().fillna(0).to_numpy(np.float32)
            y=group.reindex(columns=TARGETS).apply(pd.to_numeric,errors="coerce").to_numpy(np.float32)
            for end in range(window-1,len(group)-max(self.horizons)):
                self.samples.append((x[end-window+1:end+1],np.stack([y[end+h] for h in self.horizons])))
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        x,y=self.samples[index];return torch.from_numpy(x),torch.from_numpy(y)

class TCNBlock(nn.Module):
    def __init__(self,channels,dilation):
        super().__init__();self.dilation=dilation;self.conv=nn.Conv1d(channels,channels,3,dilation=dilation);self.proj=nn.Conv1d(channels,channels,1);self.norm=nn.BatchNorm1d(channels)
    def forward(self,x):
        pad=2*self.dilation;z=nn.functional.pad(x,(pad,0));z=self.conv(z);return nn.functional.relu(self.norm(z)+self.proj(x))

class TemporalForecaster(nn.Module):
    def __init__(self,architecture,input_size=len(FEATURES),output_size=len(TARGETS),horizons=3,hidden=64):
        super().__init__();self.architecture=architecture.lower();self.horizons=horizons;self.output_size=output_size
        if self.architecture in ("gru","lstm"):
            cls=nn.GRU if self.architecture=="gru" else nn.LSTM;self.encoder=cls(input_size,hidden,batch_first=True)
        elif self.architecture=="tcn":
            self.input=nn.Conv1d(input_size,hidden,1);self.encoder=nn.Sequential(TCNBlock(hidden,1),TCNBlock(hidden,2),TCNBlock(hidden,4))
        else:raise ValueError("architecture must be gru, lstm, or tcn")
        self.head=nn.Linear(hidden,horizons*output_size)
    def forward(self,x):
        if self.architecture=="tcn":h=self.encoder(self.input(x.transpose(1,2)))[:,:,-1]
        else:
            out=self.encoder(x)[0];h=out[:,-1]
        return self.head(h).view(x.shape[0],self.horizons,self.output_size)

def save_forecaster(model,path,architecture,horizons):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"architecture":architecture,"horizons":list(horizons),"input_size":len(FEATURES),"output_size":len(TARGETS),"forecast_scaling":model.forecast_scaling,"forecast_target_mask":model.forecast_target_mask},path)

def load_forecaster(path,map_location="cpu"):
    payload=torch.load(path,map_location=map_location,weights_only=False);model=TemporalForecaster(payload["architecture"],payload["input_size"],payload["output_size"],len(payload["horizons"]))
    model.load_state_dict(payload["state_dict"]);model.forecast_scaling=payload["forecast_scaling"];model.forecast_target_mask=payload["forecast_target_mask"]
    return model,payload["horizons"]

class TemporalForecastAdapter:
    """Convert the trained forecaster's latest measured window into horizon records."""
    def __init__(self,model,horizons,window=16):self.model=model;self.horizons=tuple(horizons);self.window=window
    def __call__(self,context,history):
        rows=[]
        for event in history:
            c=event.get("context",{});stamp=event.get("timestamp")
            if isinstance(stamp,(int,float)):stamp=pd.to_datetime(stamp,unit="s",utc=True)
            rows.append({**c,"inference_latency":event.get("actual_latency_ms",0),"measurement_timestamp":stamp})
        rows.append({**context,"measurement_timestamp":pd.Timestamp.now(tz="UTC")})
        frame=prepare_history(pd.DataFrame(rows));x=frame.reindex(columns=FEATURES).apply(pd.to_numeric,errors="coerce").ffill().fillna(0).to_numpy(np.float32)[-self.window:]
        if len(x)<self.window:raise ValueError("Not enough runtime history for a forecast window")
        scaling=getattr(self.model,"forecast_scaling",None)
        if scaling is None:raise ValueError("forecast scaling metadata is required")
        xx=(x-np.asarray(scaling["x_mean"]))/np.asarray(scaling["x_scale"])
        with torch.no_grad():pred=self.model(torch.from_numpy(xx[None])).numpy()[0]
        pred=pred*np.asarray(scaling["y_scale"])+np.asarray(scaling["y_mean"])
        available=getattr(self.model,"forecast_target_mask",[True]*len(TARGETS))
        return {h:{k:float(v) for k,v,ok in zip(TARGETS,row,available) if ok} for h,row in zip(self.horizons,pred)}

def train_temporal(frame,architecture,window=16,horizons=(1,2,4),epochs=30,batch_size=32,seed=17,save_path=None):
    """Train only with device-held-out validation; caller must provide timestamped real rows."""
    if "measurement_type" not in frame or not (frame.measurement_type=="measured").all():raise ValueError("temporal training requires rows explicitly labeled measurement_type=measured")
    torch.manual_seed(seed);dataset=WindowDataset(frame,window,horizons)
    if len(dataset)<4:raise ValueError("Insufficient continuous time-series windows for temporal training")
    groups=prepare_history(frame).device_id.astype(str).unique()
    if len(groups)<2:raise ValueError("At least two devices are required for device-held-out temporal validation")
    from sklearn.model_selection import GroupShuffleSplit
    # Assign sequence membership by source device, never split adjacent windows randomly.
    owner=[]
    for device,group in prepare_history(frame).groupby("device_id",sort=False):owner.extend([str(device)]*max(0,len(group)-window-max(horizons)+1))
    split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed);tr,te=next(split.split(np.zeros(len(owner)),groups=owner))
    x_train=np.stack([dataset.samples[i][0] for i in tr]);y_train=np.stack([dataset.samples[i][1] for i in tr])
    xm=np.nanmean(x_train,(0,1));xs=np.nanstd(x_train,(0,1));xs[~np.isfinite(xs)|(xs<1e-6)]=1
    ym=np.nanmean(y_train,(0,1));ym[~np.isfinite(ym)]=0;ys=np.nanstd(y_train,(0,1));ys[~np.isfinite(ys)|(ys<1e-6)]=1
    if not np.isfinite(y_train).any():raise ValueError("no measured forecast targets in training windows")
    class Normalized(Dataset):
        def __init__(self,indices):self.indices=indices
        def __len__(self):return len(self.indices)
        def __getitem__(self,k):
            x,y=dataset.samples[self.indices[k]];return torch.from_numpy((x-xm)/xs),torch.from_numpy((y-ym)/ys)
    train=DataLoader(Normalized(tr),batch_size=batch_size,shuffle=True);test=DataLoader(Normalized(te),batch_size=batch_size)
    model=TemporalForecaster(architecture,horizons=len(horizons));opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    for _ in range(epochs):
        model.train()
        for x,y in train:
            opt.zero_grad();prediction=model(x);mask=torch.isfinite(y)
            if not mask.any():continue
            loss=nn.functional.smooth_l1_loss(prediction[mask],y[mask]);loss.backward();opt.step()
    model.eval();pred=[];actual=[]
    with torch.no_grad():
        for x,y in test:pred.extend(model(x).numpy());actual.extend(y.numpy())
    p=np.asarray(pred)*ys+ym;a=np.asarray(actual)*ys+ym;mae=np.full((len(horizons),len(TARGETS)),np.nan);supported=np.isfinite(y_train).any((0,1))
    for hi in range(len(horizons)):
        for ti in range(len(TARGETS)):
            valid=np.isfinite(a[:,hi,ti]) if supported[ti] else np.zeros(len(a),dtype=bool)
            if valid.any():mae[hi,ti]=np.mean(np.abs(p[valid,hi,ti]-a[valid,hi,ti]))
    model.forecast_scaling={"x_mean":xm.tolist(),"x_scale":xs.tolist(),"y_mean":ym.tolist(),"y_scale":ys.tolist()}
    model.forecast_target_mask=np.isfinite(y_train).any((0,1)).tolist()
    if save_path is not None:save_forecaster(model,save_path,architecture,horizons)
    metrics=[[float(v) if np.isfinite(v) else None for v in row] for row in mae]
    return model,{"architecture":architecture,"seed":seed,"horizons_steps":list(horizons),"targets":TARGETS,"target_available":dict(zip(TARGETS,model.forecast_target_mask)),"mae_by_horizon_target":metrics,"train_windows":len(tr),"test_windows":len(te),"test_device_count":len(set(owner[i] for i in te))}
