"""Hardware-feature embedding plus regularized device-local residual calibration."""
import time
import numpy as np
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge

NUMERIC=["cpu_cores","ram_total","ram_available"]
CATEGORICAL=["device_family","processor","execution_backend"]

class DeviceEmbedding:
    def __init__(self,alpha=1.0):
        self.alpha=alpha;self.features=ColumnTransformer([("numeric",StandardScaler(),NUMERIC),("categorical",OneHotEncoder(handle_unknown="ignore"),CATEGORICAL)])
        self.calibrator=Ridge(alpha=alpha);self.ready=False;self.base=None
    def fit_base(self,profiles,target="inference_latency"):
        x=self.features.fit_transform(profiles);self.base=float(np.median(profiles[target]));residual=np.asarray(profiles[target],float)-self.base
        self.calibrator.fit(x,residual);self.ready=True;return self
    def predict(self,profile):
        if not self.ready:raise RuntimeError("fit base-device profiles first")
        return self.base+self.calibrator.predict(self.features.transform(profile))
    def calibrate_device(self,profile,observations,target="inference_latency",safe_limits=None):
        """Fit a small device residual with regularization; reject unsafe benchmark records."""
        if not self.ready:raise RuntimeError("base model is not fitted")
        if not safe_limits:raise ValueError("explicit latency and/or memory safety limits are required for calibration operations")
        safe=observations.copy()
        if "inference_latency" in safe_limits:safe=safe[safe.inference_latency<=safe_limits["inference_latency"]]
        if "peak_memory" in safe_limits:safe=safe[safe.peak_memory<=safe_limits["peak_memory"]]
        if safe.empty:raise ValueError("no safe calibration benchmark rows")
        started=time.perf_counter();x=self.features.transform(safe);base=np.asarray(self.predict(profile)).reshape(-1)[0]
        # Ridge intercept update from few safe operations; feature encoding is fixed.
        local=Ridge(alpha=self.alpha).fit(x,np.asarray(safe[target],float)-base)
        return {"predictions":base+local.predict(self.features.transform(profile)),"operations":len(safe),"calibration_overhead_seconds":time.perf_counter()-started,"calibrator":local}
