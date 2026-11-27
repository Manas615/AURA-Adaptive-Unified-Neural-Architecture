"""Thread-safe shared-weight execution; switches happen at request boundaries."""
import time
import torch
from aura.profiling.benchmark_collector import load_phase1

class InferenceExecutor:
    def __init__(self, checkpoint="checkpoints/aura_phase1_best.pt", device=None, model=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model=model or load_phase1(checkpoint,device=self.device)
        self.lock=__import__("threading").RLock();self.active=None
    @torch.inference_mode()
    def infer(self, inputs, config, adaptive_exit=False, distribution_shift=False, minimum_confidence=0.80, maximum_entropy=0.50):
        with self.lock:
            start=time.perf_counter(); self.active=config["name"]
            x=inputs.to(self.device)
            if adaptive_exit and hasattr(self.model,"forward_adaptive"):
                result=self.model.forward_adaptive(x,depth=config["depth"],channels=config["width"],distribution_shift=distribution_shift,minimum_confidence=minimum_confidence,maximum_entropy=maximum_entropy)
            else:result=self.model(x,depth=config["depth"],channels=config["width"])
            if self.device.type=="cuda": torch.cuda.synchronize(self.device)
            return result,(time.perf_counter()-start)*1000
