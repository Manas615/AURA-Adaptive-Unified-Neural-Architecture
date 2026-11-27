"""Phase 1 candidate configurations and safe runtime validation."""
from pathlib import Path
import yaml

class ConfigurationManager:
    def __init__(self, path="configs/model.yaml"):
        doc=yaml.safe_load(Path(path).read_text())
        self.configurations={name:{**cfg,"name":name,"precision":"fp32","backend":"pytorch"} for name,cfg in doc["configurations"].items()}
    def all(self): return [dict(x) for x in self.configurations.values()]
    def get(self,name): return dict(self.configurations[name])
    def validate(self,cfg):
        expected=self.configurations.get(cfg.get("name"))
        if (expected is None or cfg.get("depth") != expected["depth"]
                or cfg.get("width") != expected["width"]):
            raise ValueError("Unsupported model configuration")
        return cfg
