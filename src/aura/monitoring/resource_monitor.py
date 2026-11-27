from aura.profiling.resource_monitor import sample_resources
from aura.profiling.hardware_detector import detect_hardware
from aura.profiling.thermal_monitor import thermal_status

class ResourceMonitor:
    def __init__(self): self.hardware=detect_hardware()
    def sample(self): return {**self.hardware,**sample_resources(),**thermal_status()}
