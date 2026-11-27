class SimulatedMonitor:
    def __init__(self,total=16*1024**3): self.total=total;self.available=total;self.cpu=10;self.battery=.8;self.thermal="nominal";self.charging=True
    def set(self,available=None,cpu=None,battery=None,thermal=None,charging=None):
        if available is not None:self.available=available
        if cpu is not None:self.cpu=cpu
        if battery is not None:self.battery=battery
        if thermal is not None:self.thermal=thermal
        if charging is not None:self.charging=charging
    def sample(self):
        return {"device_id":"simulated","device_family":"SIMULATED","processor":"simulated","cpu_cores":8,"ram_total":self.total,"ram_available":self.available,"cpu_utilization":self.cpu,"memory_pressure":1-self.available/self.total,"gpu_available":False,"npu_available":False,"battery_level":self.battery,"charging_status":self.charging,"thermal_status":self.thermal,"workload_type":"simulated_inference"}
