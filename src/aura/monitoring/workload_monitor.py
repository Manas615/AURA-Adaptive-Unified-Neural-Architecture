class WorkloadMonitor:
    def __init__(self): self.in_flight=0
    def begin(self): self.in_flight+=1
    def end(self): self.in_flight=max(0,self.in_flight-1)
    def snapshot(self): return {"workload_type":"inference","in_flight_requests":self.in_flight}
