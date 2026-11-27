from .memory_pressure import SimulatedMonitor

def scenario_sequence():
    m=SimulatedMonitor()
    return [("stable",m),("low_memory",lambda:m.set(available=int(m.total*.06))),("high_cpu",lambda:m.set(available=int(m.total*.7),cpu=92)),("low_battery",lambda:m.set(cpu=10,battery=.08,charging=False)),("thermal_stress",lambda:m.set(thermal="critical")),("recovered",lambda:m.set(available=int(m.total*.8),cpu=10,battery=.7,charging=True,thermal="nominal"))]
