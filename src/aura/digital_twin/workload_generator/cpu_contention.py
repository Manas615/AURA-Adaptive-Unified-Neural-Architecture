"""CPU contention scenarios should use SimulatedMonitor.cpu; no busy loop needed."""
from .memory_pressure import SimulatedMonitor

def high_cpu(monitor=None,percent=92):
    monitor=monitor or SimulatedMonitor();monitor.set(cpu=percent);return monitor
