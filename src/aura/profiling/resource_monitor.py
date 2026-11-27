"""Point-in-time resource and battery observation."""
import psutil


def sample_resources():
    vm = psutil.virtual_memory()
    battery = psutil.sensors_battery()
    return {
        "cpu_utilization": psutil.cpu_percent(interval=0.1),
        "memory_pressure": vm.percent / 100.0,
        "ram_available": vm.available,
        "battery_level": battery.percent / 100.0 if battery else None,
        "charging_status": battery.power_plugged if battery else None,
        "current_inference_workload": "profile_collection", "background_resource_pressure": vm.percent / 100.0,
    }
