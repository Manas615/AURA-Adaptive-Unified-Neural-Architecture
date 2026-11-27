"""Thermal sensors are platform-specific and often unavailable."""
import psutil


def thermal_status():
    try:
        zones = psutil.sensors_temperatures(fahrenheit=False)
        values = [entry.current for group in zones.values() for entry in group if entry.current is not None]
        if not values:
            return {"thermal_status": "unavailable", "device_temperature_c": None}
        peak = max(values)
        status = "critical" if peak >= 85 else "warm" if peak >= 70 else "nominal"
        return {"thermal_status": status, "device_temperature_c": peak}
    except (AttributeError, OSError):
        return {"thermal_status": "unsupported_or_unavailable", "device_temperature_c": None}
