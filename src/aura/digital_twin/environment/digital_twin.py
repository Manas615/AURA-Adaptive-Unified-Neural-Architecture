"""Configurable, explicitly simulated edge-device resource and thermal twin.

This compact first-order model is for controlled policy development. It is not
calibrated to any phone until a profile is fitted from measured traces.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, Iterable, Optional
import math


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    family: str
    cpu_capacity: float  # normalized work units / second
    memory_mb: float
    memory_bandwidth_gbps: float
    accelerator: str
    battery_wh: float
    thermal_resistance_c_per_w: float = 5.0
    thermal_time_constant_s: float = 90.0
    ambient_temperature_c: float = 23.0
    idle_power_w: float = 0.8
    cpu_power_w: float = 4.0
    accelerator_power_w: float = 2.0
    network_available: bool = False

    def __post_init__(self):
        if self.cpu_capacity <= 0 or self.memory_mb <= 0 or self.battery_wh <= 0:
            raise ValueError("capacity, memory and battery must be positive")
        if self.thermal_resistance_c_per_w <= 0 or self.thermal_time_constant_s <= 0:
            raise ValueError("thermal parameters must be positive")


DEVICE_PROFILES = {
    "low_end_android": DeviceProfile("low_end_android", "android_low", 1.0, 2048, 8, "cpu", 10),
    "mid_range_android": DeviceProfile("mid_range_android", "android_mid", 2.5, 6144, 18, "gpu_optional", 18),
    "flagship_android": DeviceProfile("flagship_android", "android_flagship", 6.0, 12288, 35, "npu_optional", 19),
    "tablet": DeviceProfile("tablet", "tablet", 4.0, 8192, 25, "gpu_optional", 28),
    "cpu_laptop": DeviceProfile("cpu_laptop", "laptop_cpu", 12, 16384, 45, "cpu", 55, 3.0, 120, 22, 12, 35, 0),
    "gpu_computer": DeviceProfile("gpu_computer", "computer_gpu", 20, 32768, 250, "gpu", 70, 1.5, 180, 22, 35, 100, 140, True),
    "raspberry_pi": DeviceProfile("raspberry_pi", "edge_pi", 1.8, 2048, 8, "cpu", 0.02, 8.0, 60, 22, 2, 7, 0),
}


@dataclass(frozen=True)
class Workload:
    kind: str = "continuous_inference"
    utilization: float = 0.25
    memory_mb: float = 256
    accelerator_fraction: float = 0.0
    network_mbps: float = 0.0

    def __post_init__(self):
        for name in ("utilization", "accelerator_fraction"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.memory_mb < 0 or self.network_mbps < 0:
            raise ValueError("memory and network use must be nonnegative")


WORKLOADS = {
    "continuous_camera": Workload("continuous_camera", .35, 384),
    "bursty_requests": Workload("bursty_requests", .8, 512),
    "background_cpu": Workload("background_cpu", .55, 128),
    "memory_intensive": Workload("memory_intensive", .2, 1400),
    "cpu_intensive": Workload("cpu_intensive", .9, 256),
}


class SafetyShield:
    """Independent hard-limit filter for candidate architecture costs."""
    def __init__(self, min_ram_mb=64.0, max_temperature_c=65.0,
                 min_battery_fraction=.02, max_memory_fraction=.9):
        self.min_ram_mb = min_ram_mb
        self.max_temperature_c = max_temperature_c
        self.min_battery_fraction = min_battery_fraction
        self.max_memory_fraction = max_memory_fraction

    def allows(self, twin, workload, architecture_cost, duration_s=1.0):
        w = WORKLOADS[workload] if isinstance(workload, str) else workload
        p = twin.profile
        used = w.memory_mb * architecture_cost
        cpu = min(1.0, w.utilization * architecture_cost)
        power = p.idle_power_w + p.cpu_power_w * cpu
        target = p.ambient_temperature_c + power * p.thermal_resistance_c_per_w
        alpha = 1 - math.exp(-duration_s / p.thermal_time_constant_s)
        projected_temp = twin.temperature_c + (target - twin.temperature_c) * alpha
        projected_battery = max(0.0, twin.battery_wh - power * duration_s / 3600) / p.battery_wh
        return (p.memory_mb - used >= self.min_ram_mb
                and used / p.memory_mb <= self.max_memory_fraction
                and projected_temp < self.max_temperature_c
                and projected_battery > self.min_battery_fraction)


class HardwareDigitalTwin:
    """Deterministic time-step twin with first-order thermal/power dynamics."""
    measurement_type = "simulated"

    def __init__(self, profile: DeviceProfile | str, seed: int = 17,
                 initial_temperature_c: Optional[float] = None,
                 initial_battery_fraction: float = 1.0):
        self.profile = DEVICE_PROFILES[profile] if isinstance(profile, str) else profile
        if not 0 <= initial_battery_fraction <= 1:
            raise ValueError("initial_battery_fraction must be in [0, 1]")
        self.seed = seed
        self.reset(initial_temperature_c, initial_battery_fraction)

    def reset(self, temperature_c=None, battery_fraction=1.0):
        self.time_s = 0.0
        self.temperature_c = float(temperature_c if temperature_c is not None else self.profile.ambient_temperature_c)
        self.battery_wh = self.profile.battery_wh * battery_fraction
        self.memory_pressure = 0.0
        return self.observe()

    def step(self, workload: Workload | str, duration_s: float = 1.0,
             architecture_cost: float = 1.0, interference: float = 0.0,
             memory_interference_mb: float = 0.0):
        if duration_s <= 0 or architecture_cost <= 0:
            raise ValueError("duration and architecture_cost must be positive")
        if not 0 <= interference <= 1:
            raise ValueError("interference must be in [0, 1]")
        w = WORKLOADS[workload] if isinstance(workload, str) else workload
        p = self.profile
        cpu = min(1.0, w.utilization * architecture_cost + interference)
        used_memory = w.memory_mb * architecture_cost + memory_interference_mb
        self.memory_pressure = min(1.0, used_memory / p.memory_mb)
        accel = min(w.accelerator_fraction, 1.0 if p.accelerator not in ("cpu", "gpu_optional", "npu_optional") else 0.0)
        # Architecture cost increases service time; contention reduces effective CPU capacity.
        effective = max(.05, p.cpu_capacity * (1.0 - interference))
        latency_ms = 1000.0 * architecture_cost * (1.0 + w.utilization) / effective
        power_w = p.idle_power_w + p.cpu_power_w * cpu + p.accelerator_power_w * accel
        if w.network_mbps and p.network_available:
            power_w += .02 * w.network_mbps
        # Lumped RC thermal response: T approaches ambient + P*R exponentially.
        target = p.ambient_temperature_c + power_w * p.thermal_resistance_c_per_w
        alpha = 1.0 - math.exp(-duration_s / p.thermal_time_constant_s)
        self.temperature_c += (target - self.temperature_c) * alpha
        energy_wh = power_w * duration_s / 3600.0
        self.battery_wh = max(0.0, self.battery_wh - energy_wh)
        self.time_s += duration_s
        result = self.observe()
        result.update({"cpu_utilization": cpu, "memory_used_mb": used_memory,
                       "inference_latency_ms": latency_ms, "power_w": power_w,
                       "energy_wh": energy_wh, "workload": w.kind,
                       "architecture_cost": architecture_cost})
        return result

    def observe(self) -> Dict[str, object]:
        p = self.profile
        return {"measurement_type": self.measurement_type, "time_s": self.time_s,
                "device_id": p.name, "device_family": p.family,
                "cpu_capacity": p.cpu_capacity, "memory_total_mb": p.memory_mb,
                "ram_available_mb": max(0.0, p.memory_mb * (1 - self.memory_pressure)),
                "memory_pressure": self.memory_pressure,
                "temperature_c": self.temperature_c,
                "thermal_status": "critical" if self.temperature_c >= 60 else "severe" if self.temperature_c >= 50 else "warm" if self.temperature_c >= 40 else "nominal",
                "battery_level": self.battery_wh / p.battery_wh,
                "battery_remaining_wh": self.battery_wh,
                "accelerator": p.accelerator, "network_available": p.network_available}

    def profile_record(self):
        return {**asdict(self.profile), "measurement_type": self.measurement_type,
                "calibrated": False, "seed": self.seed}


def generate_trace(profile="mid_range_android", workload="continuous_camera",
                   steps=120, interval_s=1.0, seed=17):
    """Generate explicitly simulated workload rows for reproducible policy tests."""
    twin = HardwareDigitalTwin(profile, seed=seed)
    rows = []
    for _ in range(steps):
        rows.append(twin.step(workload, duration_s=interval_s))
    return rows


try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # The deterministic twin remains usable without optional RL packages.
    gym = None


if gym is not None:
    class AURATwinEnv(gym.Env):
        """Gymnasium wrapper; actions choose one of three compute-cost levels."""
        metadata = {"render_modes": []}

        def __init__(self, profile="mid_range_android", workload="continuous_camera", max_steps=300):
            super().__init__()
            self.profile_name, self.workload_name, self.max_steps = profile, workload, max_steps
            self.action_space = spaces.Discrete(3)
            self.observation_space = spaces.Box(low=0, high=1, shape=(5,), dtype=float)
            self.costs = (0.5, 1.0, 1.8)
            self.safety_shield = SafetyShield()
            self.twin = HardwareDigitalTwin(profile)
            self.steps = 0

        def _obs(self):
            o = self.twin.observe(); p = self.twin.profile
            return [min(1, o["ram_available_mb"] / p.memory_mb),
                    o["battery_level"], min(1, o["temperature_c"] / 80),
                    self.twin.memory_pressure, min(1, self.steps / self.max_steps)]

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.twin = HardwareDigitalTwin(self.profile_name, seed=17 if seed is None else seed)
            self.steps = 0
            return self._obs(), {"measurement_type": "simulated"}

        def step(self, action):
            requested_action = int(action)
            # The policy cannot bypass resource/thermal/battery hard limits.
            allowed = [i for i, candidate in enumerate(self.costs)
                       if self.safety_shield.allows(self.twin, self.workload_name, candidate)]
            if not allowed:
                allowed = [0]
            action = min(allowed, key=lambda i: (abs(i - requested_action), i))
            cost = self.costs[action]
            out = self.twin.step(self.workload_name, architecture_cost=cost)
            self.steps += 1
            unsafe = (out["ram_available_mb"] < 64 or out["temperature_c"] >= 65 or out["battery_level"] <= .02)
            reward = -(out["inference_latency_ms"] / 1000 + out["power_w"] / 20 + max(0, out["temperature_c"] - 45) / 10)
            if unsafe:
                reward -= 100
            terminated = bool(unsafe)
            truncated = self.steps >= self.max_steps
            return self._obs(), float(reward), terminated, truncated, {
                **out, "safety_violation": unsafe, "requested_action": requested_action,
                "executed_action": action, "action_rejected_by_safety_shield": action != requested_action}
else:
    AURATwinEnv = None


def run_simpy(profile, workload, duration_s=60, interval_s=1.0, seed=17):
    """Run the same twin on a SimPy clock; raises a clear optional-dependency error."""
    try:
        import simpy
    except ImportError as exc:
        raise RuntimeError("Install the research extra to use SimPy") from exc
    env = simpy.Environment()
    twin = HardwareDigitalTwin(profile, seed=seed)
    rows = []

    def sample():
        while env.now < duration_s:
            rows.append(twin.step(workload, duration_s=min(interval_s, duration_s - env.now)))
            yield env.timeout(min(interval_s, duration_s - env.now))

    env.process(sample())
    env.run(until=duration_s + 1e-9)
    return rows

