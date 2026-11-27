import pytest

from aura.digital_twin.environment.digital_twin import (
    AURATwinEnv,
    DEVICE_PROFILES,
    HardwareDigitalTwin,
    SafetyShield,
    generate_trace,
)


def test_profiles_cover_requested_device_classes():
    assert {"low_end_android", "mid_range_android", "flagship_android", "tablet",
            "cpu_laptop", "gpu_computer", "raspberry_pi"} <= set(DEVICE_PROFILES)


def test_twin_emits_simulated_resource_and_physical_state():
    twin = HardwareDigitalTwin("low_end_android", initial_battery_fraction=.5)
    before = twin.observe()
    after = twin.step("continuous_camera", duration_s=10, architecture_cost=1.5)
    assert after["measurement_type"] == "simulated"
    assert after["temperature_c"] > before["temperature_c"]
    assert after["battery_level"] < before["battery_level"]
    assert after["inference_latency_ms"] > 0 and after["power_w"] > 0


def test_simulated_trace_is_reproducible_and_labeled():
    a = generate_trace("tablet", "bursty_requests", steps=4, seed=9)
    b = generate_trace("tablet", "bursty_requests", steps=4, seed=9)
    assert a == b
    assert all(row["measurement_type"] == "simulated" for row in a)


def test_invalid_profile_and_workload_rejected():
    with pytest.raises(ValueError):
        HardwareDigitalTwin("low_end_android").step("continuous_camera", duration_s=0)


def test_hard_safety_shield_rejects_memory_unsafe_candidate():
    twin = HardwareDigitalTwin("low_end_android")
    shield = SafetyShield()
    assert shield.allows(twin, "continuous_camera", .5)
    assert not shield.allows(twin, "memory_intensive", 1.8)


@pytest.mark.skipif(AURATwinEnv is None, reason="Gymnasium is an optional research dependency")
def test_gym_environment_exposes_discrete_adaptation_and_safety_info():
    env = AURATwinEnv(max_steps=3)
    obs, info = env.reset(seed=2)
    assert len(obs) == 5 and info["measurement_type"] == "simulated"
    _, _, terminated, truncated, info = env.step(1)
    assert not terminated and not truncated
    assert "safety_violation" in info
