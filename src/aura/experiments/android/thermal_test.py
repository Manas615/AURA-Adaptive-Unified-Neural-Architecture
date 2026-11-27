"""Filter real thermal measurements; simulated rows stay excluded."""
def select_thermal_trials(frame):
    return frame[(frame.measurement_type=="measured") & frame.thermal_status.astype(str).isin(["warm","severe","critical"])].copy()
