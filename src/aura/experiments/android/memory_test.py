"""Filter real measurement records to memory pressure experiments."""
def select_memory_trials(frame):
    return frame[(frame.measurement_type=="measured") & frame.scenario.astype(str).str.contains("memory",case=False,na=False)].copy()
