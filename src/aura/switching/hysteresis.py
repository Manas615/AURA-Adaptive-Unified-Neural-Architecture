class Hysteresis:
    def __init__(self,improvement=.1): self.improvement=improvement
    def allow(self,current,candidate,current_cost,candidate_cost,emergency=False):
        if current is None or emergency: return True
        return candidate_cost < current_cost*(1-self.improvement)
