import time

class CooldownManager:
    def __init__(self,seconds=5): self.seconds=seconds;self.last_switch=0.0
    def allowed(self,emergency=False): return emergency or time.monotonic()-self.last_switch>=self.seconds
    def switched(self): self.last_switch=time.monotonic()
