"""Shared supernetwork means no per-configuration checkpoint cache is needed."""
class ModelCache:
    def __init__(self,model): self.model=model
    def get(self,configuration): return self.model
