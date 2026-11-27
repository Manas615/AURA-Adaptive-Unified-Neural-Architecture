class PolicyUpdater:
    def __init__(self,bandit): self.bandit=bandit
    def update(self,configuration,latency_ms,accuracy=None):
        # Reward latency; quality term is omitted when no measured accuracy exists.
        reward=-float(latency_ms)
        if accuracy is not None: reward+=1000*float(accuracy)
        self.bandit.update(configuration["name"],reward)
