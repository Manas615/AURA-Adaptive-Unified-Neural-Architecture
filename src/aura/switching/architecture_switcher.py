class ArchitectureSwitcher:
    def __init__(self,executor): self.executor=executor
    def switch(self,configuration):
        # Executor reads configuration under its per-inference lock. No model mutation.
        self.executor.active=configuration["name"]
