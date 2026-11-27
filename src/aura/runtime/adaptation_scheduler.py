"""Low-rate optional monitor thread; decisions apply at the next request boundary."""
import threading
import time
from collections import deque

class AdaptationScheduler:
    def __init__(self,controller,interval_seconds=2,history_capacity=4096,observer=None): self.controller=controller;self.interval=interval_seconds;self.stop_event=threading.Event();self.thread=None;self.latest=None;self.history=deque(maxlen=history_capacity);self.observer=observer
    def start(self):
        if self.thread and self.thread.is_alive():return
        self.stop_event.clear();self.thread=threading.Thread(target=self._run,name="aura-monitor",daemon=True);self.thread.start()
    def _run(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.latest={**self.controller.monitor.sample(),"measurement_timestamp":time.time(),"measurement_type":"measured","sampling_interval_seconds":self.interval}
                self.history.append(self.latest)
                if self.observer:self.observer(dict(self.latest))
            except Exception:
                # Unsupported sensor readings do not terminate the monitor thread.
                continue
    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=max(1,self.interval+1))
