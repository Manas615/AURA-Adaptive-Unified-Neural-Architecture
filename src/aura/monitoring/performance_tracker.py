from collections import deque
import threading

class PerformanceTracker:
    def __init__(self,capacity=512): self.events=deque(maxlen=capacity);self.lock=threading.Lock()
    def record(self,event):
        with self.lock: self.events.append(dict(event))
    def snapshot(self):
        with self.lock: return list(self.events)
