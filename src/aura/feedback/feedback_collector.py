import json
from pathlib import Path
import threading

class FeedbackCollector:
    def __init__(self,path="results/runtime/feedback.jsonl"):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.lock=threading.Lock()
    def record(self,event):
        with self.lock:
            with self.path.open("a",encoding="utf-8") as f:f.write(json.dumps(event,default=str)+"\n")
