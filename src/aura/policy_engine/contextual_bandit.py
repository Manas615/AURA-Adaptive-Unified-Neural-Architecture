"""Safe epsilon-greedy contextual bandit; unsafe arms are filtered before choice."""
import random

class ContextualBandit:
    def __init__(self,epsilon=.05,seed=17): self.epsilon=epsilon;self.rng=random.Random(seed);self.values={};self.counts={}
    def choose(self,candidates,context,hard_safe):
        safe=[c for c in candidates if hard_safe(c)]
        if not safe: return None
        if self.rng.random()<self.epsilon: return self.rng.choice(safe)
        def q(c):
            key=c["name"];base=self.values.get(key,0.0);load=float(context.get("cpu_utilization",0))/100
            return base-load*(c["depth"]*c["width"])/(12*512)
        return max(safe,key=q)
    def update(self,name,reward):
        n=self.counts.get(name,0)+1;self.counts[name]=n;self.values[name]=self.values.get(name,0)+(reward-self.values.get(name,0))/n
