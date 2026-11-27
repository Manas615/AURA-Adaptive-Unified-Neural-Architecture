class RulePolicy:
    def choose(self,candidates,context):
        free=context.get("ram_available",0); total=context.get("ram_total",1);cpu=context.get("cpu_utilization",0);thermal=context.get("thermal_status")
        battery=context.get("battery_level")
        charging=context.get("charging_status")
        fraction=free/max(total,1)
        if fraction<.12 or thermal in ("critical","hot") or cpu>=90 or (battery is not None and battery<.10 and charging is False): target="ultra-light"
        elif fraction<.24 or thermal in ("warm","severe") or cpu>=80: target="compact"
        elif fraction<.40 or cpu>=65: target="balanced-light"
        elif battery is not None and battery<.20 and charging is False: target="balanced"
        else: target="performance"
        return next((c for c in candidates if c["name"]==target),candidates[0])
