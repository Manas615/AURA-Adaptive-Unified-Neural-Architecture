package aura.adaptation

import aura.device.DeviceProfile
import aura.inference.ModelConfig
import aura.inference.OnDeviceHcp

class RuntimeController {
    private var active:ModelConfig?=null
    private var lastSwitchMs=0L
    private val cooldownMs=5000L
    private fun computeFraction(c:ModelConfig)=c.depth.toDouble()*c.width/(12.0*512.0)
    private fun minimumRamFraction(c:ModelConfig)=.035+.265*computeFraction(c)
    private fun thermallyHeavy(c:ModelConfig)=computeFraction(c)>=.35
    fun choose(device:DeviceProfile,candidates:List<ModelConfig>,fixed:String?=null,hcp:OnDeviceHcp?=null,cpuPercent:Double=0.0):Pair<ModelConfig,String>{
        if(fixed!=null)return candidates.first{it.name==fixed}.also{active=it} to "manual fixed test"
        val safe=candidates.filter{c->
            device.ramAvailable.toDouble()/device.ramTotal.coerceAtLeast(1)>=minimumRamFraction(c) &&
                !(device.thermal in listOf("critical","severe") && thermallyHeavy(c)) &&
                !(cpuPercent>=97 && thermallyHeavy(c))
        }.ifEmpty{listOf(candidates.first())}
        var decision:Pair<ModelConfig,String>?=null
        if(hcp!=null) {
            val estimates=safe.mapNotNull{c->runCatching{c to hcp.predict(device,c,cpuPercent)}.getOrNull()?.let{(config,p)->p?.let{config to it}}}
            if(estimates.isNotEmpty()) {
                val feasible=estimates.filter{(_,p)->(p["peak_memory"]==null || p.getValue("peak_memory")<device.ramAvailable*.8f) && (p["prediction_accuracy"]==null || p.getValue("prediction_accuracy")>=0f)}.ifEmpty{estimates.take(1)}
                val latency=feasible.mapNotNull{it.second["inference_latency"]};val minL=latency.minOrNull()?:0f;val maxL=latency.maxOrNull()?:minL
                val energies=feasible.mapNotNull{it.second["energy_per_inference"]};val minE=energies.minOrNull()?:0f;val maxE=energies.maxOrNull()?:minE
                val lowBattery=(device.batteryPercent?:100)<15 && device.charging==false
                val chosen=feasible.minByOrNull{(_,p)->val l=p["inference_latency"]?:maxL;val quality=p["prediction_accuracy"]?:0f;val energy=p["energy_per_inference"]?:maxE;(if(maxL>minL)(l-minL)/(maxL-minL) else 0f)+(if(maxE>minE)(energy-minE)/(maxE-minE) else 0f)*(if(lowBattery).6f else .1f)-quality*.1f}?.first
                if(chosen!=null)decision=chosen to "trained HCP prediction with device safety filter"
            }
        }
        if(decision==null) {
            val fraction=device.ramAvailable.toDouble()/device.ramTotal.coerceAtLeast(1)
            val name=when {
                fraction<.12 || device.thermal=="critical" || cpuPercent>=90 || (device.batteryPercent?:100)<10 && device.charging==false -> "ultra-light"
                fraction<.24 || device.thermal in listOf("warm","severe") || cpuPercent>=80 -> "compact"
                fraction<.40 || cpuPercent>=65 -> "balanced-light"
                (device.batteryPercent?:100)<20 && device.charging==false -> "balanced"
                fraction>.60 && cpuPercent<35 && device.thermal=="nominal" && ((device.batteryPercent?:0)>40 || device.charging==true) -> "performance"
                else -> "high-quality"
            }
            decision=(safe.firstOrNull{it.name==name} ?: safe.last()) to "rule fallback: RAM=${(fraction*100).toInt()}%, CPU=${cpuPercent.toInt()}%, thermal=${device.thermal}, battery=${device.batteryPercent ?: "unavailable"}%"
        }
        val proposed=decision.first;val current=active
        if(current==null){active=proposed;lastSwitchMs=System.currentTimeMillis();return decision}
        if(current.name==proposed.name)return decision
        val ratio=device.ramAvailable.toDouble()/device.ramTotal.coerceAtLeast(1)
        val hardEmergency=ratio<minimumRamFraction(current) || device.thermal in listOf("critical","severe") && thermallyHeavy(current) || cpuPercent>=97 && thermallyHeavy(current)
        val now=System.currentTimeMillis();val cooled=now-lastSwitchMs>=cooldownMs
        val upgrade=proposed.depth*proposed.width>current.depth*current.width
        val recovered=ratio>.45 && cpuPercent<50 && device.thermal=="nominal"
        if(hardEmergency || cooled && (!upgrade || recovered)){active=proposed;lastSwitchMs=now;return decision}
        return current to "stability hold: cooldown/hysteresis; proposed ${proposed.name}"
    }
}
