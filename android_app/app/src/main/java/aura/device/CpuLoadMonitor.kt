package aura.device

import java.io.File

class CpuLoadMonitor {
    private var previousTotal=0L;private var previousIdle=0L
    @Synchronized fun samplePercent():Double {
        return try {
            val fields=File("/proc/stat").useLines{lines->lines.first().trim().split(Regex("\\s+")).drop(1).map{it.toLong()}}
            val idle=fields[3]+(fields.getOrNull(4)?:0L);val total=fields.sum()
            val dt=total-previousTotal;val di=idle-previousIdle;previousTotal=total;previousIdle=idle
            if(dt<=0)0.0 else ((dt-di).toDouble()/dt*100).coerceIn(0.0,100.0)
        } catch(_:Exception){0.0}
    }
}
