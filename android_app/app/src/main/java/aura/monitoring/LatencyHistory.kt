package aura.monitoring

import java.util.ArrayDeque

class LatencyHistory(private val limit:Int=512) {
    private val values=ArrayDeque<Double>()
    @Synchronized fun add(value:Double){values.addLast(value);while(values.size>limit)values.removeFirst()}
    @Synchronized fun percentile(p:Double):Double? { if(values.isEmpty())return null;val s=values.sorted();return s[((s.size-1)*p).toInt()] }
    @Synchronized fun mean():Double?=if(values.isEmpty())null else values.average()
}
