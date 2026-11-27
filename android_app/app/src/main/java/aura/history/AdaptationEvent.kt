package aura.history

data class AdaptationEvent(val from:String?,val to:String,val reason:String,val latencyMs:Double,val switchingOverheadMs:Double,val stateBefore:String,val stateAfter:String,val timestampMs:Long=System.currentTimeMillis())
