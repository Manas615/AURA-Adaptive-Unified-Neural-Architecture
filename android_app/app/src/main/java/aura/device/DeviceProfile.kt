package aura.device

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager

data class DeviceProfile(val model:String,val processor:String,val cpuCores:Int,val ramTotal:Long,val ramAvailable:Long,
    val appMemoryBytes:Long,val batteryPercent:Int?,val charging:Boolean?,val thermal:String,val gpu:String="unsupported",val npu:String="unsupported")

object DeviceMonitor {
    @Suppress("DEPRECATION")
    fun read(context:Context):DeviceProfile {
        val activity=context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memory=ActivityManager.MemoryInfo();activity.getMemoryInfo(memory)
        val intent=context.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level=intent?.getIntExtra(BatteryManager.EXTRA_LEVEL,-1) ?: -1
        val scale=intent?.getIntExtra(BatteryManager.EXTRA_SCALE,-1) ?: -1
        val battery=if(level>=0&&scale>0) level*100/scale else null
        val plugged=intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED,0) ?: 0
        val power=context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermal=if(Build.VERSION.SDK_INT>=29) when(power.currentThermalStatus){
            PowerManager.THERMAL_STATUS_NONE,PowerManager.THERMAL_STATUS_LIGHT->"nominal"
            PowerManager.THERMAL_STATUS_MODERATE->"warm"
            PowerManager.THERMAL_STATUS_SEVERE->"severe"
            PowerManager.THERMAL_STATUS_CRITICAL,PowerManager.THERMAL_STATUS_EMERGENCY,PowerManager.THERMAL_STATUS_SHUTDOWN->"critical"
            else->"unavailable"
        } else "unsupported"
        val processor=if(Build.VERSION.SDK_INT>=31) Build.SOC_MODEL else Build.HARDWARE
        return DeviceProfile("${Build.MANUFACTURER} ${Build.MODEL}",processor,Runtime.getRuntime().availableProcessors(),memory.totalMem,memory.availMem,Debug.getPss().toLong()*1024,battery,if(intent==null)null else plugged!=0,thermal)
    }
}
