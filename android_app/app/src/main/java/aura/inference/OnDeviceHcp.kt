package aura.inference

import android.content.Context
import aura.device.DeviceProfile
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** ONNX export of the trained Phase 2 MLP plus the exact exported preprocessing metadata. */
class OnDeviceHcp(private val context:Context):AutoCloseable {
    private val env=OrtEnvironment.getEnvironment()
    private val dir=File(context.filesDir,"aura_models").apply{mkdirs()}
    private val session by lazy {
        val model=File(dir,"hcp.onnx");if(!model.exists())context.assets.open("models/hcp.onnx").use{i->model.outputStream().use{i.copyTo(it)}}
        env.createSession(model.absolutePath,ai.onnxruntime.OrtSession.SessionOptions())
    }
    private fun metadata():JSONObject {val file=File(dir,"hcp_features.json");if(!file.exists())context.assets.open("models/hcp_features.json").use{i->file.outputStream().use{i.copyTo(it)}};return JSONObject(file.readText())}
    fun predict(profile:DeviceProfile,config:ModelConfig,cpuPercent:Double,workload:String="inference"):Map<String,Float>? {
        if(!runCatching{context.assets.open("models/hcp.onnx").close();context.assets.open("models/hcp_features.json").close()}.isSuccess)return null
        val meta=metadata();val values=mapOf<String,Any?>("device_family" to "${android.os.Build.MANUFACTURER}:${android.os.Build.HARDWARE}","processor" to profile.processor,"cpu_cores" to profile.cpuCores,"ram_total" to profile.ramTotal,"ram_available" to profile.ramAvailable,"gpu_available" to false,"npu_available" to false,"execution_backend" to "cpu","battery_level" to profile.batteryPercent?.div(100.0),"thermal_status" to profile.thermal,"cpu_utilization" to cpuPercent,"memory_pressure" to 1.0-profile.ramAvailable.toDouble()/profile.ramTotal.coerceAtLeast(1),"workload_type" to "cifar100_inference","model_depth" to config.depth,"model_width" to config.width,"precision" to "fp32")
        val nums=meta.getJSONArray("numeric_columns");val med=meta.getJSONArray("numeric_medians");val indic=meta.getJSONArray("numeric_indicator_indices");val means=meta.getJSONArray("numeric_scale_mean");val scales=meta.getJSONArray("numeric_scale_scale")
        val raw=DoubleArray(nums.length()){i->(values[nums.getString(i)] as? Number)?.toDouble() ?: Double.NaN}
        val missing=indic.toIntArray().map{idx->if(raw[idx].isNaN())1.0 else 0.0}
        val filled=DoubleArray(raw.size){i->if(raw[i].isNaN())med.getDouble(i) else raw[i]}
        val transformed=DoubleArray(filled.size+missing.size);for(i in filled.indices)transformed[i]=filled[i];for(i in missing.indices)transformed[filled.size+i]=missing[i]
        val cats=meta.getJSONArray("categorical_columns");val fills=meta.getJSONArray("categorical_fill");val levels=meta.getJSONArray("categorical_levels")
        val encoded=mutableListOf<Double>()
        for(i in 0 until cats.length()) {val column=cats.getString(i);val value=(values[column]?.toString() ?: fills.getString(i));val options=levels.getJSONArray(i);for(j in 0 until options.length())encoded.add(if(options.getString(j)==value)1.0 else 0.0)}
        val all=transformed.toMutableList().apply{addAll(encoded)}
        val vector=FloatArray(all.size){i->((all[i]-means.getDouble(i))/scales.getDouble(i)).toFloat()}
        val buffer=ByteBuffer.allocateDirect(vector.size*4).order(ByteOrder.nativeOrder()).asFloatBuffer();buffer.put(vector);buffer.flip()
        val tensor=OnnxTensor.createTensor(env,buffer,longArrayOf(1,vector.size.toLong()))
        tensor.use{input->session.run(mapOf("features" to input)).use{result->
            val pred=(result[0].value as Array<FloatArray>)[0];val targets=meta.getJSONArray("targets");val targetMean=meta.getJSONArray("target_mean");val targetScale=meta.getJSONArray("target_scale")
            return (0 until targets.length()).associate{j->targets.getString(j) to (pred[j]*targetScale.getDouble(j)+targetMean.getDouble(j)).toFloat()}
        }}
    }
    override fun close(){if(runCatching{session}.isSuccess)session.close()}
}

private fun org.json.JSONArray.toIntArray()=IntArray(length()){getInt(it)}
