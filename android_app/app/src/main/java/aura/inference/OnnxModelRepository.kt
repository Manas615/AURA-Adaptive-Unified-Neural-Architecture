package aura.inference

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.LinkedHashMap
import org.json.JSONObject

data class ModelConfig(val name:String,val depth:Int,val width:Int,val file:String)
data class Prediction(val classIndex:Int,val confidence:Float,val latencyMs:Double,val configuration:ModelConfig,val switchingOverheadMs:Double)

class OnnxModelRepository(context:Context) : AutoCloseable {
    private val env=OrtEnvironment.getEnvironment()
    // Keep one loaded graph to bound memory on low-end phones; this is an LRU cache of capacity 1.
    private val sessions=LinkedHashMap<String,OrtSession>(1,0.75f,true)
    private val root=File(context.filesDir,"aura_models").apply{mkdirs()}
    // Keep Android's candidate list synchronized with the exported Python catalog.
    val configs:List<ModelConfig> by lazy { loadConfigs() }
    private fun loadConfigs():List<ModelConfig> {
        val manifest=context.assets.open("models/models.json").bufferedReader().use{it.readText()}
        val entries=JSONObject(manifest).getJSONObject("configurations")
        val names=entries.keys();val result=mutableListOf<ModelConfig>()
        while(names.hasNext()) {
            val name=names.next();val item=entries.getJSONObject(name)
            result+=ModelConfig(name,item.getInt("depth"),item.getInt("width"),item.getString("file"))
        }
        return result.sortedBy{it.depth*it.width}
    }
    @Synchronized private fun session(config:ModelConfig):OrtSession {
        sessions[config.name]?.let{return it}
        sessions.values.forEach{it.close()};sessions.clear()
        val target=File(root,config.file)
        if(!target.exists()) context.assets.open("models/${config.file}").use{input->target.outputStream().use{input.copyTo(it)}}
        return env.createSession(target.absolutePath,OrtSession.SessionOptions()).also{sessions[config.name]=it}
    }
    @Synchronized fun predict(config:ModelConfig,nchw:FloatArray):Prediction {
        require(nchw.size==3*32*32)
        val switchStarted=System.nanoTime();val model=session(config);val switchingMs=(System.nanoTime()-switchStarted)/1e6;val started=System.nanoTime()
        val buffer=ByteBuffer.allocateDirect(nchw.size*4).order(ByteOrder.nativeOrder()).asFloatBuffer();buffer.put(nchw);buffer.flip()
        val tensor=OnnxTensor.createTensor(env,buffer,longArrayOf(1,3,32,32))
        tensor.use { input->model.run(mapOf("images" to input)).use{result->
            val logits=(result[0].value as Array<FloatArray>)[0]
            val max=logits.maxOrNull() ?: 0f;val exp=logits.map{kotlin.math.exp((it-max).toDouble())};val sum=exp.sum()
            val index=logits.indices.maxByOrNull{logits[it]} ?: 0
            return Prediction(index,(exp[index]/sum).toFloat(),(System.nanoTime()-started)/1e6,config,switchingMs)
        }}
    }
    override fun close(){sessions.values.forEach{it.close()};sessions.clear();env.close()}
}
