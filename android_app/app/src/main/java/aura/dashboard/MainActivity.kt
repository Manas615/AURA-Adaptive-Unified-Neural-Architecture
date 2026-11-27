package aura.dashboard

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import aura.adaptation.RuntimeController
import aura.device.DeviceMonitor
import aura.device.DeviceProfile
import aura.device.CpuLoadMonitor
import aura.history.AdaptationEvent
import aura.inference.ModelConfig
import aura.inference.OnnxModelRepository
import aura.inference.OnDeviceHcp
import aura.inference.Prediction
import aura.monitoring.LatencyHistory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray

class MainActivity:ComponentActivity(){
    override fun onCreate(savedInstanceState:Bundle?){super.onCreate(savedInstanceState);setContent { MaterialTheme { AuraDashboard() } }}
}

@Composable private fun AuraDashboard(){
    val context= LocalContext.current;val scope= rememberCoroutineScope()
    val models= remember { OnnxModelRepository(context) };val controller= remember { RuntimeController() };val history= remember { LatencyHistory() }
    val hcp=remember{OnDeviceHcp(context)}
    val cpuMonitor=remember{CpuLoadMonitor()};var cpuPercent by remember{mutableStateOf(0.0)}
    var device by remember { mutableStateOf(DeviceMonitor.read(context)) };var selected by remember { mutableStateOf<ModelConfig?>(null) };var prediction by remember { mutableStateOf<Prediction?>(null) }
    var busy by remember { mutableStateOf(false) };var message by remember { mutableStateOf("Offline inference ready. HCP artifact: unavailable; rule fallback active.") }
    var fixed by remember { mutableStateOf<String?>(null) };var benchmark by remember { mutableStateOf("") };var events by remember { mutableStateOf(listOf<AdaptationEvent>()) }
    var lastInput by remember { mutableStateOf<FloatArray?>(null) }
    var previousState by remember { mutableStateOf<String?>(null) }
    var labels by remember { mutableStateOf<List<String>>(emptyList()) }
    LaunchedEffect(Unit){try{labels=JSONArray(context.assets.open("models/class_names.json").bufferedReader().readText()).let{a->(0 until a.length()).map{a.getString(it)}}}catch(_:Exception){};while(true){device=DeviceMonitor.read(context);cpuPercent=cpuMonitor.samplePercent();delay(2000)}}
    DisposableEffect(models,hcp){onDispose{models.close();hcp.close()}}
    val picker= rememberLauncherForActivityResult(ActivityResultContracts.GetContent()){uri:Uri?->if(uri!=null)scope.launch{busy=true;try{val bitmap=withContext(Dispatchers.IO){context.contentResolver.openInputStream(uri)?.use{BitmapFactory.decodeStream(it)} };if(bitmap!=null){val input=preprocess(bitmap);lastInput=input;val (config,reason)=controller.choose(device,models.configs,fixed,hcp,cpuPercent);val old=selected?.name;val result=withContext(Dispatchers.IO){models.predict(config,input)};history.add(result.latencyMs);prediction=result;selected=config;val state="RAM ${device.ramAvailable/1024/1024} MB, CPU %.1f%%, thermal %s".format(cpuPercent,device.thermal);events=events+AdaptationEvent(old,config.name,reason,result.latencyMs,result.switchingOverheadMs,previousState?:"initial",state);previousState=state;message="Inference completed locally on ONNX Runtime CPU."}else message="Could not read the selected image."}catch(e:Exception){message="Inference error: ${e.message}"}finally{busy=false}}}
    val camera=rememberLauncherForActivityResult(ActivityResultContracts.TakePicturePreview()){bitmap->if(bitmap!=null)scope.launch{busy=true;try{val input=preprocess(bitmap);lastInput=input;val(config,reason)=controller.choose(device,models.configs,fixed,hcp,cpuPercent);val old=selected?.name;val result=withContext(Dispatchers.IO){models.predict(config,input)};history.add(result.latencyMs);prediction=result;selected=config;val state="RAM ${device.ramAvailable/1024/1024} MB, CPU %.1f%%, thermal %s".format(cpuPercent,device.thermal);events=events+AdaptationEvent(old,config.name,reason,result.latencyMs,result.switchingOverheadMs,previousState?:"initial",state);previousState=state;message="Camera inference completed locally."}catch(e:Exception){message="Camera inference error: ${e.message}"}finally{busy=false}}}
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),verticalArrangement=Arrangement.spacedBy(12.dp)){
        Text("AURA Adaptive AI",style=MaterialTheme.typography.headlineMedium)
        Card { Column(Modifier.padding(16.dp),verticalArrangement=Arrangement.spacedBy(4.dp)){Text("Device overview",style=MaterialTheme.typography.titleLarge);Text("${device.model} · ${device.processor}");Text("CPU cores: ${device.cpuCores} · RAM: ${device.ramTotal/1024/1024} MB total, ${device.ramAvailable/1024/1024} MB available");Text("GPU/NPU: ${device.gpu}/${device.npu} · thermal: ${device.thermal}");Text("Battery: ${device.batteryPercent?.let{"$it%"} ?: "unavailable"} · ${device.charging?.let{if(it)"charging" else "on battery"} ?: "charging state unavailable"}")}}
        Card { Column(Modifier.padding(16.dp),verticalArrangement=Arrangement.spacedBy(4.dp)){Text("Adaptive model",style=MaterialTheme.typography.titleLarge);Text("Active: ${selected?.name ?: "not run"} · depth ${selected?.depth ?: "—"} · width ${selected?.width ?: "—"}");Text("Precision: FP32 · backend: ONNX Runtime CPU · early exit: not exported");Text(if(runCatching{context.assets.open("models/hcp.onnx").close();true}.getOrDefault(false))"HCP: trained ONNX model packaged" else "HCP: unavailable; safe rule-based fallback")}}
        Card { Column(Modifier.padding(16.dp),verticalArrangement=Arrangement.spacedBy(4.dp)){Text("Performance",style=MaterialTheme.typography.titleLarge);Text("Last inference: ${prediction?.latencyMs?.let{"%.2f ms".format(it)} ?: "—"} · P50 ${history.percentile(.50)?.let{"%.2f ms".format(it)} ?: "—"} · P95 ${history.percentile(.95)?.let{"%.2f ms".format(it)} ?: "—"}");Text("CPU: %.1f%% · App memory: ${device.appMemoryBytes/1024/1024} MB · energy: unavailable · test accuracy: unavailable".format(cpuPercent))}}
        Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) { Button(enabled=!busy,onClick={picker.launch("image/*")}){Text("Choose image")};Button(enabled=!busy,onClick={camera.launch(null)}){Text("Camera")};Button(enabled=!busy,onClick={fixed=null;picker.launch("image/*")}){Text("Adaptive mode")} }
        Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) { var expanded by remember{mutableStateOf(false)};Box{OutlinedButton(onClick={expanded=true}){Text("Fixed: ${fixed ?: "adaptive"}")};DropdownMenu(expanded,onDismissRequest={expanded=false}){DropdownMenuItem(text={Text("Adaptive")},onClick={fixed=null;expanded=false});models.configs.forEach{c->DropdownMenuItem(text={Text(c.name)},onClick={fixed=c.name;expanded=false})}}};Button(enabled=!busy&&lastInput!=null,onClick={scope.launch{val input=lastInput?:return@launch;busy=true;try{val cases=withContext(Dispatchers.IO){models.configs.map{c->repeat(2){models.predict(c,input)};val times=(0 until 10).map{models.predict(c,input).latencyMs}.sorted();Triple(c,times.average(),times[((times.size-1)*.50).toInt()] to times[((times.size-1)*.95).toInt()])}};benchmark=cases.joinToString("\n"){(c,mean,ps)->"${c.name}: mean %.2f ms, P50 %.2f, P95 %.2f".format(mean,ps.first,ps.second)}}catch(e:Exception){benchmark="Benchmark error: ${e.message}"}finally{busy=false}}}){Text("Benchmark all")}}
        if(busy)LinearProgressIndicator(Modifier.fillMaxWidth())
        Text(message)
        prediction?.let{p->val label=labels.getOrNull(p.classIndex) ?: "class ${p.classIndex}";Text("Prediction: $label (${(p.confidence*100).toInt()}%) · ${p.configuration.name}",style=MaterialTheme.typography.titleMedium)}
        if(benchmark.isNotBlank())Text("Same-image configuration timing\n$benchmark\nAccuracy cannot be computed without a ground-truth label.")
        Text("Adaptation history",style=MaterialTheme.typography.titleLarge)
        events.takeLast(20).reversed().forEach{Text("${it.from ?: "start"} → ${it.to} · ${it.reason} · %.2f ms · switch %.2f ms · before ${it.stateBefore} · after ${it.stateAfter}".format(it.latencyMs,it.switchingOverheadMs))}
    }
}

private fun preprocess(source:Bitmap):FloatArray {
    val bitmap=Bitmap.createScaledBitmap(source,32,32,true);val pixels=IntArray(32*32);bitmap.getPixels(pixels,0,32,0,0,32,32)
    val mean=floatArrayOf(.5071f,.4867f,.4408f);val std=floatArrayOf(.2675f,.2565f,.2761f);val out=FloatArray(3*32*32)
    for(i in pixels.indices){val p=pixels[i];out[i]=(((p shr 16) and 255)/255f-mean[0])/std[0];out[1024+i]=(((p shr 8) and 255)/255f-mean[1])/std[1];out[2048+i]=((p and 255)/255f-mean[2])/std[2]}
    return out
}
