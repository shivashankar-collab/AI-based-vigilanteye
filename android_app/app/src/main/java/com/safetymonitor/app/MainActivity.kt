package com.safetymonitor.app

import android.Manifest
import android.annotation.SuppressLint
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import com.google.android.gms.location.LocationServices
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import kotlin.coroutines.resume

private const val BACKEND_DETECT_URL = "http://10.0.2.2:8000/detect"
private const val NOTIFICATION_CHANNEL_ID = "violence_alerts"
private const val ALERT_COOLDOWN_MS = 10_000L
private const val FRAME_SEND_INTERVAL_MS = 1_200L

data class DetectResult(
    val violenceCount: Int,
    val labels: List<String>,
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        createNotificationChannel()
        setContent {
            MaterialTheme {
                MonitorScreen()
            }
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                NOTIFICATION_CHANNEL_ID,
                "Violence Alerts",
                NotificationManager.IMPORTANCE_HIGH,
            )
            channel.description = "Notification when violence is detected"
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(channel)
        }
    }
}

@Composable
fun MonitorScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()
    val cameraProviderFuture = remember { ProcessCameraProvider.getInstance(context) }
    val previewView = remember { PreviewView(context) }
    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }
    val httpClient = remember { OkHttpClient() }

    var isMonitoring by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("Idle") }
    var requestInFlight by remember { mutableStateOf(false) }
    var lastFrameSentAt by remember { mutableLongStateOf(0L) }
    var lastAlertAt by remember { mutableLongStateOf(0L) }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions(),
        onResult = {},
    )

    LaunchedEffect(Unit) {
        permissionLauncher.launch(
            arrayOf(
                Manifest.permission.CAMERA,
                Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION,
                Manifest.permission.POST_NOTIFICATIONS,
            ),
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0E151D))
            .padding(16.dp),
    ) {
        Text(text = "AI-Based VigilantEye", color = Color.White, style = MaterialTheme.typography.headlineSmall)
        Spacer(modifier = Modifier.height(6.dp))
        Text(text = "Status: $statusText", color = Color(0xFFB8C8D8))
        Spacer(modifier = Modifier.height(12.dp))

        AndroidView(
            factory = { previewView },
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(3f / 4f),
        )

        Spacer(modifier = Modifier.height(14.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(onClick = { isMonitoring = true; statusText = "Monitoring started" }) {
                Text("Start Monitoring")
            }
            Button(onClick = { isMonitoring = false; statusText = "Monitoring stopped" }) {
                Text("Stop Monitoring")
            }
        }
    }

    LaunchedEffect(isMonitoring) {
        val cameraProvider = cameraProviderFuture.get()
        cameraProvider.unbindAll()

        if (!isMonitoring) return@LaunchedEffect

        val preview = Preview.Builder().build().also {
            it.surfaceProvider = previewView.surfaceProvider
        }

        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        analysis.setAnalyzer(analyzerExecutor) { imageProxy ->
            val now = System.currentTimeMillis()
            if (!isMonitoring || requestInFlight || now - lastFrameSentAt < FRAME_SEND_INTERVAL_MS) {
                imageProxy.close()
                return@setAnalyzer
            }

            val jpegBytes = imageProxyToJpegBytes(imageProxy)
            imageProxy.close()
            if (jpegBytes == null) return@setAnalyzer

            requestInFlight = true
            lastFrameSentAt = now

            scope.launch {
                val result = runCatching { detectFrame(httpClient, jpegBytes) }.getOrNull()
                if (result == null) {
                    statusText = "Backend unreachable"
                    requestInFlight = false
                    return@launch
                }

                if (result.violenceCount > 0) {
                    statusText = "Violence detected: ${result.labels.joinToString(", ")}"
                    val canNotify = System.currentTimeMillis() - lastAlertAt > ALERT_COOLDOWN_MS
                    if (canNotify) {
                        lastAlertAt = System.currentTimeMillis()
                        val mapLink = fetchLocationMapLink(context)
                        showViolenceNotification(
                            context = context,
                            labels = result.labels,
                            photoProof = jpegBytes,
                            mapLink = mapLink,
                        )
                    }
                } else {
                    statusText = "Monitoring: no violence"
                }
                requestInFlight = false
            }
        }

        cameraProvider.bindToLifecycle(
            lifecycleOwner,
            CameraSelector.DEFAULT_BACK_CAMERA,
            preview,
            analysis,
        )
    }

    DisposableEffect(Unit) {
        onDispose {
            runCatching { cameraProviderFuture.get().unbindAll() }
            analyzerExecutor.shutdown()
        }
    }
}

private suspend fun detectFrame(client: OkHttpClient, jpegBytes: ByteArray): DetectResult = withContext(Dispatchers.IO) {
    val body = MultipartBody.Builder()
        .setType(MultipartBody.FORM)
        .addFormDataPart(
            "file",
            "frame.jpg",
            jpegBytes.toRequestBody("image/jpeg".toMediaType()),
        )
        .build()

    val request = Request.Builder()
        .url(BACKEND_DETECT_URL)
        .post(body)
        .build()

    client.newCall(request).execute().use { response ->
        if (!response.isSuccessful) error("HTTP ${response.code}")
        val json = JSONObject(response.body?.string().orEmpty())
        val violenceCount = json.optInt("violence_count", 0)
        val labelsArray = json.optJSONArray("labels")
        val labels = mutableListOf<String>()
        if (labelsArray != null) {
            for (i in 0 until labelsArray.length()) labels += labelsArray.optString(i)
        }
        DetectResult(violenceCount = violenceCount, labels = labels)
    }
}

@SuppressLint("MissingPermission")
private suspend fun fetchLocationMapLink(context: Context): String = suspendCancellableCoroutine { cont ->
    val hasFine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
    val hasCoarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
    if (!hasFine && !hasCoarse) {
        cont.resume("Location unavailable")
        return@suspendCancellableCoroutine
    }

    val client = LocationServices.getFusedLocationProviderClient(context)
    client.lastLocation
        .addOnSuccessListener { location ->
            if (location == null) {
                cont.resume("Location unavailable")
            } else {
                val link = "https://maps.google.com/?q=${location.latitude},${location.longitude}"
                cont.resume(link)
            }
        }
        .addOnFailureListener {
            cont.resume("Location unavailable")
        }
}

private fun showViolenceNotification(
    context: Context,
    labels: List<String>,
    photoProof: ByteArray,
    mapLink: String,
) {
    val bitmap = BitmapFactory.decodeByteArray(photoProof, 0, photoProof.size)
    val intent = Intent(Intent.ACTION_VIEW, Uri.parse(if (mapLink.startsWith("http")) mapLink else "https://maps.google.com"))
    val pendingIntent = PendingIntent.getActivity(
        context,
        9001,
        intent,
        PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
    )

    val text = buildString {
        append("Violence detected")
        if (labels.isNotEmpty()) append(": ${labels.joinToString(", ")}")
        append("\nLocation: $mapLink")
    }

    val notification = NotificationCompat.Builder(context, NOTIFICATION_CHANNEL_ID)
        .setSmallIcon(android.R.drawable.ic_dialog_alert)
        .setContentTitle("Violence Alert")
        .setContentText("Tap to open location link")
        .setStyle(
            NotificationCompat.BigPictureStyle()
                .bigPicture(bitmap)
                .setSummaryText(text),
        )
        .setPriority(NotificationCompat.PRIORITY_HIGH)
        .setAutoCancel(true)
        .setContentIntent(pendingIntent)
        .build()

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        if (!granted) return
    }
    NotificationManagerCompat.from(context).notify(System.currentTimeMillis().toInt(), notification)
}

private fun imageProxyToJpegBytes(image: ImageProxy): ByteArray? {
    val nv21 = yuv420ToNv21(image) ?: return null
    val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
    val out = ByteArrayOutputStream()
    yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 82, out)
    return out.toByteArray()
}

private fun yuv420ToNv21(image: ImageProxy): ByteArray? {
    if (image.planes.size < 3) return null

    val yBuffer = image.planes[0].buffer
    val uBuffer = image.planes[1].buffer
    val vBuffer = image.planes[2].buffer

    val ySize = yBuffer.remaining()
    val uSize = uBuffer.remaining()
    val vSize = vBuffer.remaining()

    val nv21 = ByteArray(ySize + uSize + vSize)
    yBuffer.get(nv21, 0, ySize)

    val uBytes = ByteArray(uSize)
    val vBytes = ByteArray(vSize)
    uBuffer.get(uBytes)
    vBuffer.get(vBytes)

    var idx = ySize
    var i = 0
    while (i < vSize && i < uSize) {
        nv21[idx++] = vBytes[i]
        nv21[idx++] = uBytes[i]
        i++
    }
    return nv21
}
