package com.example.cameraesp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Paint
import android.graphics.RectF
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.cameraesp.data.EspRepository
import com.example.cameraesp.model.DetectedFaceHud
import com.example.cameraesp.model.DetectedItemHud
import com.example.cameraesp.model.EspFrameResult
import com.example.cameraesp.vision.EspAnalyzer
import java.util.concurrent.Executors

private enum class EspFilterMode { ALL, FACES, ITEMS }

private sealed class SaveTarget {
    data class FaceTarget(val face: DetectedFaceHud) : SaveTarget()
    data class ItemTarget(val item: DetectedItemHud) : SaveTarget()
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                CameraEspScreen()
            }
        }
    }
}

@Composable
private fun CameraEspScreen() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val repository = remember { EspRepository(context) }
    val analyzerExecutor = remember { Executors.newSingleThreadExecutor() }

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasPermission = granted }

    LaunchedEffect(Unit) {
        if (!hasPermission) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    if (!hasPermission) {
        Box(
            modifier = Modifier.fillMaxSize().background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("Camera permission is required for ESP HUD", color = Color.White)
                Spacer(Modifier.height(12.dp))
                Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                    Text("Grant Camera Permission")
                }
            }
        }
        return
    }

    var isFrontCamera by remember { mutableStateOf(false) }
    var showSnaplines by remember { mutableStateOf(true) }
    var filterMode by remember { mutableStateOf(EspFilterMode.ALL) }
    var frameResult by remember { mutableStateOf<EspFrameResult?>(null) }

    var pendingSave by remember { mutableStateOf<SaveTarget?>(null) }
    var showVaultDialog by remember { mutableStateOf(false) }
    var vaultRefreshTick by remember { mutableIntStateOf(0) }

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    DisposableEffect(isFrontCamera) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        val listener = Runnable {
            val provider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().apply {
                surfaceProvider = previewView.surfaceProvider
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .apply {
                    setAnalyzer(analyzerExecutor, EspAnalyzer(repository) { result ->
                        frameResult = result
                    })
                }

            val selector = if (isFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            provider.unbindAll()
            provider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
        }
        cameraProviderFuture.addListener(listener, ContextCompat.getMainExecutor(context))

        onDispose {
            runCatching { cameraProviderFuture.get().unbindAll() }
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize()
        )

        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(isFrontCamera, filterMode) {
                    detectTapGestures { tap ->
                        val res = frameResult ?: return@detectTapGestures
                        val viewW = size.width.toFloat()
                        val viewH = size.height.toFloat()

                        if (filterMode != EspFilterMode.ITEMS) {
                            for (face in res.faces) {
                                val r = mapBoxToView(face.normBox, res.imageWidth, res.imageHeight, viewW, viewH, isFrontCamera)
                                val hit = RectF(r.left - 24f, r.top - 24f, r.right + 24f, r.bottom + 24f)
                                if (hit.contains(tap.x, tap.y)) {
                                    pendingSave = SaveTarget.FaceTarget(face)
                                    return@detectTapGestures
                                }
                            }
                        }
                        if (filterMode != EspFilterMode.FACES) {
                            for (item in res.items) {
                                val r = mapBoxToView(item.normBox, res.imageWidth, res.imageHeight, viewW, viewH, isFrontCamera)
                                val hit = RectF(r.left - 24f, r.top - 24f, r.right + 24f, r.bottom + 24f)
                                if (hit.contains(tap.x, tap.y)) {
                                    pendingSave = SaveTarget.ItemTarget(item)
                                    return@detectTapGestures
                                }
                            }
                        }
                    }
                }
        ) {
            val res = frameResult ?: return@Canvas
            val viewW = size.width
            val viewH = size.height
            val origin = Offset(viewW / 2f, viewH)

            if (filterMode != EspFilterMode.FACES) {
                for (item in res.items) {
                    val box = mapBoxToView(item.normBox, res.imageWidth, res.imageHeight, viewW, viewH, isFrontCamera)
                    val isSaved = item.customName != null
                    val color = if (isSaved) Color(0xFF00FF88) else Color(0xFF00E5FF)
                    val title = if (isSaved) {
                        "[SAVED] ${item.customName}"
                    } else {
                        "${item.rawLabel.uppercase()} ${(item.confidence * 100).toInt()}%"
                    }
                    drawEspBox(box, color, title, item.notes, showSnaplines, origin)
                }
            }

            if (filterMode != EspFilterMode.ITEMS) {
                for (face in res.faces) {
                    val box = mapBoxToView(face.normBox, res.imageWidth, res.imageHeight, viewW, viewH, isFrontCamera)
                    val isKnown = face.matchedName != null
                    val color = if (isKnown) Color(0xFFFFD600) else Color(0xFFFF3D71)
                    val mood = if ((face.smilingProb ?: 0f) > 0.65f) "SMILING" else "FACE"
                    val title = if (isKnown) {
                        "${face.matchedName} (${(face.matchScore * 100).toInt()}%)"
                    } else {
                        "UNKNOWN $mood • TAP TO SAVE"
                    }
                    drawEspBox(box, color, title, face.notes, showSnaplines, origin)
                }
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 36.dp, start = 12.dp, end = 12.dp)
                .background(Color(0x990A0E14))
                .padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val fCount = frameResult?.faces?.size ?: 0
            val iCount = frameResult?.items?.size ?: 0
            Text(
                text = "ESP HUD • FACES: $fCount | ITEMS: $iCount",
                color = Color(0xFF00FF88),
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = "Tap any box to save",
                color = Color(0xFFCCCCCC),
                fontSize = 12.sp
            )
        }

        Row(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(bottom = 24.dp, start = 10.dp, end = 10.dp)
                .background(Color(0xAA0A0E14))
                .padding(8.dp),
            horizontalArrangement = Arrangement.SpaceEvenly
        ) {
            Button(onClick = { isFrontCamera = !isFrontCamera }) {
                Text(if (isFrontCamera) "Back Cam" else "Front Cam", fontSize = 12.sp)
            }
            Button(onClick = {
                filterMode = when (filterMode) {
                    EspFilterMode.ALL -> EspFilterMode.FACES
                    EspFilterMode.FACES -> EspFilterMode.ITEMS
                    EspFilterMode.ITEMS -> EspFilterMode.ALL
                }
            }) {
                Text("Mode: ${filterMode.name}", fontSize = 12.sp)
            }
            Button(onClick = { showSnaplines = !showSnaplines }) {
                Text(if (showSnaplines) "Lines: ON" else "Lines: OFF", fontSize = 12.sp)
            }
            Button(onClick = { showVaultDialog = true }) {
                Text("Vault", fontSize = 12.sp)
            }
        }
    }

    pendingSave?.let { target ->
        SaveEntityDialog(
            target = target,
            onDismiss = { pendingSave = null },
            onSave = { name, notes ->
                when (target) {
                    is SaveTarget.FaceTarget -> repository.saveFace(name, notes, target.face.embedding)
                    is SaveTarget.ItemTarget -> repository.saveItem(target.item.rawLabel, name, notes, target.item.signature)
                }
                vaultRefreshTick++
                pendingSave = null
            }
        )
    }

    if (showVaultDialog) {
        VaultDialog(
            repository = repository,
            refreshTick = vaultRefreshTick,
            onMutate = { vaultRefreshTick++ },
            onDismiss = { showVaultDialog = false }
        )
    }
}

@Composable
private fun SaveEntityDialog(
    target: SaveTarget,
    onDismiss: () -> Unit,
    onSave: (name: String, notes: String) -> Unit
) {
    val defaultName = when (target) {
        is SaveTarget.FaceTarget -> target.face.matchedName ?: ""
        is SaveTarget.ItemTarget -> target.item.customName ?: target.item.rawLabel
    }
    var name by remember { mutableStateOf(defaultName) }
    var notes by remember { mutableStateOf("") }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(if (target is SaveTarget.FaceTarget) "Save Face Profile" else "Save Item Tag")
        },
        text = {
            Column {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Name") },
                    singleLine = true
                )
                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    value = notes,
                    onValueChange = { notes = it },
                    label = { Text("Notes (optional)") }
                )
            }
        },
        confirmButton = {
            Button(
                enabled = name.isNotBlank(),
                onClick = { onSave(name, notes) }
            ) {
                Text("Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@Composable
private fun VaultDialog(
    repository: EspRepository,
    refreshTick: Int,
    onMutate: () -> Unit,
    onDismiss: () -> Unit
) {
    val faces = remember(refreshTick) { repository.getAllFaces() }
    val items = remember(refreshTick) { repository.getAllItems() }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Saved Vault (${faces.size} Faces, ${items.size} Items)") },
        text = {
            LazyColumn(modifier = Modifier.heightIn(max = 360.dp)) {
                item {
                    Text("Saved Faces", fontWeight = FontWeight.Bold, color = Color(0xFFFFD600))
                }
                if (faces.isEmpty()) {
                    item { Text("No faces saved yet.", fontSize = 12.sp, color = Color.Gray) }
                } else {
                    items(faces, key = { it.id }) { face ->
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(face.name, fontWeight = FontWeight.SemiBold)
                                if (face.notes.isNotEmpty()) {
                                    Text(face.notes, fontSize = 11.sp, color = Color.Gray)
                                }
                            }
                            TextButton(onClick = {
                                repository.deleteFace(face.id)
                                onMutate()
                            }) { Text("Delete", color = Color(0xFFFF5252)) }
                        }
                    }
                }

                item {
                    Spacer(Modifier.height(10.dp))
                    Text("Saved Items", fontWeight = FontWeight.Bold, color = Color(0xFF00FF88))
                }
                if (items.isEmpty()) {
                    item { Text("No items saved yet.", fontSize = 12.sp, color = Color.Gray) }
                } else {
                    items(items, key = { it.id }) { item ->
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("${item.customName} (${item.rawLabel})", fontWeight = FontWeight.SemiBold)
                                if (item.notes.isNotEmpty()) {
                                    Text(item.notes, fontSize = 11.sp, color = Color.Gray)
                                }
                            }
                            TextButton(onClick = {
                                repository.deleteItem(item.id)
                                onMutate()
                            }) { Text("Delete", color = Color(0xFFFF5252)) }
                        }
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("Close") }
        }
    )
}

private fun mapBoxToView(
    normBox: RectF,
    imgW: Int,
    imgH: Int,
    viewW: Float,
    viewH: Float,
    mirrorX: Boolean
): RectF {
    val scale = maxOf(viewW / imgW.toFloat(), viewH / imgH.toFloat())
    val offsetX = (viewW - imgW * scale) / 2f
    val offsetY = (viewH - imgH * scale) / 2f

    val rawLeft = normBox.left * imgW * scale + offsetX
    val rawRight = normBox.right * imgW * scale + offsetX
    val top = normBox.top * imgH * scale + offsetY
    val bottom = normBox.bottom * imgH * scale + offsetY

    return if (mirrorX) {
        RectF(viewW - rawRight, top, viewW - rawLeft, bottom)
    } else {
        RectF(rawLeft, top, rawRight, bottom)
    }
}

private fun DrawScope.drawEspBox(
    box: RectF,
    color: Color,
    title: String,
    notes: String?,
    showSnapline: Boolean,
    snapOrigin: Offset
) {
    val stroke = 5f
    val cornerLen = minOf(box.width(), box.height()) * 0.25f

    drawLine(color, Offset(box.left, box.top), Offset(box.left + cornerLen, box.top), stroke)
    drawLine(color, Offset(box.left, box.top), Offset(box.left, box.top + cornerLen), stroke)

    drawLine(color, Offset(box.right, box.top), Offset(box.right - cornerLen, box.top), stroke)
    drawLine(color, Offset(box.right, box.top), Offset(box.right, box.top + cornerLen), stroke)

    drawLine(color, Offset(box.left, box.bottom), Offset(box.left + cornerLen, box.bottom), stroke)
    drawLine(color, Offset(box.left, box.bottom), Offset(box.left, box.bottom - cornerLen), stroke)

    drawLine(color, Offset(box.right, box.bottom), Offset(box.right - cornerLen, box.bottom), stroke)
    drawLine(color, Offset(box.right, box.bottom), Offset(box.right, box.bottom - cornerLen), stroke)

    drawRect(
        color = color.copy(alpha = 0.25f),
        topLeft = Offset(box.left, box.top),
        size = androidx.compose.ui.geometry.Size(box.width(), box.height()),
        style = androidx.compose.ui.graphics.drawscope.Stroke(width = 2f)
    )

    if (showSnapline) {
        drawLine(
            color = color.copy(alpha = 0.45f),
            start = snapOrigin,
            end = Offset(box.centerX(), box.bottom),
            strokeWidth = 2f
        )
    }

    val textPaint = Paint().apply {
        this.color = android.graphics.Color.WHITE
        textSize = 34f
        isFakeBoldText = true
        isAntiAlias = true
    }
    val bgPaint = Paint().apply {
        this.color = android.graphics.Color.argb(175, 10, 14, 20)
    }

    val label = if (!notes.isNullOrBlank()) "$title • $notes" else title
    val textW = textPaint.measureText(label)
    val labelY = (box.top - 12f).coerceAtLeast(42f)

    drawContext.canvas.nativeCanvas.drawRect(
        box.left,
        labelY - 34f,
        box.left + textW + 18f,
        labelY + 8f,
        bgPaint
    )
    drawContext.canvas.nativeCanvas.drawText(label, box.left + 9f, labelY, textPaint)
}
