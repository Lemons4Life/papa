package com.example.cameraesp.vision

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.example.cameraesp.data.EspRepository
import com.example.cameraesp.model.DetectedFaceHud
import com.example.cameraesp.model.DetectedItemHud
import com.example.cameraesp.model.EspFrameResult
import com.google.android.gms.tasks.Task
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.label.ImageLabel
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

class EspAnalyzer(
    private val repository: EspRepository,
    private val onResult: (EspFrameResult) -> Unit
) : ImageAnalysis.Analyzer {

    private val isProcessing = AtomicBoolean(false)
    private val labelCache = ConcurrentHashMap<Int, Pair<String, Float>>()

    private val faceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
            .setMinFaceSize(0.10f)
            .enableTracking()
            .build()
    )

    private val objectDetector = ObjectDetection.getClient(
        ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .enableMultipleObjects()
            .enableClassification()
            .build()
    )

    private val imageLabeler = ImageLabeling.getClient(
        ImageLabelerOptions.Builder()
            .setConfidenceThreshold(0.55f)
            .build()
    )

    override fun analyze(imageProxy: ImageProxy) {
        if (!isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val rawBitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rotation != 0) {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true)
            } else {
                rawBitmap
            }

            val inputImage = InputImage.fromBitmap(uprightBitmap, 0)
            val faceTask = faceDetector.process(inputImage)
            val objTask = objectDetector.process(inputImage)

            Tasks.whenAllComplete(faceTask, objTask).addOnSuccessListener {
                val faces = if (faceTask.isSuccessful) faceTask.result ?: emptyList() else emptyList()
                val objects = if (objTask.isSuccessful) objTask.result ?: emptyList() else emptyList()

                val cropTasks = mutableListOf<Pair<Int, Task<List<ImageLabel>>>>()
                for (i in objects.indices) {
                    val obj = objects[i]
                    val tid = obj.trackingId
                    if (tid == null || !labelCache.containsKey(tid)) {
                        val crop = FaceAndItemEmbedder.safeCrop(uprightBitmap, obj.boundingBox)
                        cropTasks.add(i to imageLabeler.process(InputImage.fromBitmap(crop, 0)))
                    }
                }

                Tasks.whenAllComplete(cropTasks.map { it.second }).addOnCompleteListener {
                    try {
                        val w = uprightBitmap.width.toFloat()
                        val h = uprightBitmap.height.toFloat()

                        for ((idx, task) in cropTasks) {
                            if (task.isSuccessful) {
                                val topLabel = task.result?.firstOrNull()
                                val tid = objects[idx].trackingId
                                if (topLabel != null && tid != null) {
                                    labelCache[tid] = topLabel.text to topLabel.confidence
                                }
                            }
                        }

                        val faceHuds = faces.map { face ->
                            val emb = FaceAndItemEmbedder.computeFaceEmbedding(uprightBitmap, face)
                            val match = repository.matchFace(emb)
                            val box = face.boundingBox
                            DetectedFaceHud(
                                trackingId = face.trackingId,
                                normBox = RectF(box.left / w, box.top / h, box.right / w, box.bottom / h),
                                matchedName = match?.first?.name,
                                notes = match?.first?.notes,
                                matchScore = match?.second ?: 0f,
                                smilingProb = face.smilingProbability,
                                embedding = emb
                            )
                        }

                        val itemHuds = objects.mapIndexed { idx, obj ->
                            val tid = obj.trackingId
                            val cached = tid?.let { labelCache[it] }
                            val cropLabel = cropTasks.firstOrNull { it.first == idx }?.second?.let {
                                if (it.isSuccessful) it.result?.firstOrNull()?.let { l -> l.text to l.confidence } else null
                            }
                            val fallbackLabel = obj.labels.firstOrNull()?.let { it.text to it.confidence }
                            val (labelText, conf) = cached ?: cropLabel ?: fallbackLabel ?: ("Object" to 0.5f)

                            val sig = FaceAndItemEmbedder.computeItemSignature(uprightBitmap, obj.boundingBox)
                            val saved = repository.matchItem(labelText, sig)
                            val box = obj.boundingBox

                            DetectedItemHud(
                                trackingId = tid,
                                normBox = RectF(box.left / w, box.top / h, box.right / w, box.bottom / h),
                                rawLabel = labelText,
                                customName = saved?.customName,
                                notes = saved?.notes,
                                confidence = conf,
                                signature = sig
                            )
                        }

                        onResult(EspFrameResult(uprightBitmap.width, uprightBitmap.height, faceHuds, itemHuds))
                    } finally {
                        isProcessing.set(false)
                        imageProxy.close()
                    }
                }
            }.addOnFailureListener {
                isProcessing.set(false)
                imageProxy.close()
            }
        } catch (_: Exception) {
            isProcessing.set(false)
            imageProxy.close()
        }
    }
}
