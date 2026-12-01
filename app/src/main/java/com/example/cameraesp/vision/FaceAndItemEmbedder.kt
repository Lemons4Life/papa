package com.example.cameraesp.vision

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Rect
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

object FaceAndItemEmbedder {

    fun computeFaceEmbedding(frame: Bitmap, face: Face): FloatArray {
        val features = ArrayList<Float>(300)

        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        val eyeDist = if (leftEye != null && rightEye != null) {
            max(10f, hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y))
        } else {
            max(10f, face.boundingBox.width() * 0.4f)
        }

        val anchorX = if (leftEye != null && rightEye != null) (leftEye.x + rightEye.x) / 2f else face.boundingBox.exactCenterX()
        val anchorY = if (leftEye != null && rightEye != null) (leftEye.y + rightEye.y) / 2f else face.boundingBox.exactCenterY()

        val landmarkTypes = intArrayOf(
            FaceLandmark.LEFT_EYE,
            FaceLandmark.RIGHT_EYE,
            FaceLandmark.NOSE_BASE,
            FaceLandmark.MOUTH_LEFT,
            FaceLandmark.MOUTH_RIGHT,
            FaceLandmark.MOUTH_BOTTOM,
            FaceLandmark.LEFT_CHEEK,
            FaceLandmark.RIGHT_CHEEK
        )

        for (type in landmarkTypes) {
            val pt = face.getLandmark(type)?.position
            if (pt != null) {
                features.add(((pt.x - anchorX) / eyeDist) * 1.5f)
                features.add(((pt.y - anchorY) / eyeDist) * 1.5f)
            } else {
                features.add(0f)
                features.add(0f)
            }
        }

        val crop = safeCrop(frame, face.boundingBox)
        val scaled = Bitmap.createScaledBitmap(crop, 16, 16, true)
        val pixels = IntArray(256)
        scaled.getPixels(pixels, 0, 16, 0, 0, 16, 16)

        val luma = FloatArray(256)
        var mean = 0f
        for (i in 0 until 256) {
            val c = pixels[i]
            val y = (0.299f * Color.red(c) + 0.587f * Color.green(c) + 0.114f * Color.blue(c)) / 255f
            luma[i] = y
            mean += y
        }
        mean /= 256f
        var std = 0f
        for (i in 0 until 256) {
            val d = luma[i] - mean
            std += d * d
        }
        std = max(0.05f, sqrt(std / 256f))

        for (i in 0 until 256) {
            features.add((luma[i] - mean) / std * 0.25f)
        }

        val vec = features.toFloatArray()
        l2NormalizeInPlace(vec)
        return vec
    }

    fun computeItemSignature(frame: Bitmap, box: Rect): FloatArray {
        val crop = safeCrop(frame, box)
        val scaled = Bitmap.createScaledBitmap(crop, 8, 8, true)
        val pixels = IntArray(64)
        scaled.getPixels(pixels, 0, 8, 0, 0, 8, 8)

        val vec = FloatArray(64 * 3)
        for (i in 0 until 64) {
            val c = pixels[i]
            vec[i * 3] = Color.red(c) / 255f
            vec[i * 3 + 1] = Color.green(c) / 255f
            vec[i * 3 + 2] = Color.blue(c) / 255f
        }
        l2NormalizeInPlace(vec)
        return vec
    }

    fun safeCrop(frame: Bitmap, rect: Rect): Bitmap {
        val left = max(0, min(frame.width - 2, rect.left))
        val top = max(0, min(frame.height - 2, rect.top))
        val right = max(left + 1, min(frame.width, rect.right))
        val bottom = max(top + 1, min(frame.height, rect.bottom))
        return Bitmap.createBitmap(frame, left, top, right - left, bottom - top)
    }

    fun l2NormalizeInPlace(vec: FloatArray) {
        var norm = 0f
        for (v in vec) norm += v * v
        norm = sqrt(norm)
        if (norm > 1e-6f) {
            for (i in vec.indices) vec[i] /= norm
        }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        val n = min(a.size, b.size)
        if (n == 0) return 0f
        var dot = 0f
        var na = 0f
        var nb = 0f
        for (i in 0 until n) {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        val denom = sqrt(na) * sqrt(nb)
        return if (denom > 1e-6f) dot / denom else 0f
    }
}
