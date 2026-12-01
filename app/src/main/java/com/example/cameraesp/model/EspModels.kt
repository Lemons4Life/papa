package com.example.cameraesp.model

import android.graphics.RectF

data class DetectedFaceHud(
    val trackingId: Int?,
    val normBox: RectF,
    val matchedName: String?,
    val notes: String?,
    val matchScore: Float,
    val smilingProb: Float?,
    val embedding: FloatArray
)

data class DetectedItemHud(
    val trackingId: Int?,
    val normBox: RectF,
    val rawLabel: String,
    val customName: String?,
    val notes: String?,
    val confidence: Float,
    val signature: FloatArray
)

data class SavedFaceProfile(
    val id: String,
    val name: String,
    val notes: String,
    val embedding: FloatArray,
    val createdAt: Long
)

data class SavedItemProfile(
    val id: String,
    val rawLabel: String,
    val customName: String,
    val notes: String,
    val signature: FloatArray,
    val createdAt: Long
)

data class EspFrameResult(
    val imageWidth: Int,
    val imageHeight: Int,
    val faces: List<DetectedFaceHud>,
    val items: List<DetectedItemHud>
)
