package com.example.cameraesp.data

import android.content.Context
import com.example.cameraesp.model.SavedFaceProfile
import com.example.cameraesp.model.SavedItemProfile
import com.example.cameraesp.vision.FaceAndItemEmbedder
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

class EspRepository(context: Context) {

    private val vaultFile = File(context.filesDir, "esp_vault.json")
    private val lock = Any()

    private val faces = mutableListOf<SavedFaceProfile>()
    private val items = mutableListOf<SavedItemProfile>()

    init {
        loadFromDisk()
    }

    fun getAllFaces(): List<SavedFaceProfile> = synchronized(lock) { faces.toList() }
    fun getAllItems(): List<SavedItemProfile> = synchronized(lock) { items.toList() }

    fun saveFace(name: String, notes: String, embedding: FloatArray): SavedFaceProfile {
        val profile = SavedFaceProfile(
            id = UUID.randomUUID().toString(),
            name = name.trim(),
            notes = notes.trim(),
            embedding = embedding,
            createdAt = System.currentTimeMillis()
        )
        synchronized(lock) {
            val idx = faces.indexOfFirst { it.name.equals(profile.name, ignoreCase = true) }
            if (idx >= 0) {
                val old = faces[idx]
                val blended = FloatArray(embedding.size) { i ->
                    val oldVal = if (i < old.embedding.size) old.embedding[i] else embedding[i]
                    (oldVal + embedding[i]) * 0.5f
                }
                FaceAndItemEmbedder.l2NormalizeInPlace(blended)
                faces[idx] = old.copy(
                    notes = if (profile.notes.isNotEmpty()) profile.notes else old.notes,
                    embedding = blended
                )
            } else {
                faces.add(profile)
            }
            saveToDiskLocked()
        }
        return profile
    }

    fun saveItem(rawLabel: String, customName: String, notes: String, signature: FloatArray): SavedItemProfile {
        val profile = SavedItemProfile(
            id = UUID.randomUUID().toString(),
            rawLabel = rawLabel,
            customName = customName.trim(),
            notes = notes.trim(),
            signature = signature,
            createdAt = System.currentTimeMillis()
        )
        synchronized(lock) {
            items.add(profile)
            saveToDiskLocked()
        }
        return profile
    }

    fun deleteFace(id: String) = synchronized(lock) {
        faces.removeAll { it.id == id }
        saveToDiskLocked()
    }

    fun deleteItem(id: String) = synchronized(lock) {
        items.removeAll { it.id == id }
        saveToDiskLocked()
    }

    fun matchFace(embedding: FloatArray, threshold: Float = 0.78f): Pair<SavedFaceProfile, Float>? {
        synchronized(lock) {
            var best: SavedFaceProfile? = null
            var bestScore = threshold
            for (face in faces) {
                val sim = FaceAndItemEmbedder.cosineSimilarity(embedding, face.embedding)
                if (sim > bestScore) {
                    bestScore = sim
                    best = face
                }
            }
            return best?.let { it to bestScore }
        }
    }

    fun matchItem(rawLabel: String, signature: FloatArray, threshold: Float = 0.86f): SavedItemProfile? {
        synchronized(lock) {
            var best: SavedItemProfile? = null
            var bestScore = threshold
            for (item in items) {
                val labelBonus = if (item.rawLabel.equals(rawLabel, ignoreCase = true)) 0.05f else 0f
                val sim = FaceAndItemEmbedder.cosineSimilarity(signature, item.signature) + labelBonus
                if (sim > bestScore) {
                    bestScore = sim
                    best = item
                }
            }
            return best
        }
    }

    private fun loadFromDisk() {
        synchronized(lock) {
            if (!vaultFile.exists()) return
            try {
                val root = JSONObject(vaultFile.readText())
                faces.clear()
                val fArr = root.optJSONArray("faces") ?: JSONArray()
                for (i in 0 until fArr.length()) {
                    val o = fArr.getJSONObject(i)
                    faces.add(
                        SavedFaceProfile(
                            id = o.getString("id"),
                            name = o.getString("name"),
                            notes = o.optString("notes", ""),
                            embedding = jsonToFloatArray(o.getJSONArray("embedding")),
                            createdAt = o.optLong("createdAt", 0L)
                        )
                    )
                }

                items.clear()
                val iArr = root.optJSONArray("items") ?: JSONArray()
                for (i in 0 until iArr.length()) {
                    val o = iArr.getJSONObject(i)
                    items.add(
                        SavedItemProfile(
                            id = o.getString("id"),
                            rawLabel = o.getString("rawLabel"),
                            customName = o.getString("customName"),
                            notes = o.optString("notes", ""),
                            signature = jsonToFloatArray(o.getJSONArray("signature")),
                            createdAt = o.optLong("createdAt", 0L)
                        )
                    )
                }
            } catch (_: Exception) {
            }
        }
    }

    private fun saveToDiskLocked() {
        val root = JSONObject()
        val fArr = JSONArray()
        for (f in faces) {
            fArr.put(JSONObject().apply {
                put("id", f.id)
                put("name", f.name)
                put("notes", f.notes)
                put("embedding", floatArrayToJson(f.embedding))
                put("createdAt", f.createdAt)
            })
        }

        val iArr = JSONArray()
        for (item in items) {
            iArr.put(JSONObject().apply {
                put("id", item.id)
                put("rawLabel", item.rawLabel)
                put("customName", item.customName)
                put("notes", item.notes)
                put("signature", floatArrayToJson(item.signature))
                put("createdAt", item.createdAt)
            })
        }

        root.put("faces", fArr)
        root.put("items", iArr)
        vaultFile.writeText(root.toString())
    }

    private fun floatArrayToJson(arr: FloatArray): JSONArray =
        JSONArray().apply { arr.forEach { put(it.toDouble()) } }

    private fun jsonToFloatArray(arr: JSONArray): FloatArray =
        FloatArray(arr.length()) { i -> arr.getDouble(i).toFloat() }
}
