package app.inphotomaniak.ml.models

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import app.inphotomaniak.ml.face.FaceAligner
import app.inphotomaniak.ml.face.YuNetDecoder
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.vector.GemmaTokenizer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.sqrt

data class SelfTestResult(
    val passed: Boolean,
    val cosineSimilarity: Float,
    val detail: String,
)

interface GoldenSelfTest {
    suspend fun verifyFaceSession(yunet: OrtSession, sface: OrtSession): SelfTestResult
    suspend fun verifySigLipVisionSession(vision: OrtSession): SelfTestResult
    suspend fun verifySigLipTextSession(
        text: OrtSession,
        tokenizer: GemmaTokenizer,
        textArtifact: ModelArtifactId,
    ): SelfTestResult
}

/**
 * Reusable NCHW preprocessing and vector math helpers shared across GoldenSelfTest (Task 4),
 * FacePipeline (Task 6), and SemanticSearchEngine (Task 7).
 */
object MlPreprocessing {
    const val YUNET_SIZE = 320
    const val SFACE_SIZE = 112
    const val SIGLIP_SIZE = 224

    /**
     * Top-left zero-padded letterbox into [1, 3, targetSize, targetSize] NCHW BGR float32 in [0f, 255f].
     */
    fun preprocessYuNetLetterbox(source: Bitmap, targetSize: Int = YUNET_SIZE): FloatArray {
        val soft = ensureSoftwareArgb8888(source)
        val scale = targetSize.toFloat() / maxOf(soft.width, soft.height).toFloat()
        val scaledW = (soft.width * scale).toInt().coerceIn(1, targetSize)
        val scaledH = (soft.height * scale).toInt().coerceIn(1, targetSize)
        val resized = Bitmap.createScaledBitmap(soft, scaledW, scaledH, true)
        val letterboxed = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        Canvas(letterboxed).apply {
            drawColor(Color.BLACK)
            drawBitmap(resized, 0f, 0f, null)
        }
        val pixels = IntArray(targetSize * targetSize)
        letterboxed.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)
        val hw = targetSize * targetSize
        val out = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val px = pixels[i]
            out[i] = (px and 0xFF).toFloat() // B
            out[hw + i] = ((px ushr 8) and 0xFF).toFloat() // G
            out[2 * hw + i] = ((px ushr 16) and 0xFF).toFloat() // R
        }
        if (resized !== soft) resized.recycle()
        if (letterboxed !== soft) letterboxed.recycle()
        if (soft !== source) soft.recycle()
        return out
    }

    /**
     * Top-left zero-padded letterbox into [1, 3, 320, 320] NCHW BGR float32 in [0f, 255f].
     */
    fun preprocessYuNetLetterbox320(source: Bitmap): FloatArray =
        preprocessYuNetLetterbox(source, YUNET_SIZE)

    fun resolveYuNetInputSize(session: OrtSession, inputName: String): Int {
        val info = session.inputInfo[inputName]?.info as? ai.onnxruntime.TensorInfo ?: return YUNET_SIZE
        val shape = info.shape
        if (shape.size == 4 && shape[2] > 0L) {
            return shape[2].toInt()
        }
        return YUNET_SIZE
    }

    /**
     * RGB [1, 3, 112, 112] NCHW float32 normalized as (px - 127.5f) / 127.5f.
     */
    fun preprocessSFaceRgb112(source: Bitmap): FloatArray {
        val soft = ensureSoftwareArgb8888(source)
        val resized = if (soft.width == SFACE_SIZE && soft.height == SFACE_SIZE) {
            soft
        } else {
            Bitmap.createScaledBitmap(soft, SFACE_SIZE, SFACE_SIZE, true)
        }
        val pixels = IntArray(SFACE_SIZE * SFACE_SIZE)
        resized.getPixels(pixels, 0, SFACE_SIZE, 0, 0, SFACE_SIZE, SFACE_SIZE)
        val hw = SFACE_SIZE * SFACE_SIZE
        val out = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val px = pixels[i]
            out[i] = (((px ushr 16) and 0xFF) - 127.5f) / 127.5f // R
            out[hw + i] = (((px ushr 8) and 0xFF) - 127.5f) / 127.5f // G
            out[2 * hw + i] = ((px and 0xFF) - 127.5f) / 127.5f // B
        }
        if (resized !== soft) resized.recycle()
        if (soft !== source) soft.recycle()
        return out
    }

    /**
     * RGB [1, 3, 224, 224] NCHW float32 normalized as (px / 255f - 0.5f) / 0.5f.
     */
    fun preprocessSigLipVision224(source: Bitmap): FloatArray {
        val soft = ensureSoftwareArgb8888(source)
        val resized = if (soft.width == SIGLIP_SIZE && soft.height == SIGLIP_SIZE) {
            soft
        } else {
            Bitmap.createScaledBitmap(soft, SIGLIP_SIZE, SIGLIP_SIZE, true)
        }
        val pixels = IntArray(SIGLIP_SIZE * SIGLIP_SIZE)
        resized.getPixels(pixels, 0, SIGLIP_SIZE, 0, 0, SIGLIP_SIZE, SIGLIP_SIZE)
        val hw = SIGLIP_SIZE * SIGLIP_SIZE
        val out = FloatArray(3 * hw)
        for (i in 0 until hw) {
            val px = pixels[i]
            out[i] = (((px ushr 16) and 0xFF) / 255f - 0.5f) / 0.5f // R
            out[hw + i] = (((px ushr 8) and 0xFF) / 255f - 0.5f) / 0.5f // G
            out[2 * hw + i] = ((px and 0xFF) / 255f - 0.5f) / 0.5f // B
        }
        if (resized !== soft) resized.recycle()
        if (soft !== source) soft.recycle()
        return out
    }

    fun l2Normalize(vector: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vector) sumSq += v.toDouble() * v.toDouble()
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-12f || !norm.isFinite()) return FloatArray(vector.size)
        return FloatArray(vector.size) { vector[it] / norm }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "Vector size mismatch: ${a.size} vs ${b.size}" }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val av = a[i].toDouble()
            val bv = b[i].toDouble()
            dot += av * bv
            normA += av * av
            normB += bv * bv
        }
        val denom = sqrt(normA) * sqrt(normB)
        if (denom <= 1e-12 || !denom.isFinite()) return 0f
        return (dot / denom).toFloat()
    }

    fun readLittleEndianFloatArray(bytes: ByteArray): FloatArray {
        require(bytes.size % 4 == 0) { "Float32 binary asset size must be a multiple of 4, got ${bytes.size}" }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val out = FloatArray(bytes.size / 4)
        for (i in out.indices) {
            out[i] = buf.float
        }
        return out
    }

    private fun ensureSoftwareArgb8888(bitmap: Bitmap): Bitmap {
        if (bitmap.config == Bitmap.Config.ARGB_8888) return bitmap
        return bitmap.copy(Bitmap.Config.ARGB_8888, false)
    }
}

class DefaultGoldenSelfTest(
    context: Context,
    private val assetOpener: (String) -> InputStream = { context.assets.open(it) },
    private val baseDir: String = "ml_golden",
    private val minCosineSimilarity: Float = DEFAULT_MIN_COSINE,
    private val envProvider: () -> OrtEnvironment = { OrtEnvironment.getEnvironment() },
) : GoldenSelfTest {

    override suspend fun verifyFaceSession(yunet: OrtSession, sface: OrtSession): SelfTestResult =
        withContext(Dispatchers.Default) {
            val env = envProvider()
            val bitmap = decodeGoldenBitmap("face_sample_320.png")
            try {
                // Execute YuNet forward pass reading fixed input size dynamically (640 real, 320 synthetic).
                val yunetInputName = if (yunet.inputNames.contains("input")) "input" else yunet.inputNames.first()
                val yunetSize = MlPreprocessing.resolveYuNetInputSize(yunet, yunetInputName)
                val yunetInput = MlPreprocessing.preprocessYuNetLetterbox(bitmap, yunetSize)
                val yunetOutputs = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(yunetInput),
                    longArrayOf(1, 3, yunetSize.toLong(), yunetSize.toLong()),
                ).use { tensor ->
                    yunet.run(mapOf(yunetInputName to tensor)).use { result ->
                        val map = HashMap<String, FloatArray>(result.size())
                        for (entry in result) {
                            val valObj = entry.value
                            val flat = if (valObj is OnnxTensor && valObj.floatBuffer != null) {
                                val fb = valObj.floatBuffer.duplicate()
                                FloatArray(fb.remaining()).also { fb.get(it) }
                            } else {
                                flattenToFloatArrayOrNull(valObj.value)
                            }
                            if (flat != null) {
                                map[entry.key] = flat
                            }
                        }
                        map
                    }
                }

                if (yunetOutputs.isEmpty() || yunetOutputs.values.none { it.isNotEmpty() }) {
                    return@withContext SelfTestResult(
                        passed = false,
                        cosineSimilarity = 0f,
                        detail = "YuNet produced empty output tensors",
                    )
                }
                val hasNonFinite = yunetOutputs.values.any { arr -> arr.any { !it.isFinite() } }
                if (hasNonFinite) {
                    return@withContext SelfTestResult(
                        passed = false,
                        cosineSimilarity = 0f,
                        detail = "YuNet produced non-finite output values",
                    )
                }

                val hasFullStridedYuNet = yunetOutputs.containsKey("cls_8") &&
                    yunetOutputs.containsKey("obj_8") &&
                    yunetOutputs.containsKey("bbox_8") &&
                    yunetOutputs.containsKey("kps_8")
                val sfaceInput: FloatArray = if (hasFullStridedYuNet) {
                    val detections = YuNetDecoder.decodeStridedOutputs(
                        outputsByName = yunetOutputs,
                        srcWidth = bitmap.width,
                        srcHeight = bitmap.height,
                        inputSize = yunetSize,
                    )
                    if (detections.isEmpty()) {
                        return@withContext SelfTestResult(
                            passed = false,
                            cosineSimilarity = 0f,
                            detail = "YuNet decoder found no valid detections on golden face sample",
                        )
                    }
                    FaceAligner.alignToSfaceNchw112(bitmap, detections.first().landmarks5Px)
                        ?: return@withContext SelfTestResult(
                            passed = false,
                            cosineSimilarity = 0f,
                            detail = "FaceAligner failed to align top golden face detection",
                        )
                } else {
                    // Synthetic androidTest yunet.onnx only exposes cls_8; keep direct preprocessing fallback.
                    MlPreprocessing.preprocessSFaceRgb112(bitmap)
                }

                // Execute SFace on index-0 input and compare [1,128] L2-norm output against sface_ref.bin.
                val sfaceInputName = sface.inputNames.first()
                val actual = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(sfaceInput),
                    longArrayOf(1, 3, MlPreprocessing.SFACE_SIZE.toLong(), MlPreprocessing.SFACE_SIZE.toLong()),
                ).use { tensor ->
                    sface.run(mapOf(sfaceInputName to tensor)).use { result ->
                        extractFloatVector(result.get(0).value)
                    }
                }
                val expected = readGoldenFloats("sface_ref.bin")
                scoreResult("SFace", actual, expected)
            } finally {
                bitmap.recycle()
            }
        }

    override suspend fun verifySigLipVisionSession(vision: OrtSession): SelfTestResult =
        withContext(Dispatchers.Default) {
            val env = envProvider()
            val bitmap = decodeGoldenBitmap("siglip_sample_224.png")
            try {
                val visionInput = MlPreprocessing.preprocessSigLipVision224(bitmap)
                val inputName = if (vision.inputNames.contains("pixel_values")) {
                    "pixel_values"
                } else {
                    vision.inputNames.first()
                }
                val actual = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(visionInput),
                    longArrayOf(1, 3, MlPreprocessing.SIGLIP_SIZE.toLong(), MlPreprocessing.SIGLIP_SIZE.toLong()),
                ).use { tensor ->
                    vision.run(mapOf(inputName to tensor)).use { result ->
                        val out = when {
                            vision.outputNames.contains("pooler_output") -> result.get("pooler_output").get().value
                            vision.outputNames.contains("image_embeds") -> result.get("image_embeds").get().value
                            else -> result.get(0).value
                        }
                        extractFloatVector(out)
                    }
                }
                val expected = readGoldenFloats("vision_ref.bin")
                scoreResult("SigLIP vision", actual, expected)
            } finally {
                bitmap.recycle()
            }
        }

    override suspend fun verifySigLipTextSession(
        text: OrtSession,
        tokenizer: GemmaTokenizer,
        textArtifact: ModelArtifactId,
    ): SelfTestResult = withContext(Dispatchers.Default) {
        val env = envProvider()
        val ids = tokenizer.encodeToFixed64(GOLDEN_TEXT_QUERY)
        require(ids.size == 64) { "Expected fixed 64 token IDs, got ${ids.size}" }
        val inputName = if (text.inputNames.contains("input_ids")) "input_ids" else text.inputNames.first()
        val actual = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(ids),
            longArrayOf(1, 64),
        ).use { tensor ->
            text.run(mapOf(inputName to tensor)).use { result ->
                val out = when {
                    text.outputNames.contains("pooler_output") -> result.get("pooler_output").get().value
                    text.outputNames.contains("text_embeds") -> result.get("text_embeds").get().value
                    else -> result.get(0).value
                }
                extractFloatVector(out)
            }
        }
        val refFile = when (textArtifact) {
            ModelArtifactId.SIGLIP2_TEXT_Q4 -> "text_q4_ref.bin"
            ModelArtifactId.SIGLIP2_TEXT_INT8 -> "text_int8_ref.bin"
            else -> error("Unexpected text artifact: $textArtifact")
        }
        val expected = readGoldenFloats(refFile)
        scoreResult("SigLIP text ($textArtifact)", actual, expected)
    }

    private fun scoreResult(label: String, actual: FloatArray, expected: FloatArray): SelfTestResult {
        val cos = MlPreprocessing.cosineSimilarity(
            MlPreprocessing.l2Normalize(actual),
            MlPreprocessing.l2Normalize(expected),
        )
        val passed = cos.isFinite() && cos >= minCosineSimilarity
        return SelfTestResult(
            passed = passed,
            cosineSimilarity = cos,
            detail = "$label cosine=${"%.4f".format(cos)} (min=${"%.2f".format(minCosineSimilarity)})",
        )
    }

    private fun decodeGoldenBitmap(name: String): Bitmap {
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        val decoded = assetOpener("$baseDir/$name").use { input ->
            BitmapFactory.decodeStream(input, null, opts)
        }
        return checkNotNull(decoded) { "Failed to decode golden asset '$baseDir/$name'" }
    }

    private fun readGoldenFloats(name: String): FloatArray {
        val bytes = assetOpener("$baseDir/$name").use { it.readBytes() }
        return MlPreprocessing.readLittleEndianFloatArray(bytes)
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractFloatVector(raw: Any?): FloatArray = when (raw) {
        is FloatArray -> raw
        is Array<*> -> (raw.firstOrNull() as? FloatArray)
            ?: error("Unsupported nested ORT output array: ${raw.javaClass}")
        else -> error("Unsupported ORT output value: ${raw?.javaClass}")
    }

    private fun flattenToFloatArrayOrNull(raw: Any?): FloatArray? = when (raw) {
        is FloatArray -> raw
        is Array<*> -> {
            val parts = ArrayList<FloatArray>()
            var total = 0
            for (item in raw) {
                val sub = flattenToFloatArrayOrNull(item) ?: return null
                parts.add(sub)
                total += sub.size
            }
            val out = FloatArray(total)
            var pos = 0
            for (sub in parts) {
                System.arraycopy(sub, 0, out, pos, sub.size)
                pos += sub.size
            }
            out
        }
        else -> null
    }

    companion object {
        const val DEFAULT_MIN_COSINE: Float = 0.99f
        const val GOLDEN_TEXT_QUERY: String = "dog in snow"
    }
}
