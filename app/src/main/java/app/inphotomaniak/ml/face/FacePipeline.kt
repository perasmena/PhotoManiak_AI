package app.inphotomaniak.ml.face

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.MlPreprocessing
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class DetectedFace(
    val bboxX: Float,
    val bboxY: Float,
    val bboxW: Float,
    val bboxH: Float,
    val score: Float,
    val embeddingInt8: ByteArray,
    val scale: Float,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DetectedFace) return false
        return bboxX == other.bboxX &&
            bboxY == other.bboxY &&
            bboxW == other.bboxW &&
            bboxH == other.bboxH &&
            score == other.score &&
            embeddingInt8.contentEquals(other.embeddingInt8) &&
            scale == other.scale
    }

    override fun hashCode(): Int {
        var result = bboxX.hashCode()
        result = 31 * result + bboxY.hashCode()
        result = 31 * result + bboxW.hashCode()
        result = 31 * result + bboxH.hashCode()
        result = 31 * result + score.hashCode()
        result = 31 * result + embeddingInt8.contentHashCode()
        result = 31 * result + scale.hashCode()
        return result
    }
}

interface FacePipeline {
    suspend fun detectAndEmbed(softwareBitmap384: Bitmap): List<DetectedFace>
}

object FacePipelineUtils {
    const val SFACE_DIM = 128

    /**
     * Symmetric per-vector INT8 quantization:
     *   maxAbs = max(1e-6f, max(|v|))
     *   scale = maxAbs / 127f
     *   q[i] = round(v[i] / scale).coerceIn(-127, 127)
     */
    fun quantizeInt8128(fp32: FloatArray): Pair<ByteArray, Float> {
        require(fp32.size == SFACE_DIM) { "Expected $SFACE_DIM-d vector, got ${fp32.size}" }
        var maxAbs = 1e-6f
        for (v in fp32) {
            if (v.isFinite()) {
                val av = abs(v)
                if (av > maxAbs) maxAbs = av
            }
        }
        val scale = maxAbs / 127f
        val out = ByteArray(SFACE_DIM)
        for (i in 0 until SFACE_DIM) {
            val v = if (fp32[i].isFinite()) fp32[i] else 0f
            out[i] = (v / scale).roundToInt().coerceIn(-127, 127).toByte()
        }
        return out to scale
    }
}

object YuNetDecoder {
    const val INPUT_SIZE = 320
    const val MIN_SCORE = 0.70f
    const val NMS_IOU_THRESHOLD = 0.30f
    const val MIN_FACE_PX = 20f
    const val MAX_FACES = 50
    val STRIDES: IntArray = intArrayOf(8, 16, 32)

    data class RawFaceDetection(
        val bboxX: Float,
        val bboxY: Float,
        val bboxW: Float,
        val bboxH: Float,
        val score: Float,
        val landmarks5: Array<Point2f>,
    )

    data class NormalizedFaceDetection(
        val bboxX: Float,
        val bboxY: Float,
        val bboxW: Float,
        val bboxH: Float,
        val score: Float,
        val landmarks5Px: Array<Point2f>,
    )

    /**
     * Decodes OpenCV Zoo YuNet 2023mar strided output tensors (`cls/obj/bbox/kps_{8,16,32}`)
     * from a top-left zero-padded 320x320 letterbox back into `(srcWidth, srcHeight)` space.
     */
    fun decodeStridedOutputs(
        outputsByName: Map<String, FloatArray>,
        srcWidth: Int,
        srcHeight: Int,
        minScore: Float = MIN_SCORE,
        nmsIou: Float = NMS_IOU_THRESHOLD,
        minFacePx: Float = MIN_FACE_PX,
        maxFaces: Int = MAX_FACES,
        inputSize: Int = INPUT_SIZE,
    ): List<NormalizedFaceDetection> {
        if (srcWidth <= 0 || srcHeight <= 0 || inputSize <= 0) return emptyList()
        val scale = inputSize.toFloat() / max(srcWidth, srcHeight).toFloat()
        val raw = ArrayList<RawFaceDetection>()

        for (stride in STRIDES) {
            val cls = outputsByName["cls_$stride"] ?: continue
            val obj = outputsByName["obj_$stride"] ?: continue
            val bbox = outputsByName["bbox_$stride"] ?: continue
            val kps = outputsByName["kps_$stride"] ?: continue

            val cols = inputSize / stride
            val rows = inputSize / stride
            val numAnchors = cols * rows
            if (cls.size < numAnchors || obj.size < numAnchors ||
                bbox.size < numAnchors * 4 || kps.size < numAnchors * 10
            ) {
                continue
            }

            for (r in 0 until rows) {
                for (c in 0 until cols) {
                    val idx = r * cols + c
                    val clsVal = cls[idx].coerceIn(0f, 1f)
                    val objVal = obj[idx].coerceIn(0f, 1f)
                    val score = sqrt(clsVal * objVal)
                    if (!score.isFinite() || score < minScore) continue

                    val cx = (c + bbox[idx * 4 + 0]) * stride
                    val cy = (r + bbox[idx * 4 + 1]) * stride
                    val w = exp(bbox[idx * 4 + 2].coerceIn(-10f, 10f)) * stride
                    val h = exp(bbox[idx * 4 + 3].coerceIn(-10f, 10f)) * stride

                    val srcX1 = (cx - w * 0.5f) / scale
                    val srcY1 = (cy - h * 0.5f) / scale
                    val srcBoxW = w / scale
                    val srcBoxH = h / scale

                    val clampedX1 = srcX1.coerceIn(0f, srcWidth.toFloat())
                    val clampedY1 = srcY1.coerceIn(0f, srcHeight.toFloat())
                    val clampedX2 = (srcX1 + srcBoxW).coerceIn(0f, srcWidth.toFloat())
                    val clampedY2 = (srcY1 + srcBoxH).coerceIn(0f, srcHeight.toFloat())
                    val boxW = (clampedX2 - clampedX1).coerceAtLeast(0f)
                    val boxH = (clampedY2 - clampedY1).coerceAtLeast(0f)
                    if (min(boxW, boxH) < minFacePx) continue

                    val landmarks = Array(5) { k ->
                        val lx = ((c + kps[idx * 10 + 2 * k]) * stride) / scale
                        val ly = ((r + kps[idx * 10 + 2 * k + 1]) * stride) / scale
                        Point2f(lx, ly)
                    }
                    raw.add(
                        RawFaceDetection(
                            bboxX = clampedX1,
                            bboxY = clampedY1,
                            bboxW = boxW,
                            bboxH = boxH,
                            score = score,
                            landmarks5 = landmarks,
                        ),
                    )
                }
            }
        }

        return filterNmsAndNormalize(
            rawDetections = raw,
            srcWidth = srcWidth,
            srcHeight = srcHeight,
            minScore = minScore,
            nmsIou = nmsIou,
            minFacePx = minFacePx,
            maxFaces = maxFaces,
        )
    }

    /**
     * Applies score/size filtering, greedy IoU NMS sorted by score desc, top-[maxFaces] cap,
     * and normalizes bbox coordinates into `[0f, 1f]` by `(srcWidth, srcHeight)`.
     */
    fun filterNmsAndNormalize(
        rawDetections: List<RawFaceDetection>,
        srcWidth: Int,
        srcHeight: Int,
        minScore: Float = MIN_SCORE,
        nmsIou: Float = NMS_IOU_THRESHOLD,
        minFacePx: Float = MIN_FACE_PX,
        maxFaces: Int = MAX_FACES,
    ): List<NormalizedFaceDetection> {
        if (srcWidth <= 0 || srcHeight <= 0 || rawDetections.isEmpty() || maxFaces <= 0) return emptyList()

        val sorted = rawDetections
            .filter {
                it.score.isFinite() &&
                    it.score >= minScore &&
                    min(it.bboxW, it.bboxH) >= minFacePx
            }
            .sortedWith(
                compareByDescending<RawFaceDetection> { it.score }
                    .thenBy { it.bboxX }
                    .thenBy { it.bboxY },
            )

        val kept = ArrayList<RawFaceDetection>(min(sorted.size, maxFaces))
        for (cand in sorted) {
            var suppressed = false
            for (existing in kept) {
                if (computeIou(existing, cand) > nmsIou) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) {
                kept.add(cand)
                if (kept.size >= maxFaces) break
            }
        }

        val wF = srcWidth.toFloat()
        val hF = srcHeight.toFloat()
        return kept.map { d ->
            val nx = (d.bboxX / wF).coerceIn(0f, 1f)
            val ny = (d.bboxY / hF).coerceIn(0f, 1f)
            val nw = (min(d.bboxX + d.bboxW, wF) / wF - nx).coerceIn(0f, 1f - nx)
            val nh = (min(d.bboxY + d.bboxH, hF) / hF - ny).coerceIn(0f, 1f - ny)
            NormalizedFaceDetection(
                bboxX = nx,
                bboxY = ny,
                bboxW = nw,
                bboxH = nh,
                score = d.score,
                landmarks5Px = d.landmarks5,
            )
        }
    }

    private fun computeIou(a: RawFaceDetection, b: RawFaceDetection): Float {
        val ix1 = max(a.bboxX, b.bboxX)
        val iy1 = max(a.bboxY, b.bboxY)
        val ix2 = min(a.bboxX + a.bboxW, b.bboxX + b.bboxW)
        val iy2 = min(a.bboxY + a.bboxH, b.bboxY + b.bboxH)
        val iw = (ix2 - ix1).coerceAtLeast(0f)
        val ih = (iy2 - iy1).coerceAtLeast(0f)
        val inter = iw * ih
        val areaA = (a.bboxW * a.bboxH).coerceAtLeast(0f)
        val areaB = (b.bboxW * b.bboxH).coerceAtLeast(0f)
        val union = areaA + areaB - inter
        return if (union <= 1e-6f) 0f else inter / union
    }
}

class DefaultFacePipeline(
    private val coordinator: InferenceSessionCoordinator,
    private val envProvider: () -> OrtEnvironment = { OrtEnvironment.getEnvironment() },
) : FacePipeline {

    override suspend fun detectAndEmbed(softwareBitmap384: Bitmap): List<DetectedFace> =
        withContext(Dispatchers.Default) {
            val soft = if (softwareBitmap384.config == Bitmap.Config.ARGB_8888) {
                softwareBitmap384
            } else {
                softwareBitmap384.copy(Bitmap.Config.ARGB_8888, false)
            }
            try {
                val srcW = soft.width
                val srcH = soft.height
                if (srcW <= 0 || srcH <= 0) return@withContext emptyList()

                val pixels = IntArray(srcW * srcH)
                soft.getPixels(pixels, 0, srcW, 0, 0, srcW, srcH)

                coordinator.withFaceSessions { yunet, sface ->
                    val env = envProvider()
                    val yunetInputName = if (yunet.inputNames.contains("input")) "input" else yunet.inputNames.first()
                    val yunetSize = MlPreprocessing.resolveYuNetInputSize(yunet, yunetInputName)
                    val yunetInput = MlPreprocessing.preprocessYuNetLetterbox(soft, yunetSize)

                    val outputMap = OnnxTensor.createTensor(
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
                                    flattenToFloatArray(valObj.value)
                                }
                                if (flat != null) {
                                    map[entry.key] = flat
                                }
                            }
                            map
                        }
                    }

                    val detections = YuNetDecoder.decodeStridedOutputs(
                        outputsByName = outputMap,
                        srcWidth = srcW,
                        srcHeight = srcH,
                        inputSize = yunetSize,
                    )
                    if (detections.isEmpty()) return@withFaceSessions emptyList()

                    val sfaceInputName = sface.inputNames.first()
                    val embedded = ArrayList<DetectedFace>(detections.size)

                    for (det in detections) {
                        val aligned = FaceAligner.warpRgb112(pixels, srcW, srcH, det.landmarks5Px) ?: continue
                        val rawEmb = OnnxTensor.createTensor(
                            env,
                            FloatBuffer.wrap(aligned),
                            longArrayOf(1, 3, MlPreprocessing.SFACE_SIZE.toLong(), MlPreprocessing.SFACE_SIZE.toLong()),
                        ).use { tensor ->
                            sface.run(mapOf(sfaceInputName to tensor)).use { result ->
                                flattenToFloatArray(result.get(0).value)
                            }
                        } ?: continue

                        if (rawEmb.size != FacePipelineUtils.SFACE_DIM) continue
                        val unitEmb = ChineseWhispersMath.l2NormalizeOrNull(rawEmb) ?: continue
                        val (int8, scale) = FacePipelineUtils.quantizeInt8128(unitEmb)
                        embedded.add(
                            DetectedFace(
                                bboxX = det.bboxX,
                                bboxY = det.bboxY,
                                bboxW = det.bboxW,
                                bboxH = det.bboxH,
                                score = det.score,
                                embeddingInt8 = int8,
                                scale = scale,
                            ),
                        )
                    }
                    embedded
                }
            } finally {
                if (soft !== softwareBitmap384) soft.recycle()
            }
        }

    private fun flattenToFloatArray(raw: Any?): FloatArray? = when (raw) {
        is FloatArray -> raw
        is Array<*> -> {
            val parts = ArrayList<FloatArray>()
            var total = 0
            for (item in raw) {
                val sub = flattenToFloatArray(item) ?: return null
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
}
