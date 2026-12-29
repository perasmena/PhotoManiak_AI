package app.inphotomaniak.ml.models

import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import java.io.File
import java.security.MessageDigest
import java.util.Locale

data class ModelArtifactSpec(
    val id: ModelArtifactId,
    val packId: ModelPackId,
    val version: String,
    val httpsUrl: String,
    val sha256Hex: String,
    val isGzipped: Boolean,
    val compressedBytes: Long,
    val uncompressedBytes: Long,
    val relativeFileName: String,
)

/**
 * Compile-time manifest for all 7 ML/geo artifacts (zero runtime manifest fetches).
 *
 * - 5 upstream artifacts pinned to immutable commit SHAs verified on Pixel 10 Pro (ORT 1.32.0).
 * - 2 custom artifacts staged in `dist/ml-assets-v1/` (SHA256SUMS.txt) awaiting fork release upload.
 */
object ModelManifest {
    /**
     * Locked by real Pixel 10 Pro `Task1QuantizationBenchmark` (50 EN/FR/DE/IT/ES queries x 200v):
     * - INT8: Recall@20 = 0.9850, 2730ms (54.6ms/q), PSS 289.1->274.0 MB, golden cosine 0.9996.
     * - Q4 (4-bit GatherBlockQuantized): Recall@20 = 0.8770 (delta 0.1080 > 0.01 limit), 3178ms, PSS 273.8->274.0 MB.
     * Defaulting to INT8 yields superior recall, faster latency, and equivalent runtime PSS.
     */
    const val DEFAULT_USE_Q4_TEXT: Boolean = false

    /** 7 GiB threshold (real 8 GB Android devices typically report ~7.3–7.7 GiB totalMem). */
    const val RAM_THRESHOLD_BYTES: Long = 7L * 1024 * 1024 * 1024

    /** Hard runtime streaming download cap (500 MiB compressed, including chunked transfers). */
    const val MAX_COMPRESSED_BYTES: Long = 500L * 1024 * 1024

    /** Extra headroom margin for non-gzipped raw downloads (16 MiB). */
    const val RAW_HEADROOM_MARGIN_BYTES: Long = 16L * 1024 * 1024

    private const val OPENCV_ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
    private const val OPENCV_ZOO_BASE =
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/$OPENCV_ZOO_COMMIT/models"
    private const val SIGLIP2_COMMIT = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
    private const val SIGLIP2_BASE =
        "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/$SIGLIP2_COMMIT"
    private const val RELEASE_BASE =
        "https://github.com/perasmena/PhotoManiak_AI/releases/download/ml-assets-v1"

    val artifacts: Map<ModelArtifactId, ModelArtifactSpec> = linkedMapOf(
        ModelArtifactId.YUNET_2023MAR to ModelArtifactSpec(
            id = ModelArtifactId.YUNET_2023MAR,
            packId = ModelPackId.FACE_PACK,
            version = "face-v1",
            httpsUrl = "$OPENCV_ZOO_BASE/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            sha256Hex = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            isGzipped = false,
            compressedBytes = 232_589L,
            uncompressedBytes = 232_589L,
            relativeFileName = "face_detection_yunet_2023mar.onnx",
        ),
        ModelArtifactId.SFACE_2021DEC_INT8 to ModelArtifactSpec(
            id = ModelArtifactId.SFACE_2021DEC_INT8,
            packId = ModelPackId.FACE_PACK,
            version = "face-v1",
            httpsUrl = "$OPENCV_ZOO_BASE/face_recognition_sface/face_recognition_sface_2021dec_int8.onnx",
            sha256Hex = "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a",
            isGzipped = false,
            compressedBytes = 9_896_933L,
            uncompressedBytes = 9_896_933L,
            relativeFileName = "face_recognition_sface_2021dec_int8.onnx",
        ),
        ModelArtifactId.SIGLIP2_VISION_INT8 to ModelArtifactSpec(
            id = ModelArtifactId.SIGLIP2_VISION_INT8,
            packId = ModelPackId.SIGLIP2_PACK,
            version = "siglip2-v1",
            httpsUrl = "$SIGLIP2_BASE/onnx/vision_model_q4.onnx",
            sha256Hex = "03e61be280fb24114facd87a1e1e6b2b654aad49845686da2f930c72740914aa",
            isGzipped = false,
            compressedBytes = 63_267_466L,
            uncompressedBytes = 63_267_466L,
            relativeFileName = "vision_model_q4.onnx",
        ),
        ModelArtifactId.SIGLIP2_TEXT_Q4 to ModelArtifactSpec(
            id = ModelArtifactId.SIGLIP2_TEXT_Q4,
            packId = ModelPackId.SIGLIP2_PACK,
            version = "siglip2-v1",
            httpsUrl = "$RELEASE_BASE/text_model_q4.onnx",
            sha256Hex = "3ac609d388ccd75d8ff8c9547fbd8b3ae519ece49d75d8b3460403fac5622aaf",
            isGzipped = false,
            compressedBytes = 182_347_901L,
            uncompressedBytes = 182_347_901L,
            relativeFileName = "text_model_q4.onnx",
        ),
        ModelArtifactId.SIGLIP2_TEXT_INT8 to ModelArtifactSpec(
            id = ModelArtifactId.SIGLIP2_TEXT_INT8,
            packId = ModelPackId.SIGLIP2_PACK,
            version = "siglip2-v1",
            httpsUrl = "$SIGLIP2_BASE/onnx/text_model_int8.onnx",
            sha256Hex = "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
            isGzipped = false,
            compressedBytes = 283_438_275L,
            uncompressedBytes = 283_438_275L,
            relativeFileName = "text_model_int8.onnx",
        ),
        ModelArtifactId.SIGLIP2_TOKENIZER_MODEL to ModelArtifactSpec(
            id = ModelArtifactId.SIGLIP2_TOKENIZER_MODEL,
            packId = ModelPackId.SIGLIP2_PACK,
            version = "siglip2-v1",
            httpsUrl = "$SIGLIP2_BASE/tokenizer.model",
            sha256Hex = "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
            isGzipped = false,
            compressedBytes = 4_241_003L,
            uncompressedBytes = 4_241_003L,
            relativeFileName = "tokenizer.model",
        ),
        ModelArtifactId.GEONAMES_CITIES5000_DB to ModelArtifactSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "geonames-v1",
            httpsUrl = "$RELEASE_BASE/geonames_cities5000.db.gz",
            sha256Hex = "a1603042feb57ccdf035294a1c3839d0be177f3e95ac5c3178207045f6ffef2c",
            isGzipped = true,
            compressedBytes = 2_981_868L,
            uncompressedBytes = 6_512_640L,
            relativeFileName = "geonames_cities5000.db",
        ),
    )

    fun specFor(id: ModelArtifactId): ModelArtifactSpec =
        artifacts[id] ?: error("Missing manifest entry for $id")

    fun selectSigLipTextArtifact(
        totalDeviceRamBytes: Long,
        isArm64: Boolean,
        useQ4Text: Boolean = DEFAULT_USE_Q4_TEXT,
    ): ModelArtifactId =
        if (isArm64 && (totalDeviceRamBytes < RAM_THRESHOLD_BYTES || useQ4Text)) {
            ModelArtifactId.SIGLIP2_TEXT_Q4
        } else {
            ModelArtifactId.SIGLIP2_TEXT_INT8
        }

    fun requiredPeakHeadroomBytes(
        spec: ModelArtifactSpec,
        existingPartBytes: Long,
    ): Long {
        val safeExisting = existingPartBytes.coerceAtLeast(0L)
        return if (spec.isGzipped) {
            (spec.compressedBytes - safeExisting).coerceAtLeast(0L) + spec.uncompressedBytes
        } else {
            (spec.uncompressedBytes - safeExisting).coerceAtLeast(0L) + RAW_HEADROOM_MARGIN_BYTES
        }
    }

    fun validateRelativeFileName(name: String): Boolean {
        if (name.isBlank() || name != name.trim()) return false
        if (name == "." || name.contains("..")) return false
        if (name.contains('/') || name.contains('\\') || name.contains('\u0000')) return false
        return true
    }

    fun versionedArtifactPath(modelsRoot: File, spec: ModelArtifactSpec): File {
        require(validateRelativeFileName(spec.relativeFileName)) {
            "Invalid relativeFileName: '${spec.relativeFileName}'"
        }
        require(validateRelativeFileName(spec.version)) {
            "Invalid artifact version segment: '${spec.version}'"
        }
        val rootCanonical = modelsRoot.canonicalFile
        val artifactDir = File(rootCanonical, spec.id.name.lowercase(Locale.ROOT))
        val versionDir = File(artifactDir, spec.version)
        val target = File(versionDir, spec.relativeFileName)
        val targetCanonical = target.canonicalFile
        require(targetCanonical.path.startsWith(rootCanonical.path + File.separator)) {
            "Artifact path escapes modelsRoot: ${targetCanonical.path}"
        }
        return targetCanonical
    }

    fun isValidSha256Hex(hex: String): Boolean =
        hex.length == 64 && hex.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }

    fun computeSha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(8 * 1024)
        file.inputStream().use { input ->
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun verifySha256(file: File, expectedHex: String): Boolean {
        if (!isValidSha256Hex(expectedHex) || !file.isFile) return false
        val actual = computeSha256Hex(file).toByteArray(Charsets.US_ASCII)
        val expected = expectedHex.lowercase(Locale.ROOT).toByteArray(Charsets.US_ASCII)
        return MessageDigest.isEqual(actual, expected)
    }
}
