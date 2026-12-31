package app.inphotomaniak.ml.host

import android.graphics.RectF
import app.inphotomaniak.Asset
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.collectionId
import coil.disk.DiskCache
import java.util.Locale

val ELIGIBLE_IMAGE_MIMES = setOf(
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/heic",
    "image/heif",
    "image/avif",
)

data class HostMediaAsset(
    val fileId: String,
    val etag: String,
    val capturedMs: Long?,
    val exifLat: Double?,
    val exifLon: Double?,
    val mimeType: String,
)

sealed interface ThumbnailFetchResult {
    data class Ok(val jpegBytes: ByteArray) : ThumbnailFetchResult
    data class RateLimited(val retryAfterSeconds: Long?) : ThumbnailFetchResult
    data class AuthError(val httpCode: Int) : ThumbnailFetchResult
    data class TransientError(val httpCode: Int?, val message: String) : ThumbnailFetchResult
}

interface PhotoManiakHostBridge {
    suspend fun listEligibleImageAssets(): List<HostMediaAsset>
    fun isInitialScanComplete(): Boolean = true
    suspend fun getArchivedFileIds(): Set<String>
    fun coilThumbnailCacheKey(fileId: String): String
    fun coilDiskCache(): DiskCache?
    suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult
    fun openPhotoViewer(fileIds: List<String>, startIndex: Int)
}

enum class PauseReason {
    WAITING_CHARGER_WIFI,
    THERMAL,
    LOW_MEMORY,
    MANUAL,
    AUTH_ERROR,
    STORAGE_LOW,
}

data class CheckpointRow(
    val pipeline: String,
    val processedCount: Int,
    val status: String,
    val pauseReason: PauseReason?,
    val updatedAtMs: Long,
)

enum class PersonMuteMode {
    NONE,
    SHOW_LESS,
    NEVER_FEATURE,
}

data class MutedItem(
    val id: String,
    val kind: String,
    val label: String,
    val personMuteMode: PersonMuteMode? = null,
)

data class ClusterOption(
    val clusterId: String,
    val displayName: String,
    val coverFaceId: String?,
)

data class PhotoFaceChip(
    val faceId: String,
    val clusterId: String?,
    val label: String,
    val bboxNorm: RectF,
)

data class PhotoMlInfo(
    val placeLabel: String?,
    val faces: List<PhotoFaceChip>,
    val availableClusters: List<ClusterOption>,
    val onReassign: (faceId: String, targetClusterId: String) -> Unit,
    val onSplit: (faceId: String) -> Unit,
    val onHideFace: (faceId: String) -> Unit,
)

data class OutdatedModelFlags(
    val face: Boolean,
    val semantic: Boolean,
    val geo: Boolean,
)

enum class ModelPackId {
    FACE_PACK,
    SIGLIP2_PACK,
    GEONAMES_CITIES5000,
}

enum class ModelArtifactId {
    YUNET_2023MAR,
    SFACE_2021DEC_INT8,
    SIGLIP2_VISION_INT8,
    SIGLIP2_TEXT_Q4,
    SIGLIP2_TEXT_INT8,
    SIGLIP2_TOKENIZER_MODEL,
    GEONAMES_CITIES5000_DB,
}

enum class PackDownloadStatus {
    NOT_INSTALLED,
    DOWNLOADING,
    PAUSED,
    VERIFYING_SHA256,
    INSTALLED,
    ERROR,
}

enum class ExecutionBackend {
    HARDWARE_ACCELERATED,
    CPU_FALLBACK_2T,
}

data class PackDownloadState(
    val packId: ModelPackId,
    val status: PackDownloadStatus,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = 0L,
    val errorMessage: String? = null,
)

/** Matches MediaComponents.kt:32 with thumbnail = true byte-for-byte. */
internal fun buildCoilThumbnailCacheKey(driveId: String, entry: RemoteEntry): String =
    "$driveId:${entry.path}:${entry.etag}:${entry.modified}:true"

internal fun toEligibleHostMediaAsset(asset: Asset): HostMediaAsset? {
    val entry = asset.entry
    if (entry.directory) return null
    val normalizedMime = entry.mime.trim().lowercase(Locale.ROOT)
    if (normalizedMime !in ELIGIBLE_IMAGE_MIMES) return null
    return HostMediaAsset(
        fileId = entry.collectionId(),
        etag = entry.etag,
        capturedMs = asset.date.millis.takeIf { it > 0L && asset.metadataRead },
        exifLat = null,
        exifLon = null,
        mimeType = entry.mime,
    )
}
