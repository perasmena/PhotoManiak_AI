package app.inphotomaniak.ml.indexing

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

sealed interface ThumbnailDecodeResult {
    data class Ok(val bitmap: Bitmap, val fromCoilCache: Boolean) : ThumbnailDecodeResult
    data class DecodeCorrupt(val errorCode: String) : ThumbnailDecodeResult
    data class RateLimited(val retryAfterSeconds: Long?) : ThumbnailDecodeResult
    data class AuthError(val httpCode: Int) : ThumbnailDecodeResult
    data class TransientError(val httpCode: Int?, val message: String) : ThumbnailDecodeResult
}

interface ThumbnailProvider {
    suspend fun fetchSoftwareBitmap384(fileId: String): ThumbnailDecodeResult
}

/**
 * Reuses Coil's existing DiskCache snapshot using the exact upstream key
 * (`MediaComponents.kt:32`) decoded into a software immutable `ARGB_8888` bitmap.
 * On cache miss, downloads directly in memory with ZERO writes to Coil DiskCache or MemoryCache.
 */
class DefaultThumbnailProvider(
    private val hostBridge: PhotoManiakHostBridge,
    private val decoder: (ByteArray) -> Bitmap? = ::decodeSoftwareArgb8888,
) : ThumbnailProvider {

    @OptIn(coil.annotation.ExperimentalCoilApi::class)
    override suspend fun fetchSoftwareBitmap384(fileId: String): ThumbnailDecodeResult =
        withContext(Dispatchers.IO) {
            val key = hostBridge.coilThumbnailCacheKey(fileId)
            if (key.isNotEmpty()) {
                val cachedBytes = runCatching {
                    hostBridge.coilDiskCache()?.openSnapshot(key)?.use { snapshot ->
                        val file = snapshot.data.toFile()
                        if (file.isFile) file.readBytes() else null
                    }
                }.getOrNull()
                if (cachedBytes != null) {
                    val bitmap = decoder(cachedBytes)
                        ?: return@withContext ThumbnailDecodeResult.DecodeCorrupt("COIL_DECODE_FAILED")
                    return@withContext ThumbnailDecodeResult.Ok(bitmap = bitmap, fromCoilCache = true)
                }
            }

            when (val fetched = hostBridge.downloadThumbnailBytes(fileId)) {
                is ThumbnailFetchResult.Ok -> {
                    val bitmap = decoder(fetched.jpegBytes)
                        ?: return@withContext ThumbnailDecodeResult.DecodeCorrupt("DECODE_FAILED")
                    ThumbnailDecodeResult.Ok(bitmap = bitmap, fromCoilCache = false)
                }
                is ThumbnailFetchResult.RateLimited ->
                    ThumbnailDecodeResult.RateLimited(fetched.retryAfterSeconds)
                is ThumbnailFetchResult.AuthError ->
                    ThumbnailDecodeResult.AuthError(fetched.httpCode)
                is ThumbnailFetchResult.TransientError ->
                    ThumbnailDecodeResult.TransientError(fetched.httpCode, fetched.message)
            }
        }

    companion object {
        fun decodeSoftwareArgb8888(bytes: ByteArray): Bitmap? {
            if (bytes.isEmpty()) return null
            val opts = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
                inMutable = false
            }
            val decoded = runCatching {
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
            }.getOrNull() ?: return null
            if (decoded.config == Bitmap.Config.ARGB_8888 && !decoded.isMutable) {
                return decoded
            }
            val converted = decoded.copy(Bitmap.Config.ARGB_8888, false)
            decoded.recycle()
            return converted
        }
    }
}
