package app.inphotomaniak.ml.indexing

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import coil.disk.DiskCache
import kotlinx.coroutines.runBlocking
import okio.buffer
import okio.sink
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.File

@RunWith(AndroidJUnit4::class)
class ThumbnailProviderIntegrationTest {

    private lateinit var context: Context
    private lateinit var cacheDir: File
    private lateinit var diskCache: DiskCache

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        cacheDir = File(context.cacheDir, "thumb_provider_test_${System.nanoTime()}").apply { mkdirs() }
        diskCache = DiskCache.Builder()
            .directory(cacheDir)
            .maxSizeBytes(16L * 1024 * 1024)
            .build()
    }

    @OptIn(coil.annotation.ExperimentalCoilApi::class)
    @After
    fun tearDown() {
        runCatching { diskCache.clear() }
        cacheDir.deleteRecursively()
    }

    private fun makeJpegBytes(color: Int = Color.BLUE, size: Int = 64): ByteArray {
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        bmp.eraseColor(color)
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.JPEG, 90, out)
        bmp.recycle()
        return out.toByteArray()
    }

    @OptIn(coil.annotation.ExperimentalCoilApi::class)
    private fun writeCoilSnapshot(key: String, bytes: ByteArray) {
        val editor = checkNotNull(diskCache.openEditor(key))
        try {
            editor.data.toFile().sink().buffer().use { it.write(bytes) }
            editor.commit()
        } catch (t: Throwable) {
            editor.abort()
            throw t
        }
    }

    @OptIn(coil.annotation.ExperimentalCoilApi::class)
    @Test
    fun coilSnapshotHitDecodesSoftwareArgb8888WithoutNetworkCall() = runBlocking {
        val fileId = "12345"
        val exactKey = "drive1:/Photos/pic.jpg:etag1:1700000000:true"
        writeCoilSnapshot(exactKey, makeJpegBytes(Color.RED))

        var downloadCalls = 0
        var requestedKeyFileId: String? = null
        val bridge = object : PhotoManiakHostBridge {
            override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
            override suspend fun getArchivedFileIds(): Set<String> = emptySet()
            override fun coilThumbnailCacheKey(fileId: String): String {
                requestedKeyFileId = fileId
                return exactKey
            }
            override fun coilDiskCache(): DiskCache = diskCache
            override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult {
                downloadCalls++
                return ThumbnailFetchResult.TransientError(500, "should not be called")
            }
            override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
        }

        val provider = DefaultThumbnailProvider(bridge)
        val result = provider.fetchSoftwareBitmap384(fileId)
        assertTrue("Expected Ok, got $result", result is ThumbnailDecodeResult.Ok)
        val ok = result as ThumbnailDecodeResult.Ok
        try {
            assertEquals(fileId, requestedKeyFileId)
            assertEquals(0, downloadCalls)
            assertTrue(ok.fromCoilCache)
            assertEquals(Bitmap.Config.ARGB_8888, ok.bitmap.config)
            assertFalse(ok.bitmap.isMutable)
        } finally {
            ok.bitmap.recycle()
        }
    }

    @OptIn(coil.annotation.ExperimentalCoilApi::class)
    @Test
    fun coilSnapshotMissDownloadsAndWritesZeroEntriesToCoilCache() = runBlocking {
        val fileId = "67890"
        val exactKey = "drive1:/Photos/miss.jpg:etag2:1700000001:true"
        val jpeg = makeJpegBytes(Color.GREEN)

        var downloadCalls = 0
        val bridge = object : PhotoManiakHostBridge {
            override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
            override suspend fun getArchivedFileIds(): Set<String> = emptySet()
            override fun coilThumbnailCacheKey(fileId: String): String = exactKey
            override fun coilDiskCache(): DiskCache = diskCache
            override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult {
                downloadCalls++
                return ThumbnailFetchResult.Ok(jpeg)
            }
            override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
        }

        val provider = DefaultThumbnailProvider(bridge)
        val result = provider.fetchSoftwareBitmap384(fileId)
        assertTrue("Expected Ok, got $result", result is ThumbnailDecodeResult.Ok)
        val ok = result as ThumbnailDecodeResult.Ok
        try {
            assertEquals(1, downloadCalls)
            assertFalse(ok.fromCoilCache)
            assertEquals(Bitmap.Config.ARGB_8888, ok.bitmap.config)
            assertFalse(ok.bitmap.isMutable)
            assertNull("Cache miss MUST NOT populate Coil DiskCache", diskCache.openSnapshot(exactKey))
        } finally {
            ok.bitmap.recycle()
        }
    }

    @Test
    fun corruptDownloadedBytesReturnDecodeCorruptDistinctFromTransient() = runBlocking {
        val bridge = object : PhotoManiakHostBridge {
            override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
            override suspend fun getArchivedFileIds(): Set<String> = emptySet()
            override fun coilThumbnailCacheKey(fileId: String): String = "miss_key"
            override fun coilDiskCache(): DiskCache = diskCache
            override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                when (fileId) {
                    "bad" -> ThumbnailFetchResult.Ok(byteArrayOf(1, 2, 3, 4))
                    "net" -> ThumbnailFetchResult.TransientError(503, "down")
                    "auth" -> ThumbnailFetchResult.AuthError(403)
                    else -> ThumbnailFetchResult.RateLimited(12L)
                }
            override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
        }

        val provider = DefaultThumbnailProvider(bridge)
        assertTrue(provider.fetchSoftwareBitmap384("bad") is ThumbnailDecodeResult.DecodeCorrupt)
        assertTrue(provider.fetchSoftwareBitmap384("net") is ThumbnailDecodeResult.TransientError)
        assertTrue(provider.fetchSoftwareBitmap384("auth") is ThumbnailDecodeResult.AuthError)
        val rl = provider.fetchSoftwareBitmap384("rl")
        assertTrue(rl is ThumbnailDecodeResult.RateLimited)
        assertEquals(12L, (rl as ThumbnailDecodeResult.RateLimited).retryAfterSeconds)
        assertNotNull(diskCache)
    }
}
