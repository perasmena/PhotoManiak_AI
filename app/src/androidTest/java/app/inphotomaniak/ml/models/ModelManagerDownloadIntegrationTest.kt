package app.inphotomaniak.ml.models

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.DriveClient
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadStatus
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.File
import java.net.InetAddress
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.GZIPOutputStream

@RunWith(AndroidJUnit4::class)
class ModelManagerDownloadIntegrationTest {

    private lateinit var testRoot: File
    private lateinit var modelsRoot: File
    private lateinit var downloadsCache: File
    private lateinit var server: MockWebServer
    private lateinit var tlsClient: OkHttpClient
    private lateinit var db: EncryptedMlIndexDb

    @Before
    fun setUp() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        testRoot = File(ctx.cacheDir, "mm_dl_test_${System.nanoTime()}").apply { mkdirs() }
        modelsRoot = File(testRoot, "ml_models").apply { mkdirs() }
        downloadsCache = File(testRoot, "ml_downloads").apply { mkdirs() }

        val localhost = InetAddress.getByName("127.0.0.1").canonicalHostName
        val serverCert = HeldCertificate.Builder()
            .addSubjectAlternativeName("localhost")
            .addSubjectAlternativeName("127.0.0.1")
            .addSubjectAlternativeName(localhost)
            .build()
        val serverCerts = HandshakeCertificates.Builder()
            .heldCertificate(serverCert)
            .build()
        val clientCerts = HandshakeCertificates.Builder()
            .addTrustedCertificate(serverCert.certificate)
            .build()

        server = MockWebServer()
        server.useHttps(serverCerts.sslSocketFactory(), false)
        server.start()

        tlsClient = DriveClient.createMlDownloadHttp { builder ->
            builder.sslSocketFactory(clientCerts.sslSocketFactory(), clientCerts.trustManager)
        }

        val suffix = System.nanoTime().toString()
        db = EncryptedMlIndexDb(
            context = ctx,
            keyAlias = "mm_test_key_$suffix",
            dbName = "mm_test_$suffix.db",
            prefsName = "mm_test_prefs_$suffix",
        )
    }

    @After
    fun tearDown() {
        runCatching { db.closeAndDeleteAllFiles() }
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        ctx.deleteSharedPreferences("mm_test_prefs")
        runCatching { server.shutdown() }
        testRoot.deleteRecursively()
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun gzip(bytes: ByteArray): ByteArray {
        val baos = ByteArrayOutputStream()
        GZIPOutputStream(baos).use { it.write(bytes) }
        return baos.toByteArray()
    }

    private fun rawSpec(
        id: ModelArtifactId,
        packId: ModelPackId,
        version: String,
        bytes: ByteArray,
        fileName: String,
        path: String = "/$fileName",
        shaHex: String = sha256(bytes),
    ) = ModelArtifactSpec(
        id = id,
        packId = packId,
        version = version,
        httpsUrl = server.url(path).toString(),
        sha256Hex = shaHex,
        isGzipped = false,
        compressedBytes = bytes.size.toLong(),
        uncompressedBytes = bytes.size.toLong(),
        relativeFileName = fileName,
    )

    private fun createManager(
        specs: Map<ModelArtifactId, ModelArtifactSpec>,
        freeSpaceBytes: Long = 1024L * 1024 * 1024,
        maxCompressedBytes: Long = ModelManifest.MAX_COMPRESSED_BYTES,
        isMetered: () -> Boolean = { false },
        networkMonitorFactory: ((onMetered: () -> Unit) -> Closeable)? = { Closeable {} },
        ramBytes: Long = 6L * 1024 * 1024 * 1024,
        isArm64: Boolean = true,
        onStopIndexing: suspend () -> Unit = {},
        onUnloadAll: suspend () -> Unit = {},
    ): DefaultModelManager {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        return DefaultModelManager(
            context = ctx,
            modelsRoot = modelsRoot,
            downloadsCacheDir = downloadsCache,
            httpClient = tlsClient,
            mlIndexDb = db,
            specProvider = { id -> specs[id] ?: ModelManifest.specFor(id) },
            ramBytesProvider = { ramBytes },
            isArm64Provider = { isArm64 },
            freeSpaceProvider = { freeSpaceBytes },
            isMeteredProvider = isMetered,
            onStopIndexing = onStopIndexing,
            onUnloadAll = onUnloadAll,
            maxCompressedBytes = maxCompressedBytes,
            networkMonitorFactory = networkMonitorFactory,
        )
    }

    @Test
    fun range206ResumesExistingPartAnd200RestartsCleanly() = runBlocking {
        val geoBytes = "GeoNames test database payload 0123456789ABCDEF".repeat(16).toByteArray()
        val spec = rawSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            bytes = geoBytes,
            fileName = "geonames_cities5000.db",
        )
        val manager = createManager(mapOf(spec.id to spec))

        // Seed partial download + ETag for 206 resume.
        val prefixLen = 100
        val partFile = File(downloadsCache, "${spec.id.name.lowercase(Locale.ROOT)}.part")
        val etagFile = File(downloadsCache, "${spec.id.name.lowercase(Locale.ROOT)}.etag")
        partFile.writeBytes(geoBytes.copyOfRange(0, prefixLen))
        etagFile.writeText("\"etag-v1\"")

        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("ETag", "\"etag-v1\"")
                .setBody(Buffer().write(geoBytes.copyOfRange(prefixLen, geoBytes.size))),
        )

        val resumeResult = manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue("Expected 206 resume success, got $resumeResult", resumeResult.isSuccess)
        val req1 = server.takeRequest()
        assertEquals("bytes=$prefixLen-", req1.getHeader("Range"))
        assertEquals("\"etag-v1\"", req1.getHeader("If-Range"))
        val installed1 = manager.installedFile(spec.id)
        assertNotNull(installed1)
        assertArrayEquals(geoBytes, installed1!!.readBytes())
        assertEquals(PackDownloadStatus.INSTALLED, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)

        // Delete installed file, re-seed stale partial, and verify HTTP 200 restarts from 0 cleanly.
        manager.deletePack(ModelPackId.GEONAMES_CITIES5000)
        partFile.writeBytes("CORRUPT_STALE_PREFIX".toByteArray())
        etagFile.writeText("\"etag-old\"")
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setHeader("ETag", "\"etag-new\"")
                .setBody(Buffer().write(geoBytes)),
        )

        val restartResult = manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue("Expected 200 restart success, got $restartResult", restartResult.isSuccess)
        val req2 = server.takeRequest()
        assertEquals("bytes=20-", req2.getHeader("Range"))
        assertEquals("\"etag-old\"", req2.getHeader("If-Range"))
        assertArrayEquals(geoBytes, manager.installedFile(spec.id)!!.readBytes())
    }

    @Test
    fun chunkedResponseExceedingMaxCompressedBytesAbortsAndDeletesPart() = runBlocking {
        val payload = ByteArray(4096) { (it % 127).toByte() }
        val spec = rawSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            bytes = payload,
            fileName = "geonames_cities5000.db",
        )
        // Use small maxCompressedBytes (1024) for fast deterministic test execution.
        val manager = createManager(mapOf(spec.id to spec), maxCompressedBytes = 1024L)
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setChunkedBody(Buffer().write(payload), 256),
        )

        val result = manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue("Expected failure on oversized chunked stream", result.isFailure)
        assertEquals(PackDownloadStatus.ERROR, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
        val partFile = File(downloadsCache, "${spec.id.name.lowercase(Locale.ROOT)}.part")
        assertFalse("Expected .part deleted after cap abort", partFile.exists())
        assertNull(manager.installedFile(spec.id))
    }

    @Test
    fun gzipBombExceedingUncompressedBytesAbortsAndDeletesPart() = runBlocking {
        val bombRaw = ByteArray(20_000) { 'A'.code.toByte() }
        val bombGz = gzip(bombRaw)
        val spec = ModelArtifactSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            httpsUrl = server.url("/geo.db.gz").toString(),
            sha256Hex = sha256(bombRaw),
            isGzipped = true,
            compressedBytes = bombGz.size.toLong(),
            uncompressedBytes = 1024L, // Declared cap far smaller than actual 20 KB uncompressed payload
            relativeFileName = "geonames_cities5000.db",
        )
        val manager = createManager(mapOf(spec.id to spec))
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(bombGz)))

        val result = manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue("Expected failure on gzip bomb", result.isFailure)
        assertEquals(PackDownloadStatus.ERROR, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
        assertFalse(File(downloadsCache, "${spec.id.name.lowercase(Locale.ROOT)}.part").exists())
        assertFalse(File(downloadsCache, "${spec.id.name.lowercase(Locale.ROOT)}.tmp").exists())
        assertNull(manager.installedFile(spec.id))
    }

    @Test
    fun insufficientHeadroomFailsBeforeHttpGet() = runBlocking {
        val payload = ByteArray(4096) { 1 }
        val spec = rawSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            bytes = payload,
            fileName = "geonames_cities5000.db",
        )
        val manager = createManager(mapOf(spec.id to spec), freeSpaceBytes = 1024L)
        val result = manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue(result.isFailure)
        assertEquals("Must not hit network when disk headroom insufficient", 0, server.requestCount)
        assertEquals(PackDownloadStatus.ERROR, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
    }

    @Test
    fun wrongSha256PreservesPreviousInstalledVersionAndDeletesPart() = runBlocking {
        val v1Bytes = "valid-v1-geo".toByteArray()
        val v2Bytes = "corrupted-v2-geo".toByteArray()
        val specRef = AtomicReference(
            rawSpec(ModelArtifactId.GEONAMES_CITIES5000_DB, ModelPackId.GEONAMES_CITIES5000, "v1", v1Bytes, "geonames_cities5000.db"),
        )
        val dynamicManager = DefaultModelManager(
            context = InstrumentationRegistry.getInstrumentation().targetContext,
            modelsRoot = modelsRoot,
            downloadsCacheDir = downloadsCache,
            httpClient = tlsClient,
            mlIndexDb = db,
            specProvider = { specRef.get() },
            ramBytesProvider = { 6L * 1024 * 1024 * 1024 },
            isArm64Provider = { true },
            freeSpaceProvider = { 1024L * 1024 * 1024 },
            isMeteredProvider = { false },
            networkMonitorFactory = { Closeable {} },
        )

        // Install v1
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(v1Bytes)))
        assertTrue(dynamicManager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false).isSuccess)
        assertEquals("v1", db.getSchemaMeta("active_geo_db_ver"))

        // Attempt v2 with wrong SHA-256
        specRef.set(
            rawSpec(
                id = ModelArtifactId.GEONAMES_CITIES5000_DB,
                packId = ModelPackId.GEONAMES_CITIES5000,
                version = "v2",
                bytes = v2Bytes,
                fileName = "geonames_cities5000.db",
                shaHex = "f".repeat(64),
            ),
        )
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(v2Bytes)))
        val badResult = dynamicManager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        assertTrue(badResult.isFailure)
        assertEquals(PackDownloadStatus.ERROR, dynamicManager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
        assertFalse(File(downloadsCache, "${ModelArtifactId.GEONAMES_CITIES5000_DB.name.lowercase(Locale.ROOT)}.part").exists())

        // v1 must remain installed and active!
        assertEquals("v1", db.getSchemaMeta("active_geo_db_ver"))
        assertArrayEquals(v1Bytes, dynamicManager.installedFile(ModelArtifactId.GEONAMES_CITIES5000_DB)!!.readBytes())
        assertNull(dynamicManager.installedFile(ModelArtifactId.GEONAMES_CITIES5000_DB, version = "v2"))
    }

    @Test
    fun meteredHandoffCancelsDownloadImmediatelyAndCancelAndAwaitWaitsForSocket() = runBlocking {
        val payload = ByteArray(1024 * 64) { 7 }
        val spec = rawSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            bytes = payload,
            fileName = "geonames_cities5000.db",
        )
        val startedLatch = CountDownLatch(1)
        val meteredTrigger = AtomicReference<(() -> Unit)?>(null)
        val manager = createManager(
            specs = mapOf(spec.id to spec),
            networkMonitorFactory = { cb ->
                meteredTrigger.set(cb)
                Closeable {}
            },
        )
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                startedLatch.countDown()
                return MockResponse()
                    .setResponseCode(200)
                    .setBody(Buffer().write(payload))
                    .throttleBody(1024, 200, TimeUnit.MILLISECONDS)
            }
        }

        val job1 = async(kotlinx.coroutines.Dispatchers.IO) {
            manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = false)
        }
        assertTrue(startedLatch.await(5, TimeUnit.SECONDS))
        delay(50)
        meteredTrigger.get()?.invoke()
        val res1 = job1.await()
        assertTrue("Expected failure on metered handoff", res1.isFailure)
        assertEquals(PackDownloadStatus.PAUSED, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)

        // Now test cancelAndAwaitAllDownloads() blocks until socket teardown completes.
        val startedLatch2 = CountDownLatch(1)
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                startedLatch2.countDown()
                return MockResponse()
                    .setResponseCode(200)
                    .setBody(Buffer().write(payload))
                    .throttleBody(512, 200, TimeUnit.MILLISECONDS)
            }
        }
        val job2 = async(kotlinx.coroutines.Dispatchers.IO) {
            manager.downloadPack(ModelPackId.GEONAMES_CITIES5000, allowMetered = true)
        }
        assertTrue(startedLatch2.await(5, TimeUnit.SECONDS))
        delay(50)
        manager.cancelAndAwaitAllDownloads()
        val res2 = job2.await()
        assertTrue(res2.isFailure)
        assertEquals(PackDownloadStatus.NOT_INSTALLED, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
    }

    @Test
    fun commitUpgradeAndReindexKeepsV1ActiveUntilCommittedAndDeletesSupersededSlot() = runBlocking {
        val yunetV1 = "yunet-v1".toByteArray()
        val sfaceV1 = "sface-v1".toByteArray()
        val yunetV2 = "yunet-v2".toByteArray()
        val sfaceV2 = "sface-v2".toByteArray()
        val versionRef = AtomicReference("v1")
        val stopCalled = AtomicBoolean(false)
        val unloadCalled = AtomicBoolean(false)

        val manager = DefaultModelManager(
            context = InstrumentationRegistry.getInstrumentation().targetContext,
            modelsRoot = modelsRoot,
            downloadsCacheDir = downloadsCache,
            httpClient = tlsClient,
            mlIndexDb = db,
            specProvider = { id ->
                val v = versionRef.get()
                when (id) {
                    ModelArtifactId.YUNET_2023MAR ->
                        rawSpec(id, ModelPackId.FACE_PACK, v, if (v == "v1") yunetV1 else yunetV2, "yunet.onnx", "/yunet-$v.onnx")
                    ModelArtifactId.SFACE_2021DEC_INT8 ->
                        rawSpec(id, ModelPackId.FACE_PACK, v, if (v == "v1") sfaceV1 else sfaceV2, "sface.onnx", "/sface-$v.onnx")
                    else -> ModelManifest.specFor(id)
                }
            },
            ramBytesProvider = { 6L * 1024 * 1024 * 1024 },
            isArm64Provider = { true },
            freeSpaceProvider = { 1024L * 1024 * 1024 },
            isMeteredProvider = { false },
            onStopIndexing = { stopCalled.set(true) },
            onUnloadAll = { unloadCalled.set(true) },
            networkMonitorFactory = { Closeable {} },
        )

        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val body = when (request.path) {
                    "/yunet-v1.onnx" -> yunetV1
                    "/sface-v1.onnx" -> sfaceV1
                    "/yunet-v2.onnx" -> yunetV2
                    "/sface-v2.onnx" -> sfaceV2
                    else -> return MockResponse().setResponseCode(404)
                }
                return MockResponse().setResponseCode(200).setBody(Buffer().write(body))
            }
        }

        // Install v1 -> becomes active immediately
        assertTrue(manager.downloadPack(ModelPackId.FACE_PACK, allowMetered = false).isSuccess)
        assertEquals("v1", db.getSchemaMeta("active_face_model_ver"))
        db.saveCheckpoint(CheckpointRow("FACE", 42, "COMPLETED", null, System.currentTimeMillis()))

        // Upgrade to v2 -> v1 MUST remain active until commitUpgradeAndReindex!
        versionRef.set("v2")
        assertTrue(manager.downloadPack(ModelPackId.FACE_PACK, allowMetered = false).isSuccess)
        assertEquals("v1", db.getSchemaMeta("active_face_model_ver"))
        assertArrayEquals(yunetV1, manager.installedFile(ModelArtifactId.YUNET_2023MAR)!!.readBytes())
        assertArrayEquals(yunetV2, manager.installedFile(ModelArtifactId.YUNET_2023MAR, version = "v2")!!.readBytes())

        // Now commit upgrade
        manager.commitUpgradeAndReindex(ModelPackId.FACE_PACK)
        assertTrue(stopCalled.get())
        assertTrue(unloadCalled.get())
        assertEquals("v2", db.getSchemaMeta("active_face_model_ver"))
        assertNull("v1 slot must be deleted after commitUpgradeAndReindex", manager.installedFile(ModelArtifactId.YUNET_2023MAR, version = "v1"))
        assertArrayEquals(yunetV2, manager.installedFile(ModelArtifactId.YUNET_2023MAR)!!.readBytes())
        val cp = db.getCheckpoint("FACE")
        assertNotNull(cp)
        assertEquals("IDLE", cp!!.status)
        assertEquals(0, cp.processedCount)
    }

    @Test
    fun sigLip2PackDownloadsOnlySelectedTextArtifact() = runBlocking {
        val requestedPaths = mutableListOf<String>()
        val visionBytes = "vision-bytes".toByteArray()
        val q4Bytes = "q4-text-bytes".toByteArray()
        val int8Bytes = "int8-text-bytes".toByteArray()
        val tokBytes = "tok-bytes".toByteArray()

        val specs = mapOf(
            ModelArtifactId.SIGLIP2_VISION_INT8 to rawSpec(ModelArtifactId.SIGLIP2_VISION_INT8, ModelPackId.SIGLIP2_PACK, "v1", visionBytes, "vision.onnx", "/vision.onnx"),
            ModelArtifactId.SIGLIP2_TEXT_Q4 to rawSpec(ModelArtifactId.SIGLIP2_TEXT_Q4, ModelPackId.SIGLIP2_PACK, "v1", q4Bytes, "text_q4.onnx", "/text_q4.onnx"),
            ModelArtifactId.SIGLIP2_TEXT_INT8 to rawSpec(ModelArtifactId.SIGLIP2_TEXT_INT8, ModelPackId.SIGLIP2_PACK, "v1", int8Bytes, "text_int8.onnx", "/text_int8.onnx"),
            ModelArtifactId.SIGLIP2_TOKENIZER_MODEL to rawSpec(ModelArtifactId.SIGLIP2_TOKENIZER_MODEL, ModelPackId.SIGLIP2_PACK, "v1", tokBytes, "tokenizer.model", "/tokenizer.model"),
        )
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                requestedPaths += request.path.orEmpty()
                val body = when (request.path) {
                    "/vision.onnx" -> visionBytes
                    "/text_q4.onnx" -> q4Bytes
                    "/text_int8.onnx" -> int8Bytes
                    "/tokenizer.model" -> tokBytes
                    else -> return MockResponse().setResponseCode(404)
                }
                return MockResponse().setResponseCode(200).setBody(Buffer().write(body))
            }
        }

        val manager = createManager(specs = specs, ramBytes = 6L * 1024 * 1024 * 1024, isArm64 = true)
        assertTrue(manager.downloadPack(ModelPackId.SIGLIP2_PACK, allowMetered = false).isSuccess)
        assertTrue(requestedPaths.contains("/text_q4.onnx"))
        assertFalse("Must NOT download both Q4 and INT8 text models", requestedPaths.contains("/text_int8.onnx"))
        assertNotNull(manager.installedFile(ModelArtifactId.SIGLIP2_TEXT_Q4))
        assertNull(manager.installedFile(ModelArtifactId.SIGLIP2_TEXT_INT8))
    }
}
