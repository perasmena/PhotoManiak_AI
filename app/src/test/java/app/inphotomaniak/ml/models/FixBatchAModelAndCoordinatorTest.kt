package app.inphotomaniak.ml.models

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.SharedPreferences
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.OutdatedModelFlags
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus
import app.inphotomaniak.ml.indexing.MlLegacyIndexService
import app.inphotomaniak.ml.prefs.MlPreferences
import app.inphotomaniak.ml.ui.MlRuntime
import app.inphotomaniak.ml.vector.GemmaTokenizer
import app.inphotomaniak.ml.vector.TokenizerLoadException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class FixBatchAModelAndCoordinatorTest {

    @Test
    fun `disk scan initializes installed pack states without touching schema meta`() {
        val root = Files.createTempDirectory("mm_scan_test").toFile()
        val cache = Files.createTempDirectory("mm_scan_cache").toFile()
        try {
            val yunetSpec = ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR)
            val sfaceSpec = ModelManifest.specFor(ModelArtifactId.SFACE_2021DEC_INT8)
            val yunetFile = ModelManifest.versionedArtifactPath(root, yunetSpec)
            val sfaceFile = ModelManifest.versionedArtifactPath(root, sfaceSpec)
            yunetFile.parentFile!!.mkdirs()
            sfaceFile.parentFile!!.mkdirs()
            yunetFile.writeBytes(ByteArray(16))
            sfaceFile.writeBytes(ByteArray(16))

            val metaReads = AtomicInteger(0)
            val manager = DefaultModelManager(
                context = null,
                modelsRoot = root,
                downloadsCacheDir = cache,
                ramBytesProvider = { 8L * 1024 * 1024 * 1024 },
                isArm64Provider = { true },
                activeVersionProvider = {
                    metaReads.incrementAndGet()
                    null
                },
                activeVersionSetter = { _, _ -> },
            )

            assertEquals(0, metaReads.get())
            val faceState = manager.packStates.value[ModelPackId.FACE_PACK]
            assertNotNull(faceState)
            assertEquals(PackDownloadStatus.INSTALLED, faceState!!.status)
            val expectedTotal = yunetSpec.compressedBytes + sfaceSpec.compressedBytes
            assertEquals(expectedTotal, faceState.totalBytes)
            assertEquals(expectedTotal, faceState.bytesDownloaded)
            assertEquals(PackDownloadStatus.NOT_INSTALLED, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
        } finally {
            root.deleteRecursively()
            cache.deleteRecursively()
        }
    }

    @Test
    fun `seedMissingActiveVersionsForInstalledPacks populates pack and per-artifact keys`() {
        val root = Files.createTempDirectory("mm_seed_test").toFile()
        val cache = Files.createTempDirectory("mm_seed_cache").toFile()
        try {
            val yunetSpec = ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR)
            val sfaceSpec = ModelManifest.specFor(ModelArtifactId.SFACE_2021DEC_INT8)
            ModelManifest.versionedArtifactPath(root, yunetSpec).apply {
                parentFile!!.mkdirs()
                writeBytes(ByteArray(8))
            }
            ModelManifest.versionedArtifactPath(root, sfaceSpec).apply {
                parentFile!!.mkdirs()
                writeBytes(ByteArray(8))
            }
            val meta = LinkedHashMap<String, String>()
            val manager = DefaultModelManager(
                context = null,
                modelsRoot = root,
                downloadsCacheDir = cache,
                ramBytesProvider = { 8L * 1024 * 1024 * 1024 },
                isArm64Provider = { true },
                activeVersionProvider = { meta[it] },
                activeVersionSetter = { k, v -> meta[k] = v },
                activeVersionClearer = { meta.remove(it) },
            )

            manager.seedMissingActiveVersionsForInstalledPacks()
            assertEquals("face-v1", meta[DefaultModelManager.META_ACTIVE_FACE_VER])
            assertEquals("face-v1", meta[DefaultModelManager.activeArtifactMetaKey(ModelArtifactId.YUNET_2023MAR)])
            assertEquals("face-v1", meta[DefaultModelManager.activeArtifactMetaKey(ModelArtifactId.SFACE_2021DEC_INT8)])
            assertNull(meta[DefaultModelManager.META_ACTIVE_GEO_VER])
        } finally {
            root.deleteRecursively()
            cache.deleteRecursively()
        }
    }

    @Test
    fun `installedFile never falls through to staged v2 and stagedUpgradeVersion flags outdated`() {
        val root = Files.createTempDirectory("mm_stage_test").toFile()
        val cache = Files.createTempDirectory("mm_stage_cache").toFile()
        try {
            val yunetV2 = ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR).copy(version = "face-v2")
            val sfaceV2 = ModelManifest.specFor(ModelArtifactId.SFACE_2021DEC_INT8).copy(version = "face-v2")
            ModelManifest.versionedArtifactPath(root, yunetV2).apply {
                parentFile!!.mkdirs()
                writeBytes(ByteArray(8))
            }
            ModelManifest.versionedArtifactPath(root, sfaceV2).apply {
                parentFile!!.mkdirs()
                writeBytes(ByteArray(8))
            }

            val meta = mutableMapOf(
                DefaultModelManager.META_ACTIVE_FACE_VER to "face-v1",
                DefaultModelManager.activeArtifactMetaKey(ModelArtifactId.YUNET_2023MAR) to "face-v1",
                DefaultModelManager.activeArtifactMetaKey(ModelArtifactId.SFACE_2021DEC_INT8) to "face-v1",
            )
            val manager = DefaultModelManager(
                context = null,
                modelsRoot = root,
                downloadsCacheDir = cache,
                specProvider = { id ->
                    when (id) {
                        ModelArtifactId.YUNET_2023MAR -> yunetV2
                        ModelArtifactId.SFACE_2021DEC_INT8 -> sfaceV2
                        else -> ModelManifest.specFor(id)
                    }
                },
                ramBytesProvider = { 8L * 1024 * 1024 * 1024 },
                isArm64Provider = { true },
                activeVersionProvider = { meta[it] },
                activeVersionSetter = { k, v -> meta[k] = v },
                activeVersionClearer = { meta.remove(it) },
            )

            // Active v1 file is absent, staged v2 file exists -> must NOT fall through to v2.
            assertNull(manager.installedFile(ModelArtifactId.YUNET_2023MAR))
            assertNull(manager.installedFile(ModelArtifactId.SFACE_2021DEC_INT8))
            // Explicit version lookup still finds staged v2.
            assertNotNull(manager.installedFile(ModelArtifactId.YUNET_2023MAR, version = "face-v2"))

            assertEquals("face-v2", manager.stagedUpgradeVersion(ModelPackId.FACE_PACK))
            val flags = MlRuntime.combineOutdatedFlags(
                faceActive = "face-v1",
                semActive = null,
                geoActive = null,
                faceStaged = manager.stagedUpgradeVersion(ModelPackId.FACE_PACK),
                semStaged = null,
                geoStaged = null,
                vectorOutdated = OutdatedModelFlags(false, false, false),
            )
            assertTrue(flags.face)
            assertFalse(flags.semantic)
            assertFalse(flags.geo)
        } finally {
            root.deleteRecursively()
            cache.deleteRecursively()
        }
    }

    @Test
    fun `deletePack cancels awaits indexing unloads deletes files and clears active meta`() = runBlocking {
        val root = Files.createTempDirectory("mm_del_test").toFile()
        val cache = Files.createTempDirectory("mm_del_cache").toFile()
        try {
            val geoSpec = ModelManifest.specFor(ModelArtifactId.GEONAMES_CITIES5000_DB)
            val geoFile = ModelManifest.versionedArtifactPath(root, geoSpec).apply {
                parentFile!!.mkdirs()
                writeBytes(ByteArray(8))
            }
            val meta = mutableMapOf(
                DefaultModelManager.META_ACTIVE_GEO_VER to geoSpec.version,
                DefaultModelManager.activeArtifactMetaKey(ModelArtifactId.GEONAMES_CITIES5000_DB) to geoSpec.version,
            )
            val order = mutableListOf<String>()
            val stopCalled = AtomicBoolean(false)
            val manager = DefaultModelManager(
                context = null,
                modelsRoot = root,
                downloadsCacheDir = cache,
                ramBytesProvider = { 8L * 1024 * 1024 * 1024 },
                isArm64Provider = { true },
                onStopIndexing = { stopCalled.set(true) },
                onCancelAndAwaitIndexing = { order.add("cancel_await") },
                onUnloadAll = { order.add("unload") },
                activeVersionProvider = { meta[it] },
                activeVersionSetter = { k, v -> meta[k] = v },
                activeVersionClearer = { meta.remove(it) },
            )

            manager.deletePack(ModelPackId.GEONAMES_CITIES5000)

            assertFalse("deletePack must call onCancelAndAwaitIndexing, not legacy pause onStopIndexing", stopCalled.get())
            assertEquals(listOf("cancel_await", "unload"), order)
            assertFalse(geoFile.exists())
            assertTrue(meta.isEmpty())
            assertEquals(PackDownloadStatus.NOT_INSTALLED, manager.packStates.value[ModelPackId.GEONAMES_CITIES5000]?.status)
        } finally {
            root.deleteRecursively()
            cache.deleteRecursively()
        }
    }

    @Test
    fun `tokenizer corruption does not latch cpu fallback and marks pack error callback`() = runBlocking {
        val root = Files.createTempDirectory("coord_tok_test").toFile()
        try {
            val prefs = MlPreferences(InMemorySharedPreferences())
            val tokCorruptCalled = AtomicInteger(0)
            val dummyFile = File(root, "dummy.onnx").apply { writeBytes(ByteArray(4)) }
            val fakeMm = object : ModelManager {
                override val packStates: StateFlow<Map<ModelPackId, PackDownloadState>> = MutableStateFlow(emptyMap())
                override fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId =
                    ModelManifest.selectSigLipTextArtifact(totalDeviceRamBytes, isArm64)
                override suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit> = Result.success(Unit)
                override suspend fun commitUpgradeAndReindex(packId: ModelPackId) = Unit
                override fun pauseDownload(packId: ModelPackId) = Unit
                override fun cancelDownload(packId: ModelPackId) = Unit
                override suspend fun cancelAndAwaitAllDownloads() = Unit
                override suspend fun deletePack(packId: ModelPackId) = Unit
                override fun installedFile(id: ModelArtifactId, version: String?): File? = dummyFile
            }
            val tokCoordinator = DefaultInferenceSessionCoordinator(
                modelManager = fakeMm,
                mlPrefs = prefs,
                goldenSelfTest = object : GoldenSelfTest {
                    override suspend fun verifyFaceSession(yunet: OrtSession, sface: OrtSession) =
                        SelfTestResult(true, 1f, "ok")
                    override suspend fun verifySigLipVisionSession(vision: OrtSession) =
                        SelfTestResult(true, 1f, "ok")
                    override suspend fun verifySigLipTextSession(
                        text: OrtSession,
                        tokenizer: GemmaTokenizer,
                        textArtifact: ModelArtifactId,
                    ) = SelfTestResult(true, 1f, "ok")
                },
                tokenizerFactory = { throw TokenizerLoadException("corrupt tokenizer") },
                buildFingerprint = "unit-test:1",
                onTokenizerCorrupt = { tokCorruptCalled.incrementAndGet() },
            )
            val closed = AtomicBoolean(false)
            try {
                tokCoordinator.ensureWithSelfTestFallback(
                    isAlreadyLoaded = { false },
                    currentPair = { "session" },
                    load = { throw TokenizerLoadException("corrupt tokenizer.model") },
                    verify = { SelfTestResult(true, 1f, "ok") },
                    closeCurrent = { closed.set(true) },
                    isSelfTestPassed = { prefs.selftestPassedFpText == "unit-test:1" },
                    markSelfTestPassed = { prefs.selftestPassedFpText = "unit-test:1" },
                )
                fail("Expected TokenizerLoadException")
            } catch (_: TokenizerLoadException) {
                // expected
            }
            assertTrue(closed.get())
            assertEquals(1, tokCorruptCalled.get())
            assertEquals(ExecutionBackend.HARDWARE_ACCELERATED, tokCoordinator.activeBackend.value)
            assertNull(prefs.backendLatched)

            // Verify per-pipeline self-test fingerprints do not leak across pipelines.
            val faceVerifyCalls = AtomicInteger(0)
            val visionVerifyCalls = AtomicInteger(0)
            tokCoordinator.ensureWithSelfTestFallback(
                isAlreadyLoaded = { false },
                currentPair = { "face" },
                load = { "face" },
                verify = {
                    faceVerifyCalls.incrementAndGet()
                    SelfTestResult(true, 1f, "ok")
                },
                closeCurrent = {},
                isSelfTestPassed = { prefs.selftestPassedFpFace == "unit-test:1" },
                markSelfTestPassed = { prefs.selftestPassedFpFace = "unit-test:1" },
            )
            tokCoordinator.ensureWithSelfTestFallback(
                isAlreadyLoaded = { false },
                currentPair = { "vision" },
                load = { "vision" },
                verify = {
                    visionVerifyCalls.incrementAndGet()
                    SelfTestResult(true, 1f, "ok")
                },
                closeCurrent = {},
                isSelfTestPassed = { prefs.selftestPassedFpVision == "unit-test:1" },
                markSelfTestPassed = { prefs.selftestPassedFpVision = "unit-test:1" },
            )
            assertEquals(1, faceVerifyCalls.get())
            assertEquals(1, visionVerifyCalls.get())
            assertEquals("unit-test:1", prefs.selftestPassedFpFace)
            assertEquals("unit-test:1", prefs.selftestPassedFpVision)
            assertNull(prefs.selftestPassedFpText)

            val lowMemCoordinator = DefaultInferenceSessionCoordinator(
                modelManager = fakeMm,
                mlPrefs = prefs,
                goldenSelfTest = object : GoldenSelfTest {
                    override suspend fun verifyFaceSession(yunet: OrtSession, sface: OrtSession) =
                        SelfTestResult(true, 1f, "ok")
                    override suspend fun verifySigLipVisionSession(vision: OrtSession) =
                        SelfTestResult(true, 1f, "ok")
                    override suspend fun verifySigLipTextSession(
                        text: OrtSession,
                        tokenizer: GemmaTokenizer,
                        textArtifact: ModelArtifactId,
                    ) = SelfTestResult(true, 1f, "ok")
                },
                tokenizerFactory = { throw TokenizerLoadException("unused") },
                buildFingerprint = "unit-test:1",
                ramBytesProvider = { 6L * 1024 * 1024 * 1024 },
                availMemBytesProvider = { 100L * 1024 * 1024 }, // < 250 MiB
                isArm64Provider = { false }, // selects SIGLIP2_TEXT_INT8 on < 7 GiB RAM
                onTokenizerCorrupt = { tokCorruptCalled.incrementAndGet() },
            )
            try {
                lowMemCoordinator.withSigLipTextSession { _, _ -> Unit }
                fail("Expected IllegalStateException for low availMem")
            } catch (e: IllegalStateException) {
                assertTrue(e.message.orEmpty().contains("250 MiB"))
            }
            assertEquals(ExecutionBackend.HARDWARE_ACCELERATED, lowMemCoordinator.activeBackend.value)
            assertNull(prefs.backendLatched)
            assertEquals(1, tokCorruptCalled.get())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun `legacy watchdog sets stopRequested before cancel so runner exits cleanly`() = runBlocking {
        val stopFlag = AtomicBoolean(false)
        var cleanedUpTimedOut: Boolean? = null
        var cancelledMidWork = false

        MlLegacyIndexService.runWithWatchdog(
            timeoutMs = 80L,
            onRequestStop = { stopFlag.set(true) },
            work = {
                try {
                    while (!stopFlag.get()) {
                        delay(10L)
                    }
                } catch (_: kotlinx.coroutines.CancellationException) {
                    cancelledMidWork = true
                }
            },
            onCleanup = { timedOut ->
                cleanedUpTimedOut = timedOut
            },
        )

        assertTrue(stopFlag.get())
        assertFalse("Cooperative runner must exit at boundary without CancellationException", cancelledMidWork)
        assertEquals(true, cleanedUpTimedOut)
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val data = LinkedHashMap<String, Any?>()
        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? = (data[key] as? String) ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            (data[key] as? Set<String>)?.toMutableSet() ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = (data[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = (data[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = (data[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = (data[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private var clearAll = false
            override fun putString(k: String?, v: String?) = apply { if (k != null) pending[k] = v }
            override fun putStringSet(k: String?, v: MutableSet<String>?) = apply { if (k != null) pending[k] = v?.toSet() }
            override fun putInt(k: String?, v: Int) = apply { if (k != null) pending[k] = v }
            override fun putLong(k: String?, v: Long) = apply { if (k != null) pending[k] = v }
            override fun putFloat(k: String?, v: Float) = apply { if (k != null) pending[k] = v }
            override fun putBoolean(k: String?, v: Boolean) = apply { if (k != null) pending[k] = v }
            override fun remove(k: String?) = apply { if (k != null) pending[k] = null }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean {
                if (clearAll) data.clear()
                for ((k, v) in pending) if (v == null) data.remove(k) else data[k] = v
                return true
            }
            override fun apply() { commit() }
        }
        override fun registerOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        override fun unregisterOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
    }
}
