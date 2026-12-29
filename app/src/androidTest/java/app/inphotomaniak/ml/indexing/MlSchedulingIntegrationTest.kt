package app.inphotomaniak.ml.indexing

import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.ModelManager
import app.inphotomaniak.ml.vector.GemmaTokenizer
import coil.disk.DiskCache
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import ai.onnxruntime.OrtSession
import java.io.File
import java.security.KeyStore
import java.util.concurrent.TimeUnit

@RunWith(AndroidJUnit4::class)
class MlSchedulingIntegrationTest {

    private lateinit var context: Context
    private val testDbName = "test_sched_ml_index.db"
    private val testPrefsName = "test_sched_ml_keys"
    private val testKeyAlias = "test_sched_ml_db_key"
    private lateinit var db: EncryptedMlIndexDb
    private lateinit var workManager: WorkManager

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        cleanupDb()
        db = EncryptedMlIndexDb(context, testKeyAlias, testDbName, testPrefsName)
        workManager = WorkManager.getInstance(context)
        workManager.cancelUniqueWork(MlChunkWorker.WORK_NAME)
        workManager.cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
        MlIndexingRuntimeRegistry.clear()
    }

    @After
    fun tearDown() {
        MlIndexingRuntimeRegistry.clear()
        workManager.cancelUniqueWork(MlChunkWorker.WORK_NAME)
        workManager.cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
        runCatching { db.resetWipeLatch() }
        runCatching { db.closeAndDeleteAllFiles() }
        cleanupDb()
    }

    private fun cleanupDb() {
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { File(dbFile.absolutePath + it).delete() }
        context.deleteSharedPreferences(testPrefsName)
        runCatching {
            val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            if (ks.containsAlias(testKeyAlias)) ks.deleteEntry(testKeyAlias)
        }
    }

    @Test
    fun uniqueWorkKeepAndAppendOrReplaceRespectConstraints() {
        val initial = MlChunkWorker.buildChunkRequest()
        assertTrue(initial.workSpec.constraints.requiresCharging())
        assertTrue(initial.workSpec.constraints.requiresBatteryNotLow())
        assertEquals(NetworkType.UNMETERED, initial.workSpec.constraints.requiredNetworkType)

        MlChunkWorker.enqueueDefaultChargingWork(workManager)
        val firstInfos = workManager.getWorkInfosForUniqueWork(MlChunkWorker.WORK_NAME).get()
        assertEquals(1, firstInfos.size)
        val firstId = firstInfos.first().id

        // KEEP must keep the exact same work request ID.
        MlChunkWorker.enqueueDefaultChargingWork(workManager)
        val keepInfos = workManager.getWorkInfosForUniqueWork(MlChunkWorker.WORK_NAME).get()
        assertEquals(1, keepInfos.size)
        assertEquals(firstId, keepInfos.first().id)

        // APPEND_OR_REPLACE queues continuation work.
        MlChunkWorker.enqueueContinuationWork(workManager)
        val afterAppend = workManager.getWorkInfosForUniqueWork(MlChunkWorker.WORK_NAME).get()
        assertTrue(afterAppend.size >= 1)
        assertNotEquals(0, afterAppend.count { !it.state.isFinished })

        // Expedited fallback request must be marked expedited.
        val expedited = MlChunkWorker.buildExpeditedFallbackRequest()
        assertTrue(expedited.workSpec.expedited)
    }

    @Test
    fun cancelledGuardPreventsContinuationReEnqueue() {
        val more = ChunkOutcome.MorePending(processedInChunk = 20, indexedCount = 20, totalCount = 40)
        assertTrue(MlChunkWorker.shouldEnqueueContinuation(more, isStopped = false, isCancelled = false))
        assertFalse(MlChunkWorker.shouldEnqueueContinuation(more, isStopped = true, isCancelled = false))
        assertFalse(MlChunkWorker.shouldEnqueueContinuation(more, isStopped = false, isCancelled = true))
        assertFalse(
            MlChunkWorker.shouldEnqueueContinuation(
                ChunkOutcome.Completed(20, 40, 40),
                isStopped = false,
                isCancelled = false,
            ),
        )
        assertFalse(
            MlChunkWorker.shouldEnqueueContinuation(
                ChunkOutcome.Retry(PauseReason.THERMAL, 0),
                isStopped = false,
                isCancelled = false,
            ),
        )
    }

    @Test
    fun sqlCipherStoreUsesApi26SafeIsNotNullComparisonAndClearsPauseReason() = runBlocking {
        db.setSchemaMeta(MlDbIndexingStore.META_ACTIVE_GEO_VER, "geo-v1")
        db.setSchemaMeta(MlDbIndexingStore.META_ACTIVE_FACE_VER, "face-v1")
        db.reconcileAndUpsertAssets(
            listOf(
                HostMediaAsset("a", "e1", 1000L, 46.5, 6.6, "image/jpeg"),
                HostMediaAsset("b", "e2", null, 46.5, 6.6, "image/jpeg"),
                HostMediaAsset("c", "e3", 2000L, 46.5, 6.6, "image/jpeg"),
            ),
        )
        db.saveCheckpoint(CheckpointRow("GEO", 0, "PAUSED", PauseReason.THERMAL, 1L))

        val store = MlDbIndexingStore(
            mlIndexDb = db,
            isPackInstalled = { pack -> pack == ModelPackId.GEONAMES_CITIES5000 },
        )
        val active = store.getActiveVersions()
        assertEquals("geo-v1", active.geoDbVer)
        assertNull("Uninstalled FACE pack must not be selected", active.faceModelVer)

        val pending = store.selectNextPendingBatch(active, 10)
        assertEquals(listOf("c", "a", "b"), pending.map { it.fileId })

        store.clearPauseReasonsOnCommit(active, processedCount = 1, nowMs = 5000L)
        assertNull(db.getCheckpoint("GEO")?.pauseReason)
        assertEquals("RUNNING", db.getCheckpoint("GEO")?.status)
    }

    @Test
    fun actionReceiverDispatchesPauseAndCancel() {
        var paused = 0
        var cancelled = 0
        val fakeOrch = object : MlIndexingOrchestrator {
            override val isIndexing: StateFlow<Boolean> = MutableStateFlow(false)
            override fun isCancelled(): Boolean = cancelled > 0
            override fun scheduleDefaultChargingWork() = Unit
            override fun startIndexNow(allowMetered: Boolean) = Unit
            override fun pauseManually() { paused++ }
            override fun cancelIndexing() { cancelled++ }
            override suspend fun clearMlIndex() = Unit
            override suspend fun cancelAllAndWipeOnSignOut() = Unit
        }
        MlIndexingRuntimeRegistry.orchestrator = fakeOrch

        val receiver = MlIndexingActionReceiver()
        receiver.onReceive(context, Intent(MlIndexingNotifications.ACTION_PAUSE_ML))
        receiver.onReceive(context, Intent(MlIndexingNotifications.ACTION_CANCEL_ML))

        assertEquals(1, paused)
        assertEquals(1, cancelled)
    }

    @Test
    fun jobServiceStopAndLegacyWatchdogExitUnder2Seconds() = runBlocking {
        var unloadCount = 0
        val fakeCoord = object : InferenceSessionCoordinator {
            override val activeBackend: StateFlow<ExecutionBackend> =
                MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
            override suspend fun <T> withFaceSessions(block: suspend (OrtSession, OrtSession) -> T): T = error("unused")
            override suspend fun <T> withSigLipVisionSession(block: suspend (OrtSession) -> T): T = error("unused")
            override suspend fun <T> withSigLipTextSession(block: suspend (OrtSession, GemmaTokenizer) -> T): T = error("unused")
            override suspend fun unloadAll() { unloadCount++ }
        }
        val fakeBridge = object : PhotoManiakHostBridge {
            override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
            override suspend fun getArchivedFileIds(): Set<String> = emptySet()
            override fun coilThumbnailCacheKey(fileId: String): String = ""
            override fun coilDiskCache(): DiskCache? = null
            override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                ThumbnailFetchResult.TransientError(500, "unused")
            override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
        }
        assertEquals(20L * 60_000L, MlLegacyIndexService.WATCHDOG_TIMEOUT_MS)

        // Verify legacy watchdog timeout exits cleanly under 2 s and runs cleanup.
        var watchdogTriggered = false
        val startLegacy = System.currentTimeMillis()
        MlLegacyIndexService.runWithWatchdog(
            timeoutMs = 150L,
            work = {
                delay(10_000L)
            },
            onCleanup = { timedOut ->
                watchdogTriggered = timedOut
                fakeCoord.unloadAll()
            },
        )
        val elapsedLegacy = System.currentTimeMillis() - startLegacy
        assertTrue("Expected watchdog timeout flag", watchdogTriggered)
        assertTrue("Legacy watchdog stop took ${elapsedLegacy}ms >= 2000ms", elapsedLegacy < 2000L)
        assertEquals(1, unloadCount)

        // Verify UIDT JobService stop helper exits cleanly under 2 s.
        val jobService = MlIndexNowJobService()
        val startJob = System.currentTimeMillis()
        val jobStopped = jobService.stopAndFlushForTest(
            work = { delay(10_000L) },
            onCleanup = { fakeCoord.unloadAll() },
            timeoutMs = 1800L,
        )
        val elapsedJob = System.currentTimeMillis() - startJob
        assertTrue(jobStopped)
        assertTrue("Job stop took ${elapsedJob}ms >= 2000ms", elapsedJob < 2000L)
        assertEquals(2, unloadCount)
        assertNotEquals(null, fakeBridge)
    }

    @Test
    fun realChunkWorkerExecutesDoWorkAndMarksCompleted() {
        val prefs = app.inphotomaniak.ml.prefs.MlPreferences(context)
        val prevEnabled = prefs.mlEnabled
        prefs.mlEnabled = true
        try {
            db.setSchemaMeta(MlDbIndexingStore.META_ACTIVE_GEO_VER, "geo-v1")
            val fakeCoord = object : InferenceSessionCoordinator {
                override val activeBackend: StateFlow<ExecutionBackend> =
                    MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
                override suspend fun <T> withFaceSessions(block: suspend (OrtSession, OrtSession) -> T): T = error("unused")
                override suspend fun <T> withSigLipVisionSession(block: suspend (OrtSession) -> T): T = error("unused")
                override suspend fun <T> withSigLipTextSession(block: suspend (OrtSession, GemmaTokenizer) -> T): T = error("unused")
                override suspend fun unloadAll() = Unit
            }
            val fakeBridge = object : PhotoManiakHostBridge {
                override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = listOf(
                    HostMediaAsset("geo1", "etag1", 1000L, 46.5, 6.6, "image/jpeg"),
                )
                override suspend fun getArchivedFileIds(): Set<String> = emptySet()
                override fun coilThumbnailCacheKey(fileId: String): String = ""
                override fun coilDiskCache(): DiskCache? = null
                override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                    ThumbnailFetchResult.TransientError(500, "unused")
                override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
            }
            val store = MlDbIndexingStore(
                mlIndexDb = db,
                isPackInstalled = { pack -> pack == ModelPackId.GEONAMES_CITIES5000 },
            )
            var cancelled = false
            MlIndexingRuntimeRegistry.orchestrator = object : MlIndexingOrchestrator {
                override val isIndexing: StateFlow<Boolean> = MutableStateFlow(false)
                override fun isCancelled(): Boolean = cancelled
                override fun scheduleDefaultChargingWork() = Unit
                override fun startIndexNow(allowMetered: Boolean) = Unit
                override fun pauseManually() { cancelled = true }
                override fun cancelIndexing() { cancelled = true }
                override suspend fun clearMlIndex() = Unit
                override suspend fun cancelAllAndWipeOnSignOut() = Unit
            }
            MlIndexingRuntimeRegistry.runner = MlIndexingRunner(
                hostBridge = fakeBridge,
                store = store,
                thumbnailProvider = DefaultThumbnailProvider(fakeBridge),
                guard = object : ThermalAndMemoryGuard {
                    override fun checkCanContinue(): GuardCheckResult = GuardCheckResult(allowed = true)
                },
                facePipeline = null,
                faceClusterEngine = null,
                semanticSearchEngine = null,
                offlineGeocoder = null,
                coordinator = fakeCoord,
            )

            val request = OneTimeWorkRequestBuilder<MlChunkWorker>().build()
            workManager.enqueue(request).result.get(5, TimeUnit.SECONDS)

            val deadline = System.currentTimeMillis() + 10_000L
            var info = workManager.getWorkInfoById(request.id).get(5, TimeUnit.SECONDS)
            while (info != null && !info.state.isFinished && System.currentTimeMillis() < deadline) {
                Thread.sleep(50L)
                info = workManager.getWorkInfoById(request.id).get(5, TimeUnit.SECONDS)
            }
            assertEquals(WorkInfo.State.SUCCEEDED, info?.state)
            assertEquals("COMPLETED", db.getCheckpoint(MlIndexingRunner.PIPELINE_GEO)?.status)
        } finally {
            prefs.mlEnabled = prevEnabled
        }
    }

    @Test
    fun indexNowOfflineFallsBackToExpeditedWorkAndServiceLifecycleHooksAreSafe() {
        val prefs = app.inphotomaniak.ml.prefs.MlPreferences(context)
        val prevEnabled = prefs.mlEnabled
        prefs.mlEnabled = true
        try {
            val offlineContext = object : ContextWrapper(context) {
                override fun getSystemService(name: String): Any? =
                    if (name == Context.CONNECTIVITY_SERVICE) null else super.getSystemService(name)
            }
            val fakeCoord = object : InferenceSessionCoordinator {
                override val activeBackend: StateFlow<ExecutionBackend> =
                    MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
                override suspend fun <T> withFaceSessions(block: suspend (OrtSession, OrtSession) -> T): T = error("unused")
                override suspend fun <T> withSigLipVisionSession(block: suspend (OrtSession) -> T): T = error("unused")
                override suspend fun <T> withSigLipTextSession(block: suspend (OrtSession, GemmaTokenizer) -> T): T = error("unused")
                override suspend fun unloadAll() = Unit
            }
            val fakeModelManager = object : ModelManager {
                override val packStates: StateFlow<Map<ModelPackId, PackDownloadState>> = MutableStateFlow(emptyMap())
                override fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId =
                    ModelArtifactId.SIGLIP2_TEXT_INT8
                override suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit> =
                    Result.success(Unit)
                override suspend fun commitUpgradeAndReindex(packId: ModelPackId) = Unit
                override fun pauseDownload(packId: ModelPackId) = Unit
                override fun cancelDownload(packId: ModelPackId) = Unit
                override suspend fun cancelAndAwaitAllDownloads() = Unit
                override suspend fun deletePack(packId: ModelPackId) = Unit
                override fun installedFile(id: ModelArtifactId, version: String?): File? = null
            }

            val orchestrator = DefaultMlIndexingOrchestrator(
                context = offlineContext,
                mlIndexDb = db,
                modelManager = fakeModelManager,
                coordinator = fakeCoord,
                sdkInt = 34,
            )
            orchestrator.startIndexNow(allowMetered = false)

            val expeditedInfos = workManager.getWorkInfosForUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
                .get(5, TimeUnit.SECONDS)
            assertTrue("Expected offline startIndexNow to enqueue expedited fallback work", expeditedInfos.isNotEmpty())
            workManager.cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)

            // Verify lifecycle hooks on MlLegacyIndexService and MlIndexNowJobService do not crash.
            val legacyService = MlLegacyIndexService()
            assertNull(legacyService.onBind(null))
            legacyService.onDestroy()

            val jobService = MlIndexNowJobService()
            jobService.onDestroy()
        } finally {
            prefs.mlEnabled = prevEnabled
        }
    }
}
