package app.inphotomaniak.ml.indexing

import android.graphics.Bitmap
import app.inphotomaniak.ml.face.DetectedFace
import app.inphotomaniak.ml.face.FaceClusterEngine
import app.inphotomaniak.ml.face.FacePipeline
import app.inphotomaniak.ml.face.UndoResult
import app.inphotomaniak.ml.geo.OfflineGeocoder
import app.inphotomaniak.ml.geo.PlaceMatch
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.vector.GemmaTokenizer
import app.inphotomaniak.ml.vector.QuantizedVector768
import app.inphotomaniak.ml.vector.SearchQuery
import app.inphotomaniak.ml.vector.SearchResultPage
import app.inphotomaniak.ml.vector.SemanticSearchEngine
import coil.disk.DiskCache
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import ai.onnxruntime.OrtSession

class MlRunnerBatchOrderTest {

    @Test
    fun pendingRowsOrderedByNullLastThenNewestCapturedThenFileIdAsc() {
        val rows = listOf(
            PendingMediaRow("b", "e", null, null, null, null, null, null),
            PendingMediaRow("c", "e", 100L, null, null, null, null, null),
            PendingMediaRow("a", "e", 200L, null, null, null, null, null),
            PendingMediaRow("z", "e", 200L, null, null, null, null, null),
            PendingMediaRow("a", "e", null, null, null, null, null, null),
        )
        val ordered = MlIndexingPolicy.orderPendingRows(rows).map { it.fileId to it.capturedMs }
        assertEquals(
            listOf(
                "a" to 200L,
                "z" to 200L,
                "c" to 100L,
                "a" to null,
                "b" to null,
            ),
            ordered,
        )
    }

    @Test
    fun rateLimitBudgetCheckRespects15sSafetyMargin() {
        val (sleepYes, waitYes) = MlIndexingPolicy.shouldSleepForRateLimit(
            remainingChunkMs = 25_000L,
            retryAfterSeconds = 10L,
        )
        assertTrue(sleepYes)
        assertEquals(10_000L, waitYes)

        val (sleepNo, waitNo) = MlIndexingPolicy.shouldSleepForRateLimit(
            remainingChunkMs = 24_999L,
            retryAfterSeconds = 10L,
        )
        assertFalse(sleepNo)
        assertEquals(10_000L, waitNo)

        val (sleepDefault, waitDefault) = MlIndexingPolicy.shouldSleepForRateLimit(
            remainingChunkMs = 30_000L,
            retryAfterSeconds = null,
        )
        assertTrue(sleepDefault)
        assertEquals(5_000L, waitDefault)
    }

    @Test
    fun indexedCountIsZeroWhenZeroPacksInstalled() {
        val rows = listOf(
            IndexedStatusRow("f1", "v1", "s1", "g1", skipReason = null),
            IndexedStatusRow("f2", "v1", "s1", "g1", skipReason = null),
        )
        val count = MlIndexingPolicy.computeIndexedCountFromRows(
            rows = rows,
            activeVersions = ActivePipelineVersions(null, null, null),
        )
        assertEquals(0, count)
    }

    @Test
    fun indexedCountMatchesOnlyActiveSchemaMetaVersionsAndIgnoresCorrupt() {
        val rows = listOf(
            IndexedStatusRow("f1", "face-v1", "sem-v1", null, skipReason = null),
            IndexedStatusRow("f2", "face-v2", "sem-v1", null, skipReason = null), // unconfirmed v2 mismatch
            IndexedStatusRow("f3", "face-v1", "sem-v1", null, skipReason = "CORRUPT"),
            IndexedStatusRow("f4", "face-v1", null, null, skipReason = null),
        )
        val count = MlIndexingPolicy.computeIndexedCountFromRows(
            rows = rows,
            activeVersions = ActivePipelineVersions("face-v1", "sem-v1", null),
        )
        assertEquals(1, count)
    }

    @Test
    fun rateLimitExceedingChunkBudgetReturnsRetryWithoutCorrupting() = runBlocking {
        val store = FakeStore(
            active = ActivePipelineVersions(null, null, "geo-v1"),
            rows = listOf(
                PendingMediaRow("f1", "e1", 100L, 46.5, 6.6, null, null, null),
            ),
        )
        val fakeThumb = FakeThumbnailProvider {
            ThumbnailDecodeResult.RateLimited(retryAfterSeconds = 60L)
        }
        val runner = makeRunner(
            store = store.copyWithActive(ActivePipelineVersions("face-v1", null, null)),
            thumbnailProvider = fakeThumb,
            facePipeline = FakeFacePipeline(),
            faceClusterEngine = FakeFaceClusterEngine(),
            clockMs = { 7L * 60_000L + 10_000L }, // only 50s remaining < 60s + 15s
        )
        val outcome = runner.runChunk(isStopped = { false }, enforceDeadline = true)
        assertTrue("Expected Retry, got $outcome", outcome is ChunkOutcome.Retry)
        assertTrue(store.corruptCalls.isEmpty())
    }

    @Test
    fun authErrorHaltsWithAuthErrorPauseReasonAndDoesNotMarkCorrupt() = runBlocking {
        val store = FakeStore(
            active = ActivePipelineVersions("face-v1", null, null),
            rows = listOf(PendingMediaRow("f1", "e1", 100L, null, null, null, null, null)),
        )
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.AuthError(401) },
            facePipeline = FakeFacePipeline(),
            faceClusterEngine = FakeFaceClusterEngine(),
        )
        val outcome = runner.runChunk(isStopped = { false })
        assertTrue(outcome is ChunkOutcome.Halted)
        assertEquals(PauseReason.AUTH_ERROR, (outcome as ChunkOutcome.Halted).pauseReason)
        assertTrue(store.corruptCalls.isEmpty())
        assertEquals(PauseReason.AUTH_ERROR, store.checkpoints["FACE"]?.pauseReason)
    }

    @Test
    fun transientFetchErrorNeverCallsMarkDecodeCorrupt() = runBlocking {
        val store = FakeStore(
            active = ActivePipelineVersions("face-v1", null, null),
            rows = listOf(PendingMediaRow("f1", "e1", 100L, null, null, null, null, null)),
        )
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider {
                ThumbnailDecodeResult.TransientError(503, "Service Unavailable")
            },
            facePipeline = FakeFacePipeline(),
            faceClusterEngine = FakeFaceClusterEngine(),
        )
        val outcome = runner.runChunk(isStopped = { false })
        assertTrue("Expected Retry, got $outcome", outcome is ChunkOutcome.Retry)
        assertTrue(store.corruptCalls.isEmpty())
    }

    @Test
    fun decodeCorruptCallsMarkDecodeCorrupt() = runBlocking {
        val store = FakeStore(
            active = ActivePipelineVersions("face-v1", null, null),
            rows = listOf(PendingMediaRow("f1", "e1", 100L, null, null, null, null, null)),
        )
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider {
                ThumbnailDecodeResult.DecodeCorrupt("BAD_JPEG")
            },
            facePipeline = FakeFacePipeline(),
            faceClusterEngine = FakeFaceClusterEngine(),
        )
        val outcome = runner.runChunk(isStopped = { false })
        assertTrue(outcome is ChunkOutcome.Completed || outcome is ChunkOutcome.MorePending)
        assertEquals(listOf("f1" to "BAD_JPEG"), store.corruptCalls)
    }

    @Test
    fun geoCommitClearsPauseReasonAndPreservesActiveSchemaMetaVersion() = runBlocking {
        val store = FakeStore(
            active = ActivePipelineVersions(null, null, "geo-v1"),
            rows = listOf(
                PendingMediaRow("f1", "e1", 100L, 46.5197, 6.6323, null, null, null),
            ),
        )
        store.saveCheckpoint(CheckpointRow("GEO", 0, "PAUSED", PauseReason.THERMAL, 10L))
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") },
            offlineGeocoder = object : OfflineGeocoder {
                override fun resolve(lat: Double, lon: Double) =
                    PlaceMatch(2659994, "Lausanne", "Vaud", "CH", "Switzerland", 0.5)
            },
        )
        val outcome = runner.runChunk(isStopped = { false })
        assertTrue(outcome is ChunkOutcome.Completed)
        assertEquals("geo-v1", store.geoSaved["f1"])
        assertNull(store.checkpoints["GEO"]?.pauseReason)
        assertEquals("COMPLETED", store.checkpoints["GEO"]?.status)
    }

    @Test
    fun chunkRespectsDeadlineAndUnloadsOnGuardTrip() = runBlocking {
        var now = 0L
        val store = FakeStore(
            active = ActivePipelineVersions(null, null, "geo-v1"),
            rows = (1..30).map { i ->
                PendingMediaRow("f$i", "e$i", i.toLong(), 46.5, 6.6, null, null, null)
            },
        )
        val coord = FakeCoordinator()
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") },
            offlineGeocoder = object : OfflineGeocoder {
                override fun resolve(lat: Double, lon: Double): PlaceMatch {
                    now += 30_000L // 20 items = 10 min > 8 min budget
                    return PlaceMatch(1, "City", null, "CH", "Switzerland", 1.0)
                }
            },
            coordinator = coord,
            clockMs = { now },
        )
        val outcome = runner.runChunk(isStopped = { false }, enforceDeadline = true)
        assertTrue("Expected MorePending, got $outcome", outcome is ChunkOutcome.MorePending)
        assertEquals(20, (outcome as ChunkOutcome.MorePending).processedInChunk)

        val guardRunner = makeRunner(
            store = FakeStore(
                active = ActivePipelineVersions(null, null, "geo-v1"),
                rows = listOf(PendingMediaRow("f1", "e1", 1L, 46.5, 6.6, null, null, null)),
            ),
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") },
            guard = object : ThermalAndMemoryGuard {
                override fun checkCanContinue() = GuardCheckResult(false, PauseReason.THERMAL)
            },
            coordinator = coord,
        )
        val guardOutcome = guardRunner.runChunk(isStopped = { false })
        assertTrue(guardOutcome is ChunkOutcome.Retry)
        assertEquals(PauseReason.THERMAL, (guardOutcome as ChunkOutcome.Retry).pauseReason)
        assertTrue(coord.unloadCalls >= 1)
    }

    @Test
    fun chunkReusesActiveVersionsFromStoreNotUnconfirmedDownload() = runBlocking {
        // Active schema meta says v1 even if a newer v2 pack sits on disk.
        val store = FakeStore(
            active = ActivePipelineVersions(null, null, "geo-v1"),
            rows = listOf(
                PendingMediaRow("f1", "e1", 10L, 46.5, 6.6, null, null, "geo-v1"),
            ),
        )
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") },
        )
        val outcome = runner.runChunk(isStopped = { false })
        assertTrue(outcome is ChunkOutcome.Completed)
        assertEquals(0, (outcome as ChunkOutcome.Completed).processedInChunk)
    }

    private fun makeRunner(
        store: FakeStore,
        thumbnailProvider: ThumbnailProvider,
        hostBridge: PhotoManiakHostBridge = FakeHostBridge(),
        guard: ThermalAndMemoryGuard = object : ThermalAndMemoryGuard {
            override fun checkCanContinue() = GuardCheckResult(true, null)
        },
        facePipeline: FacePipeline? = null,
        faceClusterEngine: FaceClusterEngine? = null,
        offlineGeocoder: OfflineGeocoder? = null,
        coordinator: InferenceSessionCoordinator = FakeCoordinator(),
        clockMs: () -> Long = { 0L },
    ): MlIndexingRunner = MlIndexingRunner(
        hostBridge = hostBridge,
        store = store,
        thumbnailProvider = thumbnailProvider,
        guard = guard,
        facePipeline = facePipeline,
        faceClusterEngine = faceClusterEngine,
        semanticSearchEngine = null,
        offlineGeocoder = offlineGeocoder,
        coordinator = coordinator,
        clockMs = clockMs,
        delayFn = {},
    )

    private class FakeFacePipeline : FacePipeline {
        override suspend fun detectAndEmbed(softwareBitmap384: Bitmap): List<DetectedFace> = emptyList()
    }

    private class FakeFaceClusterEngine : FaceClusterEngine {
        override suspend fun assignOnline(fileId: String, faces: List<DetectedFace>, modelVer: String) = Unit
        override suspend fun refineUnassignedChineseWhispers(maxBatch: Int, kNeighbors: Int, forceFlush: Boolean) = Unit
        override suspend fun renameCluster(clusterId: String, newName: String?) = Unit
        override suspend fun mergeClusters(sourceClusterId: String, targetClusterId: String): String = ""
        override suspend fun undoOperation(opId: String): UndoResult = UndoResult.Restored
        override suspend fun reassignFace(faceId: String, targetClusterId: String?): String = ""
        override suspend fun hideFace(faceId: String, hidden: Boolean): String = ""
        override suspend fun setClustersHidden(clusterIds: Set<String>, hidden: Boolean) = Unit
        override suspend fun setClusterPinned(clusterId: String, pinned: Boolean) = Unit
    }

    private class FakeHostBridge : PhotoManiakHostBridge {
        override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
        override suspend fun getArchivedFileIds(): Set<String> = emptySet()
        override fun coilThumbnailCacheKey(fileId: String): String = ""
        override fun coilDiskCache(): DiskCache? = null
        override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
            ThumbnailFetchResult.TransientError(500, "unused")
        override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
    }

    private class FakeThumbnailProvider(
        private val block: (String) -> ThumbnailDecodeResult,
    ) : ThumbnailProvider {
        override suspend fun fetchSoftwareBitmap384(fileId: String): ThumbnailDecodeResult = block(fileId)
    }

    private class FakeCoordinator : InferenceSessionCoordinator {
        var unloadCalls = 0
        override val activeBackend: StateFlow<ExecutionBackend> =
            MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
        override suspend fun <T> withFaceSessions(block: suspend (OrtSession, OrtSession) -> T): T =
            error("unused")
        override suspend fun <T> withSigLipVisionSession(block: suspend (OrtSession) -> T): T =
            error("unused")
        override suspend fun <T> withSigLipTextSession(block: suspend (OrtSession, GemmaTokenizer) -> T): T =
            error("unused")
        override suspend fun unloadAll() { unloadCalls++ }
    }

    private class FakeStore(
        var active: ActivePipelineVersions,
        rows: List<PendingMediaRow>,
    ) : MlIndexingStore {
        val data = rows.toMutableList()
        val corruptCalls = mutableListOf<Pair<String, String>>()
        val geoSaved = mutableMapOf<String, String>()
        val checkpoints = mutableMapOf<String, CheckpointRow>()
        val reconcileCalls = mutableListOf<Pair<List<HostMediaAsset>, Boolean>>()

        fun copyWithActive(newActive: ActivePipelineVersions): FakeStore = this.also { active = newActive }

        override fun reconcileAndUpsertAssets(assets: List<HostMediaAsset>, allowPruning: Boolean): Int {
            reconcileCalls.add(assets to allowPruning)
            return 0
        }
        override fun getActiveVersions(): ActivePipelineVersions = active
        override fun selectNextPendingBatch(active: ActivePipelineVersions, limit: Int): List<PendingMediaRow> {
            val corruptIds = corruptCalls.map { it.first }.toSet()
            return MlIndexingPolicy.orderPendingRows(
                data.filter { row ->
                    row.fileId !in corruptIds && (
                        (active.faceModelVer != null && row.faceModelVer != active.faceModelVer) ||
                            (active.semanticModelVer != null && row.semanticModelVer != active.semanticModelVer) ||
                            (active.geoDbVer != null && row.geoDbVer != active.geoDbVer)
                        )
                },
            ).take(limit)
        }

        override fun countIndexedAndTotal(active: ActivePipelineVersions): Pair<Int, Int> {
            val corruptIds = corruptCalls.map { it.first }.toSet()
            val statusRows = data.map {
                IndexedStatusRow(
                    it.fileId,
                    it.faceModelVer,
                    it.semanticModelVer,
                    it.geoDbVer,
                    if (it.fileId in corruptIds) "CORRUPT" else null,
                )
            }
            return MlIndexingPolicy.computeIndexedCountFromRows(statusRows, active) to data.size
        }

        override fun saveGeoResult(fileId: String, lat: Double?, lon: Double?, match: PlaceMatch?, geoDbVer: String) {
            val idx = data.indexOfFirst { it.fileId == fileId }
            if (idx >= 0) {
                data[idx] = data[idx].copy(exifLat = lat, exifLon = lon, geoDbVer = geoDbVer)
            }
            geoSaved[fileId] = geoDbVer
        }

        override fun saveSemanticEmbedding(fileId: String, vector: QuantizedVector768, modelVer: String, updatedAtMs: Long) {
            val idx = data.indexOfFirst { it.fileId == fileId }
            if (idx >= 0) {
                data[idx] = data[idx].copy(semanticModelVer = modelVer)
            }
        }

        override fun markFaceVersionComplete(fileId: String, modelVer: String, updatedAtMs: Long) {
            val idx = data.indexOfFirst { it.fileId == fileId }
            if (idx >= 0) {
                data[idx] = data[idx].copy(faceModelVer = modelVer)
            }
        }

        override fun markDecodeCorrupt(fileId: String, errorCode: String) {
            corruptCalls.add(fileId to errorCode)
        }

        override fun getCheckpoint(pipeline: String): CheckpointRow? = checkpoints[pipeline]
        override fun saveCheckpoint(row: CheckpointRow) { checkpoints[row.pipeline] = row }
        override fun clearPauseReasonsOnCommit(active: ActivePipelineVersions, processedCount: Int, nowMs: Long) {
            listOfNotNull(
                active.faceModelVer?.let { "FACE" },
                active.semanticModelVer?.let { "SEMANTIC" },
                active.geoDbVer?.let { "GEO" },
            ).forEach { p ->
                checkpoints[p] = CheckpointRow(p, processedCount, "RUNNING", null, nowMs)
            }
        }

        override suspend fun <T> withMutationLock(block: suspend () -> T): T = block()
    }

    @Test
    fun runChunkDisablesPruningWhenInitialScanIncompleteOrEligibleEmpty() = runBlocking {
        val sampleAsset = HostMediaAsset(
            fileId = "1",
            etag = "e1",
            capturedMs = 100L,
            exifLat = null,
            exifLon = null,
            mimeType = "image/jpeg",
        )
        val unusedThumbs = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") }

        val storeIncomplete = FakeStore(ActivePipelineVersions(null, null, null), emptyList())
        val runnerIncomplete = makeRunner(
            store = storeIncomplete,
            thumbnailProvider = unusedThumbs,
            hostBridge = object : PhotoManiakHostBridge {
                override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = listOf(sampleAsset)
                override fun isInitialScanComplete(): Boolean = false
                override suspend fun getArchivedFileIds(): Set<String> = emptySet()
                override fun coilThumbnailCacheKey(fileId: String): String = ""
                override fun coilDiskCache(): DiskCache? = null
                override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                    ThumbnailFetchResult.TransientError(null, "unused")
                override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
            },
        )
        runnerIncomplete.runChunk(isStopped = { false })
        assertEquals(listOf(listOf(sampleAsset) to false), storeIncomplete.reconcileCalls)

        val storeEmpty = FakeStore(ActivePipelineVersions(null, null, null), emptyList())
        val runnerEmpty = makeRunner(
            store = storeEmpty,
            thumbnailProvider = unusedThumbs,
            hostBridge = object : PhotoManiakHostBridge {
                override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = emptyList()
                override fun isInitialScanComplete(): Boolean = true
                override suspend fun getArchivedFileIds(): Set<String> = emptySet()
                override fun coilThumbnailCacheKey(fileId: String): String = ""
                override fun coilDiskCache(): DiskCache? = null
                override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                    ThumbnailFetchResult.TransientError(null, "unused")
                override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
            },
        )
        runnerEmpty.runChunk(isStopped = { false })
        assertEquals(listOf(emptyList<HostMediaAsset>() to false), storeEmpty.reconcileCalls)
    }

    @Test
    fun runChunkEnablesPruningWhenInitialScanCompleteAndEligibleNonEmpty() = runBlocking {
        val sampleAsset = HostMediaAsset(
            fileId = "1",
            etag = "e1",
            capturedMs = 100L,
            exifLat = null,
            exifLon = null,
            mimeType = "image/jpeg",
        )
        val store = FakeStore(ActivePipelineVersions(null, null, null), emptyList())
        val runner = makeRunner(
            store = store,
            thumbnailProvider = FakeThumbnailProvider { ThumbnailDecodeResult.TransientError(500, "unused") },
            hostBridge = object : PhotoManiakHostBridge {
                override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = listOf(sampleAsset)
                override fun isInitialScanComplete(): Boolean = true
                override suspend fun getArchivedFileIds(): Set<String> = emptySet()
                override fun coilThumbnailCacheKey(fileId: String): String = ""
                override fun coilDiskCache(): DiskCache? = null
                override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                    ThumbnailFetchResult.TransientError(null, "unused")
                override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
            },
        )
        runner.runChunk(isStopped = { false })
        assertEquals(listOf(listOf(sampleAsset) to true), store.reconcileCalls)
    }
}
