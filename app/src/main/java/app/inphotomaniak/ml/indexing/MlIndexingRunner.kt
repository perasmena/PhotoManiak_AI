package app.inphotomaniak.ml.indexing

import android.content.ContentValues
import android.graphics.Bitmap
import app.inphotomaniak.DriveClient
import app.inphotomaniak.DriveHttpException
import app.inphotomaniak.MediaReader
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.face.FaceClusterEngine
import app.inphotomaniak.ml.face.FacePipeline
import app.inphotomaniak.ml.geo.GeoGridMath
import app.inphotomaniak.ml.geo.OfflineGeocoder
import app.inphotomaniak.ml.geo.PlaceMatch
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.models.DefaultModelManager
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.MlPreprocessing
import app.inphotomaniak.ml.vector.QuantizedVector768
import app.inphotomaniak.ml.vector.SemanticSearchEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import net.zetetic.database.sqlcipher.SQLiteDatabase

data class ActivePipelineVersions(
    val faceModelVer: String?,
    val semanticModelVer: String?,
    val geoDbVer: String?,
) {
    val hasAnyActive: Boolean
        get() = faceModelVer != null || semanticModelVer != null || geoDbVer != null

    fun activePipelineNames(): List<String> = buildList {
        if (faceModelVer != null) add(MlIndexingRunner.PIPELINE_FACE)
        if (semanticModelVer != null) add(MlIndexingRunner.PIPELINE_SEMANTIC)
        if (geoDbVer != null) add(MlIndexingRunner.PIPELINE_GEO)
    }
}

data class PendingMediaRow(
    val fileId: String,
    val etag: String,
    val capturedMs: Long?,
    val exifLat: Double?,
    val exifLon: Double?,
    val faceModelVer: String?,
    val semanticModelVer: String?,
    val geoDbVer: String?,
)

data class IndexedStatusRow(
    val fileId: String,
    val faceModelVer: String?,
    val semanticModelVer: String?,
    val geoDbVer: String?,
    val skipReason: String?,
)

sealed interface ChunkOutcome {
    data class Completed(
        val processedInChunk: Int,
        val indexedCount: Int,
        val totalCount: Int,
    ) : ChunkOutcome

    data class MorePending(
        val processedInChunk: Int,
        val indexedCount: Int,
        val totalCount: Int,
    ) : ChunkOutcome

    data class Retry(
        val pauseReason: PauseReason?,
        val processedInChunk: Int,
    ) : ChunkOutcome

    data class Halted(
        val pauseReason: PauseReason,
        val processedInChunk: Int,
    ) : ChunkOutcome

    data class Stopped(
        val processedInChunk: Int,
    ) : ChunkOutcome
}

object MlIndexingPolicy {
    const val DEFAULT_BATCH_SIZE: Int = 20
    const val DEFAULT_CHUNK_BUDGET_MS: Long = 8L * 60_000L
    const val RATE_LIMIT_SAFETY_MARGIN_MS: Long = 15_000L
    const val DEFAULT_RATE_LIMIT_WAIT_SECONDS: Long = 5L

    /**
     * Orders pending photos with known timestamps newest-first, NULL timestamps last,
     * and deterministic ascending `file_id` tie-breaking.
     */
    fun orderPendingRows(rows: List<PendingMediaRow>): List<PendingMediaRow> =
        rows.sortedWith(
            compareBy<PendingMediaRow> { it.capturedMs == null }
                .thenByDescending { it.capturedMs ?: Long.MIN_VALUE }
                .thenBy { it.fileId },
        )

    /**
     * Before sleeping on HTTP 429 `Retry-After`, verify the remaining chunk budget
     * accommodates the wait plus a 15-second safety margin.
     */
    fun shouldSleepForRateLimit(
        remainingChunkMs: Long,
        retryAfterSeconds: Long?,
    ): Pair<Boolean, Long> {
        val waitMs = (retryAfterSeconds ?: DEFAULT_RATE_LIMIT_WAIT_SECONDS).coerceAtLeast(1L) * 1000L
        return (remainingChunkMs >= waitMs + RATE_LIMIT_SAFETY_MARGIN_MS) to waitMs
    }

    /**
     * Returns 0 when zero packs are installed; otherwise counts non-skipped rows matching
     * every installed pack's active `ml_schema_meta` version.
     */
    fun computeIndexedCountFromRows(
        rows: List<IndexedStatusRow>,
        activeVersions: ActivePipelineVersions,
    ): Int {
        if (!activeVersions.hasAnyActive) return 0
        var count = 0
        for (row in rows) {
            if (row.skipReason != null) continue
            val faceOk = activeVersions.faceModelVer == null || row.faceModelVer == activeVersions.faceModelVer
            val semOk = activeVersions.semanticModelVer == null || row.semanticModelVer == activeVersions.semanticModelVer
            val geoOk = activeVersions.geoDbVer == null || row.geoDbVer == activeVersions.geoDbVer
            if (faceOk && semOk && geoOk) count++
        }
        return count
    }
}

interface MlIndexingStore {
    fun reconcileAndUpsertAssets(assets: List<HostMediaAsset>, allowPruning: Boolean = true): Int
    suspend fun reconcileAndUpsertAssetsLocked(
        assets: List<HostMediaAsset>,
        allowPruning: Boolean = true,
    ): Int =
        reconcileAndUpsertAssets(assets, allowPruning)
    fun getActiveVersions(): ActivePipelineVersions
    fun selectNextPendingBatch(active: ActivePipelineVersions, limit: Int): List<PendingMediaRow>
    fun countIndexedAndTotal(active: ActivePipelineVersions): Pair<Int, Int>
    fun saveGeoResult(fileId: String, lat: Double?, lon: Double?, match: PlaceMatch?, geoDbVer: String)
    fun saveSemanticEmbedding(fileId: String, vector: QuantizedVector768, modelVer: String, updatedAtMs: Long)
    fun markFaceVersionComplete(fileId: String, modelVer: String, updatedAtMs: Long)
    fun markDecodeCorrupt(fileId: String, errorCode: String)
    fun getCheckpoint(pipeline: String): CheckpointRow?
    fun saveCheckpoint(row: CheckpointRow)
    fun clearPauseReasonsOnCommit(active: ActivePipelineVersions, processedCount: Int, nowMs: Long)
    suspend fun <T> withMutationLock(block: suspend () -> T): T
}

class MlDbIndexingStore(
    private val mlIndexDb: EncryptedMlIndexDb,
    private val isPackInstalled: (ModelPackId) -> Boolean,
    private val onEnsureActiveVersionsSeeded: () -> Unit = {},
) : MlIndexingStore {

    override fun reconcileAndUpsertAssets(assets: List<HostMediaAsset>, allowPruning: Boolean): Int =
        mlIndexDb.reconcileAndUpsertAssets(assets, allowPruning)

    override suspend fun reconcileAndUpsertAssetsLocked(
        assets: List<HostMediaAsset>,
        allowPruning: Boolean,
    ): Int =
        mlIndexDb.reconcileAndUpsertAssetsLocked(assets, allowPruning)

    override fun getActiveVersions(): ActivePipelineVersions {
        onEnsureActiveVersionsSeeded()
        return ActivePipelineVersions(
            faceModelVer = if (isPackInstalled(ModelPackId.FACE_PACK)) {
                mlIndexDb.getSchemaMeta(META_ACTIVE_FACE_VER)
            } else {
                null
            },
            semanticModelVer = if (isPackInstalled(ModelPackId.SIGLIP2_PACK)) {
                mlIndexDb.getSchemaMeta(META_ACTIVE_SEMANTIC_VER)
            } else {
                null
            },
            geoDbVer = if (isPackInstalled(ModelPackId.GEONAMES_CITIES5000)) {
                mlIndexDb.getSchemaMeta(META_ACTIVE_GEO_VER)
            } else {
                null
            },
        )
    }

    override fun selectNextPendingBatch(active: ActivePipelineVersions, limit: Int): List<PendingMediaRow> {
        if (!active.hasAnyActive || limit <= 0) return emptyList()

        // Use SQLite 3.x / Android API 26-compatible `IS NOT ?` (NOT `IS DISTINCT FROM` which needs SQLite >= 3.39).
        val clauses = ArrayList<String>(3)
        val args = ArrayList<String>(4)
        active.faceModelVer?.let {
            clauses.add("face_model_ver IS NOT ?")
            args.add(it)
        }
        active.semanticModelVer?.let {
            clauses.add("semantic_model_ver IS NOT ?")
            args.add(it)
        }
        active.geoDbVer?.let {
            clauses.add("geo_db_ver IS NOT ?")
            args.add(it)
        }
        args.add(limit.toString())

        val querySql = """
            SELECT file_id, etag, captured_ms, exif_lat, exif_lon,
                   face_model_ver, semantic_model_ver, geo_db_ver
            FROM media_index_state
            WHERE skip_reason IS NULL
              AND (${clauses.joinToString(" OR ")})
            ORDER BY (captured_ms IS NULL) ASC, captured_ms DESC, file_id ASC
            LIMIT ?
        """.trimIndent()

        return mlIndexDb.withDb { sql ->
            val out = ArrayList<PendingMediaRow>()
            sql.rawQuery(querySql, args.toTypedArray()).use { c ->
                while (c.moveToNext()) {
                    out.add(
                        PendingMediaRow(
                            fileId = c.getString(0),
                            etag = c.getString(1),
                            capturedMs = if (c.isNull(2)) null else c.getLong(2),
                            exifLat = if (c.isNull(3)) null else c.getDouble(3),
                            exifLon = if (c.isNull(4)) null else c.getDouble(4),
                            faceModelVer = if (c.isNull(5)) null else c.getString(5),
                            semanticModelVer = if (c.isNull(6)) null else c.getString(6),
                            geoDbVer = if (c.isNull(7)) null else c.getString(7),
                        ),
                    )
                }
            }
            out
        }
    }

    override fun countIndexedAndTotal(active: ActivePipelineVersions): Pair<Int, Int> = mlIndexDb.withDb { sql ->
        val total = sql.rawQuery("SELECT COUNT(*) FROM media_index_state", null).use { c ->
            if (c.moveToFirst()) c.getInt(0) else 0
        }
        if (!active.hasAnyActive) return@withDb 0 to total

        val clauses = ArrayList<String>(4)
        val args = ArrayList<String>(3)
        clauses.add("skip_reason IS NULL")
        active.faceModelVer?.let {
            clauses.add("face_model_ver = ?")
            args.add(it)
        }
        active.semanticModelVer?.let {
            clauses.add("semantic_model_ver = ?")
            args.add(it)
        }
        active.geoDbVer?.let {
            clauses.add("geo_db_ver = ?")
            args.add(it)
        }
        val indexed = sql.rawQuery(
            "SELECT COUNT(*) FROM media_index_state WHERE ${clauses.joinToString(" AND ")}",
            if (args.isEmpty()) null else args.toTypedArray(),
        ).use { c ->
            if (c.moveToFirst()) c.getInt(0) else 0
        }
        indexed to total
    }

    override fun saveGeoResult(
        fileId: String,
        lat: Double?,
        lon: Double?,
        match: PlaceMatch?,
        geoDbVer: String,
    ) {
        mlIndexDb.withDb { sql ->
            sql.beginTransaction()
            try {
                val values = ContentValues().apply {
                    if (lat != null) put("exif_lat", lat) else putNull("exif_lat")
                    if (lon != null) put("exif_lon", lon) else putNull("exif_lon")
                    put("geo_db_ver", geoDbVer)
                }
                sql.update("media_index_state", values, "file_id = ?", arrayOf(fileId))
                if (match != null) {
                    sql.insertWithOnConflict(
                        "photo_places",
                        null,
                        ContentValues().apply {
                            put("file_id", fileId)
                            put("geoname_id", match.geonameId)
                            put("city_name", match.cityName)
                            if (match.admin1Name != null) put("admin1_name", match.admin1Name) else putNull("admin1_name")
                            put("country_code", match.countryCode)
                            put("country_name", match.countryName)
                            put("distance_km", match.distanceKm)
                            put("geo_db_ver", geoDbVer)
                        },
                        SQLiteDatabase.CONFLICT_REPLACE,
                    )
                } else {
                    sql.delete("photo_places", "file_id = ?", arrayOf(fileId))
                }
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
    }

    override fun saveSemanticEmbedding(
        fileId: String,
        vector: QuantizedVector768,
        modelVer: String,
        updatedAtMs: Long,
    ) {
        mlIndexDb.withDb { sql ->
            sql.beginTransaction()
            try {
                sql.insertWithOnConflict(
                    "semantic_embeddings",
                    null,
                    ContentValues().apply {
                        put("file_id", fileId)
                        put("model_ver", modelVer)
                        put("binary_96b", vector.binary96)
                        put("int8_768b", vector.int8)
                        put("scale", vector.scale)
                        put("updated_at_ms", updatedAtMs)
                    },
                    SQLiteDatabase.CONFLICT_REPLACE,
                )
                sql.update(
                    "media_index_state",
                    ContentValues().apply {
                        put("semantic_model_ver", modelVer)
                        put("indexed_at_ms", updatedAtMs)
                    },
                    "file_id = ?",
                    arrayOf(fileId),
                )
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
    }

    override fun markFaceVersionComplete(fileId: String, modelVer: String, updatedAtMs: Long) {
        mlIndexDb.withDb { sql ->
            sql.update(
                "media_index_state",
                ContentValues().apply {
                    put("face_model_ver", modelVer)
                    put("indexed_at_ms", updatedAtMs)
                },
                "file_id = ?",
                arrayOf(fileId),
            )
        }
    }

    override fun markDecodeCorrupt(fileId: String, errorCode: String) =
        mlIndexDb.markDecodeCorrupt(fileId, errorCode)

    override fun getCheckpoint(pipeline: String): CheckpointRow? =
        mlIndexDb.getCheckpoint(pipeline)

    override fun saveCheckpoint(row: CheckpointRow) =
        mlIndexDb.saveCheckpoint(row)

    override fun clearPauseReasonsOnCommit(
        active: ActivePipelineVersions,
        processedCount: Int,
        nowMs: Long,
    ) {
        for (pipeline in active.activePipelineNames()) {
            mlIndexDb.saveCheckpoint(
                CheckpointRow(
                    pipeline = pipeline,
                    processedCount = processedCount,
                    status = "RUNNING",
                    pauseReason = null,
                    updatedAtMs = nowMs,
                ),
            )
        }
    }

    override suspend fun <T> withMutationLock(block: suspend () -> T): T =
        mlIndexDb.indexMutationMutex.withLock { block() }

    companion object {
        const val META_ACTIVE_FACE_VER = DefaultModelManager.META_ACTIVE_FACE_VER
        const val META_ACTIVE_SEMANTIC_VER = DefaultModelManager.META_ACTIVE_SEMANTIC_VER
        const val META_ACTIVE_GEO_VER = DefaultModelManager.META_ACTIVE_GEO_VER
    }
}

class MlIndexingRunner(
    private val hostBridge: PhotoManiakHostBridge,
    private val store: MlIndexingStore,
    private val thumbnailProvider: ThumbnailProvider,
    private val guard: ThermalAndMemoryGuard,
    private val facePipeline: FacePipeline?,
    private val faceClusterEngine: FaceClusterEngine?,
    private val semanticSearchEngine: SemanticSearchEngine?,
    private val offlineGeocoder: OfflineGeocoder?,
    private val coordinator: InferenceSessionCoordinator,
    private val geoTagReader: suspend (fileId: String) -> Pair<Double, Double>? = { null },
    private val clockMs: () -> Long = { System.currentTimeMillis() },
    private val delayFn: suspend (Long) -> Unit = { delay(it) },
    private val onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    private val batchSize: Int = MlIndexingPolicy.DEFAULT_BATCH_SIZE,
    private val chunkBudgetMs: Long = MlIndexingPolicy.DEFAULT_CHUNK_BUDGET_MS,
) {

    suspend fun unloadAll() {
        coordinator.unloadAll()
    }

    suspend fun runChunk(
        isStopped: () -> Boolean,
        enforceDeadline: Boolean = true,
    ): ChunkOutcome = withContext(Dispatchers.IO) {
        val chunkStartMs = clockMs()
        var processedInChunk = 0
        var processedFaceInChunk = 0

        try {
            val eligible = hostBridge.listEligibleImageAssets()
            val allowPruning = eligible.isNotEmpty() && hostBridge.isInitialScanComplete()
            store.reconcileAndUpsertAssetsLocked(eligible, allowPruning = allowPruning)

            val active = store.getActiveVersions()
            if (!active.hasAnyActive) {
                return@withContext ChunkOutcome.Completed(0, 0, eligible.size)
            }

            while (true) {
                if (isStopped()) {
                    if (processedFaceInChunk > 0) {
                        runCatching { faceClusterEngine?.refineUnassignedChineseWhispers(forceFlush = true) }
                    }
                    coordinator.unloadAll()
                    return@withContext ChunkOutcome.Stopped(processedInChunk)
                }

                if (enforceDeadline && (clockMs() - chunkStartMs) >= chunkBudgetMs) {
                    if (processedFaceInChunk > 0 && !isStopped()) {
                        runCatching { faceClusterEngine?.refineUnassignedChineseWhispers(forceFlush = true) }
                    }
                    coordinator.unloadAll()
                    val (done, total) = store.countIndexedAndTotal(active)
                    val stillPending = store.selectNextPendingBatch(active, 1).isNotEmpty()
                    return@withContext if (stillPending) {
                        ChunkOutcome.MorePending(processedInChunk, done, total)
                    } else {
                        saveStatusForActive(active, done, "COMPLETED", null)
                        ChunkOutcome.Completed(processedInChunk, done, total)
                    }
                }

                val guardResult = guard.checkCanContinue()
                if (!guardResult.allowed) {
                    coordinator.unloadAll()
                    val (done, _) = store.countIndexedAndTotal(active)
                    saveStatusForActive(active, done, "PAUSED", guardResult.pauseReason)
                    return@withContext ChunkOutcome.Retry(guardResult.pauseReason, processedInChunk)
                }

                val batch = store.selectNextPendingBatch(active, batchSize)
                if (batch.isEmpty()) {
                    if (processedFaceInChunk > 0 && !isStopped()) {
                        runCatching { faceClusterEngine?.refineUnassignedChineseWhispers(forceFlush = true) }
                    }
                    coordinator.unloadAll()
                    val (done, total) = store.countIndexedAndTotal(active)
                    saveStatusForActive(active, done, "COMPLETED", null)
                    onProgress(done, total)
                    return@withContext ChunkOutcome.Completed(processedInChunk, done, total)
                }

                var committedInBatch = 0
                var transientFailures = 0

                // Step 1: GEO (reads missing EXIF GPS via geoTagReader -> MediaReader.tags()).
                val geoVer = active.geoDbVer
                if (geoVer != null) {
                    for (row in batch) {
                        if (isStopped()) {
                            coordinator.unloadAll()
                            return@withContext ChunkOutcome.Stopped(processedInChunk)
                        }
                        if (row.geoDbVer == geoVer) continue
                        val coords = if (row.exifLat != null && row.exifLon != null) {
                            row.exifLat to row.exifLon
                        } else {
                            try {
                                geoTagReader(row.fileId)
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: DriveHttpException) {
                                when (e.status) {
                                    401, 403 -> {
                                        coordinator.unloadAll()
                                        val (done, _) = store.countIndexedAndTotal(active)
                                        saveStatusForActive(active, done, "PAUSED", PauseReason.AUTH_ERROR)
                                        return@withContext ChunkOutcome.Halted(PauseReason.AUTH_ERROR, processedInChunk)
                                    }
                                    429 -> {
                                        val remainingMs = if (enforceDeadline) {
                                            chunkBudgetMs - (clockMs() - chunkStartMs)
                                        } else {
                                            Long.MAX_VALUE
                                        }
                                        val (canSleep, waitMs) = MlIndexingPolicy.shouldSleepForRateLimit(
                                            remainingChunkMs = remainingMs,
                                            retryAfterSeconds = e.retryAfterSeconds,
                                        )
                                        if (!canSleep) {
                                            coordinator.unloadAll()
                                            val (done, _) = store.countIndexedAndTotal(active)
                                            saveStatusForActive(active, done, "PAUSED", PauseReason.WAITING_CHARGER_WIFI)
                                            return@withContext ChunkOutcome.Retry(PauseReason.WAITING_CHARGER_WIFI, processedInChunk)
                                        }
                                        delayFn(waitMs)
                                        null
                                    }
                                    else -> {
                                        transientFailures++
                                        continue
                                    }
                                }
                            } catch (_: Throwable) {
                                transientFailures++
                                continue
                            }
                        }
                        val match = if (coords != null && GeoGridMath.isValidCoordinate(coords.first, coords.second)) {
                            offlineGeocoder?.resolve(coords.first, coords.second)
                        } else {
                            null
                        }
                        store.saveGeoResult(row.fileId, coords?.first, coords?.second, match, geoVer)
                        committedInBatch++
                    }
                }

                // Determine rows requiring thumbnail decode for FACE and/or SEMANTIC.
                val needsThumbRows = batch.filter { row ->
                    val needFace = active.faceModelVer != null && row.faceModelVer != active.faceModelVer &&
                        facePipeline != null && faceClusterEngine != null
                    val needSem = active.semanticModelVer != null && row.semanticModelVer != active.semanticModelVer &&
                        semanticSearchEngine != null
                    needFace || needSem
                }

                val decodedBatch = ArrayList<Pair<PendingMediaRow, Bitmap>>(needsThumbRows.size)
                try {
                    for (row in needsThumbRows) {
                        if (isStopped()) {
                            return@withContext ChunkOutcome.Stopped(processedInChunk)
                        }
                        val thumbGuard = guard.checkCanContinue()
                        if (!thumbGuard.allowed) {
                            val (done, _) = store.countIndexedAndTotal(active)
                            saveStatusForActive(active, done, "PAUSED", thumbGuard.pauseReason)
                            return@withContext ChunkOutcome.Retry(thumbGuard.pauseReason, processedInChunk)
                        }

                        var fetched: ThumbnailDecodeResult? = null
                        var attempts = 0
                        while (attempts <= MAX_RATE_LIMIT_RETRIES_PER_ITEM) {
                            attempts++
                            val res = thumbnailProvider.fetchSoftwareBitmap384(row.fileId)
                            if (res is ThumbnailDecodeResult.RateLimited) {
                                val remainingMs = if (enforceDeadline) {
                                    chunkBudgetMs - (clockMs() - chunkStartMs)
                                } else {
                                    Long.MAX_VALUE
                                }
                                val (canSleep, waitMs) = MlIndexingPolicy.shouldSleepForRateLimit(
                                    remainingChunkMs = remainingMs,
                                    retryAfterSeconds = res.retryAfterSeconds,
                                )
                                if (!canSleep || attempts > MAX_RATE_LIMIT_RETRIES_PER_ITEM) {
                                    val (done, _) = store.countIndexedAndTotal(active)
                                    saveStatusForActive(active, done, "PAUSED", PauseReason.WAITING_CHARGER_WIFI)
                                    return@withContext ChunkOutcome.Retry(PauseReason.WAITING_CHARGER_WIFI, processedInChunk)
                                }
                                delayFn(waitMs)
                            } else {
                                fetched = res
                                break
                            }
                        }

                        when (val finalRes = fetched) {
                            is ThumbnailDecodeResult.Ok -> decodedBatch.add(row to finalRes.bitmap)
                            is ThumbnailDecodeResult.DecodeCorrupt -> {
                                store.markDecodeCorrupt(row.fileId, finalRes.errorCode)
                                committedInBatch++
                            }
                            is ThumbnailDecodeResult.AuthError -> {
                                val (done, _) = store.countIndexedAndTotal(active)
                                saveStatusForActive(active, done, "PAUSED", PauseReason.AUTH_ERROR)
                                return@withContext ChunkOutcome.Halted(PauseReason.AUTH_ERROR, processedInChunk)
                            }
                            is ThumbnailDecodeResult.TransientError -> {
                                // Never poison photos on transient network/HTTP errors.
                                transientFailures++
                            }
                            is ThumbnailDecodeResult.RateLimited, null -> {
                                val (done, _) = store.countIndexedAndTotal(active)
                                saveStatusForActive(active, done, "PAUSED", PauseReason.WAITING_CHARGER_WIFI)
                                return@withContext ChunkOutcome.Retry(PauseReason.WAITING_CHARGER_WIFI, processedInChunk)
                            }
                        }
                    }

                    // Step 2: Phase A (FACE) -> unloadAll() before Phase B so models never stack in RAM.
                    val faceVer = active.faceModelVer
                    if (faceVer != null && facePipeline != null && faceClusterEngine != null) {
                        try {
                            for ((row, bitmap) in decodedBatch) {
                                if (isStopped()) break
                                if (row.faceModelVer == faceVer) continue
                                val faces = facePipeline.detectAndEmbed(bitmap)
                                // DefaultFaceClusterEngine.assignOnline acquires indexMutationMutex
                                // and atomically updates faces + media_index_state.face_model_ver.
                                faceClusterEngine.assignOnline(row.fileId, faces, faceVer)
                                processedFaceInChunk++
                                committedInBatch++
                            }
                        } finally {
                            withContext(NonCancellable) { coordinator.unloadAll() }
                        }
                    }

                    // Step 3: Phase B (SEMANTIC + indexVisualEchoesFor) -> unloadAll().
                    val semVer = active.semanticModelVer
                    if (semVer != null && semanticSearchEngine != null) {
                        try {
                            for ((row, bitmap) in decodedBatch) {
                                if (isStopped()) break
                                if (row.semanticModelVer == semVer) continue
                                val bmp224 = if (bitmap.width == MlPreprocessing.SIGLIP_SIZE &&
                                    bitmap.height == MlPreprocessing.SIGLIP_SIZE
                                ) {
                                    bitmap
                                } else {
                                    Bitmap.createScaledBitmap(
                                        bitmap,
                                        MlPreprocessing.SIGLIP_SIZE,
                                        MlPreprocessing.SIGLIP_SIZE,
                                        true,
                                    )
                                }
                                try {
                                    val vector = semanticSearchEngine.embedThumbnail(bmp224)
                                    store.withMutationLock {
                                        store.saveSemanticEmbedding(row.fileId, vector, semVer, clockMs())
                                    }
                                    semanticSearchEngine.indexVisualEchoesFor(
                                        fileId = row.fileId,
                                        vector = vector,
                                        capturedMs = row.capturedMs,
                                        modelVer = semVer,
                                    )
                                    committedInBatch++
                                } finally {
                                    if (bmp224 !== bitmap) bmp224.recycle()
                                }
                            }
                        } finally {
                            withContext(NonCancellable) { coordinator.unloadAll() }
                        }
                    }
                } finally {
                    for ((_, bitmap) in decodedBatch) {
                        if (!bitmap.isRecycled) bitmap.recycle()
                    }
                }

                processedInChunk += committedInBatch
                val (done, total) = store.countIndexedAndTotal(active)
                if (committedInBatch > 0) {
                    store.clearPauseReasonsOnCommit(active, done, clockMs())
                    onProgress(done, total)
                }

                if (isStopped()) {
                    return@withContext ChunkOutcome.Stopped(processedInChunk)
                }
                if (committedInBatch == 0 && transientFailures > 0) {
                    return@withContext ChunkOutcome.Retry(null, processedInChunk)
                }
                if (committedInBatch == 0) {
                    return@withContext ChunkOutcome.Completed(processedInChunk, done, total)
                }
            }
            @Suppress("UNREACHABLE_CODE")
            ChunkOutcome.Stopped(processedInChunk)
        } catch (ce: CancellationException) {
            withContext(NonCancellable) { coordinator.unloadAll() }
            throw ce
        } catch (t: Throwable) {
            withContext(NonCancellable) { coordinator.unloadAll() }
            throw t
        }
    }

    private fun saveStatusForActive(
        active: ActivePipelineVersions,
        processedCount: Int,
        status: String,
        pauseReason: PauseReason?,
    ) {
        val now = clockMs()
        for (pipeline in active.activePipelineNames()) {
            store.saveCheckpoint(
                CheckpointRow(
                    pipeline = pipeline,
                    processedCount = processedCount,
                    status = status,
                    pauseReason = pauseReason,
                    updatedAtMs = now,
                ),
            )
        }
    }

    companion object {
        const val PIPELINE_FACE = "FACE"
        const val PIPELINE_SEMANTIC = "SEMANTIC"
        const val PIPELINE_GEO = "GEO"
        private const val MAX_RATE_LIMIT_RETRIES_PER_ITEM = 2

        /**
         * Reads missing EXIF GPS coordinates using upstream `MediaReader.tags()`.
         * Returns `null` when entry has no GPS metadata. Lets `DriveHttpException` propagate
         * so `MlIndexingRunner` handles 401/403 (`AUTH_ERROR`) and 429 (`RateLimited`).
         */
        fun createMediaReaderGeoTagReader(
            driveClientProvider: () -> DriveClient?,
            entryProvider: (fileId: String) -> RemoteEntry?,
        ): suspend (String) -> Pair<Double, Double>? = { fileId ->
            val client = driveClientProvider()
            val entry = entryProvider(fileId)
            if (client == null || entry == null) {
                null
            } else {
                val tags = MediaReader.tags(client, entry)
                val lat = tags["Latitude"]?.toDoubleOrNull()
                val lon = tags["Longitude"]?.toDoubleOrNull()
                if (lat != null && lon != null) lat to lon else null
            }
        }
    }
}
