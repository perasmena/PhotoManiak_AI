package app.inphotomaniak.ml.vector

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.content.ContentValues
import android.graphics.Bitmap
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.MlPreprocessing
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import net.zetetic.database.sqlcipher.SQLiteDatabase
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs

interface SemanticSearchEngine {
    suspend fun embedThumbnail(bitmap224: Bitmap): QuantizedVector768
    suspend fun indexVisualEchoesFor(
        fileId: String,
        vector: QuantizedVector768,
        capturedMs: Long?,
        modelVer: String,
    )
    suspend fun search(query: SearchQuery): SearchResultPage
    fun invalidateBinaryCache()
}

fun interface BinaryIndexSink {
    fun add(fileId: String, binary96: ByteArray, capturedMs: Long?)
}

/**
 * Contiguous primitive binary index cache (~4.8 MB of binary longs for 50k x 768-d vectors),
 * strictly scoped to a single semantic model version.
 */
class BinaryIndexCache {
    private val lock = Any()
    private val fileIds = ArrayList<String>()
    private val fileIdToIdx = HashMap<String, Int>()
    private var capturedMs = LongArray(0)
    private var binaryLongs = LongArray(0)
    private var capacity = 0
    private var _size = 0
    private var _activeModelVer: String? = null
    private var loaded = false

    val size: Int
        get() = synchronized(lock) { _size }

    val activeModelVer: String?
        get() = synchronized(lock) { _activeModelVer }

    fun ensureLoaded(
        modelVer: String,
        expectedCount: Int = 0,
        loader: (BinaryIndexSink) -> Unit,
    ) {
        synchronized(lock) {
            if (loaded && _activeModelVer == modelVer) return
            resetLocked()
            _activeModelVer = modelVer
            if (expectedCount > 0) {
                ensureCapacityLocked(expectedCount)
                fileIds.ensureCapacity(expectedCount)
            }
            val sink = BinaryIndexSink { fileId, binary96, capMs ->
                upsertLocked(fileId, binary96, capMs)
            }
            try {
                loader(sink)
                loaded = true
            } catch (t: Throwable) {
                resetLocked()
                throw t
            }
        }
    }

    fun upsert(
        fileId: String,
        binary96: ByteArray,
        capturedMs: Long?,
        modelVer: String,
    ) {
        synchronized(lock) {
            if (!loaded || _activeModelVer != modelVer) return
            upsertLocked(fileId, binary96, capturedMs)
        }
    }

    fun invalidate() {
        synchronized(lock) {
            resetLocked()
        }
    }

    fun indexOf(fileId: String): Int = synchronized(lock) {
        fileIdToIdx[fileId] ?: -1
    }

    fun fileIdAt(index: Int): String = synchronized(lock) {
        fileIds[index]
    }

    fun capturedMsAt(index: Int): Long? = synchronized(lock) {
        val raw = capturedMs[index]
        if (raw == MISSING_CAPTURED_MS) null else raw
    }

    fun topKHamming(
        queryBinary96: ByteArray,
        eligibleIndices: IntArray?,
        k: Int,
    ): IntArray = synchronized(lock) {
        QuantizationMath.topKHamming(
            queryBinary96 = queryBinary96,
            packedVectors = binaryLongs,
            count = _size,
            candidateIndices = eligibleIndices,
            k = k,
        )
    }

    /**
     * Zero-allocation O(N) Hamming scan restricted to entries with UTC epoch-day gap >= minDayGap
     * relative to [targetCapturedMs], excluding [excludeFileId] and rows missing timestamps.
     */
    fun topKHammingEchoCandidates(
        queryBinary96: ByteArray,
        excludeFileId: String,
        targetCapturedMs: Long,
        minDayGap: Long,
        k: Int,
    ): IntArray = synchronized(lock) {
        require(queryBinary96.size == QuantizationMath.BINARY_BYTES) {
            "Expected ${QuantizationMath.BINARY_BYTES}-byte binary query, got ${queryBinary96.size}"
        }
        if (k <= 0 || _size == 0) return IntArray(0)

        val qLongs = LongArray(QuantizationMath.BINARY_LONGS)
        QuantizationMath.packBinary96ToLongs(queryBinary96, qLongs, 0)

        val q0 = qLongs[0]
        val q1 = qLongs[1]
        val q2 = qLongs[2]
        val q3 = qLongs[3]
        val q4 = qLongs[4]
        val q5 = qLongs[5]
        val q6 = qLongs[6]
        val q7 = qLongs[7]
        val q8 = qLongs[8]
        val q9 = qLongs[9]
        val q10 = qLongs[10]
        val q11 = qLongs[11]

        val targetDay = Math.floorDiv(targetCapturedMs, MS_PER_DAY)
        val excludeIdx = fileIdToIdx[excludeFileId] ?: -1

        val maxSize = minOf(k, _size)
        val heapDist = IntArray(maxSize)
        val heapIdx = IntArray(maxSize)
        var heapSize = 0

        for (idx in 0 until _size) {
            if (idx == excludeIdx) continue
            val rowCap = capturedMs[idx]
            if (rowCap == MISSING_CAPTURED_MS) continue
            val rowDay = Math.floorDiv(rowCap, MS_PER_DAY)
            if (abs(targetDay - rowDay) < minDayGap) continue

            val base = idx * QuantizationMath.BINARY_LONGS
            val dist =
                java.lang.Long.bitCount(q0 xor binaryLongs[base]) +
                    java.lang.Long.bitCount(q1 xor binaryLongs[base + 1]) +
                    java.lang.Long.bitCount(q2 xor binaryLongs[base + 2]) +
                    java.lang.Long.bitCount(q3 xor binaryLongs[base + 3]) +
                    java.lang.Long.bitCount(q4 xor binaryLongs[base + 4]) +
                    java.lang.Long.bitCount(q5 xor binaryLongs[base + 5]) +
                    java.lang.Long.bitCount(q6 xor binaryLongs[base + 6]) +
                    java.lang.Long.bitCount(q7 xor binaryLongs[base + 7]) +
                    java.lang.Long.bitCount(q8 xor binaryLongs[base + 8]) +
                    java.lang.Long.bitCount(q9 xor binaryLongs[base + 9]) +
                    java.lang.Long.bitCount(q10 xor binaryLongs[base + 10]) +
                    java.lang.Long.bitCount(q11 xor binaryLongs[base + 11])

            if (heapSize < maxSize) {
                heapDist[heapSize] = dist
                heapIdx[heapSize] = idx
                QuantizationMath.siftUp(heapDist, heapIdx, heapSize)
                heapSize++
            } else {
                val rootDist = heapDist[0]
                if (dist < rootDist || (dist == rootDist && idx < heapIdx[0])) {
                    heapDist[0] = dist
                    heapIdx[0] = idx
                    QuantizationMath.siftDown(heapDist, heapIdx, 0, heapSize)
                }
            }
        }
        return QuantizationMath.sortHeapAscending(heapDist, heapIdx, heapSize)
    }

    /**
     * Conservative heap estimate covering contiguous primitive arrays plus fileId map/string overhead.
     */
    fun estimatedBytes(): Long = synchronized(lock) {
        val primitiveBytes = binaryLongs.size * 8L + capturedMs.size * 8L
        val indexOverheadBytes = _size * ESTIMATED_BYTES_PER_ENTRY
        primitiveBytes + indexOverheadBytes
    }

    private fun upsertLocked(fileId: String, binary96: ByteArray, capMs: Long?) {
        require(binary96.size == QuantizationMath.BINARY_BYTES) {
            "Expected ${QuantizationMath.BINARY_BYTES}-byte binary vector, got ${binary96.size}"
        }
        val storedCap = capMs ?: MISSING_CAPTURED_MS
        val existing = fileIdToIdx[fileId]
        if (existing != null) {
            capturedMs[existing] = storedCap
            QuantizationMath.packBinary96ToLongs(
                binary96,
                binaryLongs,
                existing * QuantizationMath.BINARY_LONGS,
            )
            return
        }
        ensureCapacityLocked(_size + 1)
        val idx = _size
        fileIds.add(fileId)
        fileIdToIdx[fileId] = idx
        capturedMs[idx] = storedCap
        QuantizationMath.packBinary96ToLongs(
            binary96,
            binaryLongs,
            idx * QuantizationMath.BINARY_LONGS,
        )
        _size++
    }

    private fun ensureCapacityLocked(minCapacity: Int) {
        if (minCapacity <= capacity) return
        val newCap = maxOf(minCapacity, maxOf(64, capacity * 2))
        capturedMs = capturedMs.copyOf(newCap)
        binaryLongs = binaryLongs.copyOf(newCap * QuantizationMath.BINARY_LONGS)
        capacity = newCap
    }

    private fun resetLocked() {
        fileIds.clear()
        fileIdToIdx.clear()
        capturedMs = LongArray(0)
        binaryLongs = LongArray(0)
        capacity = 0
        _size = 0
        _activeModelVer = null
        loaded = false
    }

    companion object {
        const val MS_PER_DAY: Long = 86_400_000L
        private const val MISSING_CAPTURED_MS: Long = Long.MIN_VALUE
        // Rough per-entry overhead for String + ArrayList ref + HashMap.Node + boxed Integer on 64-bit ART.
        private const val ESTIMATED_BYTES_PER_ENTRY: Long = 104L
    }
}

class DefaultSemanticSearchEngine(
    private val mlIndexDb: EncryptedMlIndexDb,
    private val hostBridge: PhotoManiakHostBridge,
    private val coordinator: InferenceSessionCoordinator,
    private val activeSemanticModelVerProvider: () -> String?,
    private val isIndexingProvider: () -> Boolean = { false },
    private val totalEligibleCountProvider: () -> Int = { 0 },
    private val requiresReindexBannerProvider: () -> Boolean = { false },
    private val binaryCache: BinaryIndexCache = BinaryIndexCache(),
    private val visionEmbedder: (suspend (Bitmap) -> QuantizedVector768)? = null,
    private val textEmbedder: (suspend (String) -> FloatArray)? = null,
    private val ortEnvProvider: () -> OrtEnvironment = { OrtEnvironment.getEnvironment() },
) : SemanticSearchEngine {

    init {
        val prev = mlIndexDb.onBinaryCacheInvalidated
        mlIndexDb.onBinaryCacheInvalidated = {
            prev()
            invalidateBinaryCache()
        }
    }

    override suspend fun embedThumbnail(bitmap224: Bitmap): QuantizedVector768 =
        withContext(Dispatchers.Default) {
            visionEmbedder?.let { return@withContext it(bitmap224) }
            val input = MlPreprocessing.preprocessSigLipVision224(bitmap224)
            val env = ortEnvProvider()
            val raw = coordinator.withSigLipVisionSession { vision ->
                val inputName = if (vision.inputNames.contains("pixel_values")) {
                    "pixel_values"
                } else {
                    vision.inputNames.first()
                }
                OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(input),
                    longArrayOf(
                        1,
                        3,
                        MlPreprocessing.SIGLIP_SIZE.toLong(),
                        MlPreprocessing.SIGLIP_SIZE.toLong(),
                    ),
                ).use { tensor ->
                    vision.run(mapOf(inputName to tensor)).use { result ->
                        val out = when {
                            vision.outputNames.contains("pooler_output") -> result.get("pooler_output").get().value
                            vision.outputNames.contains("image_embeds") -> result.get("image_embeds").get().value
                            else -> result.get(0).value
                        }
                        extractFloatVector(out)
                    }
                }
            }
            QuantizationMath.quantize768(raw)
        }

    override suspend fun indexVisualEchoesFor(
        fileId: String,
        vector: QuantizedVector768,
        capturedMs: Long?,
        modelVer: String,
    ) = withContext(Dispatchers.IO) {
        if (capturedMs == null) return@withContext

        mlIndexDb.indexMutationMutex.withLock {
            ensureCacheLoadedLocked(modelVer)

            val candidateIndices = binaryCache.topKHammingEchoCandidates(
                queryBinary96 = vector.binary96,
                excludeFileId = fileId,
                targetCapturedMs = capturedMs,
                minDayGap = MIN_ECHO_DAY_GAP,
                k = ECHO_HAMMING_POOL,
            )

            if (candidateIndices.isNotEmpty()) {
                val candFileIds = candidateIndices.map { binaryCache.fileIdAt(it) }
                val candCapturedById = HashMap<String, Long>(candidateIndices.size)
                for (i in candidateIndices.indices) {
                    val idx = candidateIndices[i]
                    binaryCache.capturedMsAt(idx)?.let { cap ->
                        candCapturedById[candFileIds[i]] = cap
                    }
                }
                val qDeq = QuantizationMath.dequantizeInt8(vector.int8, vector.scale)
                val targetDay = Math.floorDiv(capturedMs, BinaryIndexCache.MS_PER_DAY)

                mlIndexDb.withDb { sql ->
                    val placeholders = candFileIds.joinToString(",") { "?" }
                    val args = Array<String>(candFileIds.size + 1) { i ->
                        if (i == 0) modelVer else candFileIds[i - 1]
                    }
                    val matches = ArrayList<EchoCandidateScore>()
                    sql.rawQuery(
                        """
                        SELECT file_id, int8_768b, scale
                        FROM semantic_embeddings
                        WHERE model_ver = ? AND file_id IN ($placeholders)
                        """.trimIndent(),
                        args,
                    ).use { c ->
                        while (c.moveToNext()) {
                            val candId = c.getString(0)
                            val rowInt8 = c.getBlob(1)
                            val rowScale = c.getFloat(2)
                            val sim = QuantizationMath.cosineInt8(qDeq, rowInt8, rowScale)
                            if (sim >= ECHO_MIN_SIMILARITY) {
                                val candCap = candCapturedById[candId] ?: continue
                                val dayGap = abs(
                                    targetDay - Math.floorDiv(candCap, BinaryIndexCache.MS_PER_DAY),
                                ).toInt()
                                if (dayGap >= MIN_ECHO_DAY_GAP) {
                                    matches.add(EchoCandidateScore(candId, sim, dayGap))
                                }
                            }
                        }
                    }

                    if (matches.isNotEmpty()) {
                        matches.sortWith(
                            compareByDescending<EchoCandidateScore> { it.similarity }
                                .thenBy { it.otherFileId },
                        )
                        val capped = if (matches.size > MAX_ECHOES_PER_PHOTO) {
                            matches.subList(0, MAX_ECHOES_PER_PHOTO)
                        } else {
                            matches
                        }
                        sql.beginTransaction()
                        try {
                            for (m in capped) {
                                val (a, b) = if (fileId <= m.otherFileId) {
                                    fileId to m.otherFileId
                                } else {
                                    m.otherFileId to fileId
                                }
                                sql.insertWithOnConflict(
                                    "visual_echoes",
                                    null,
                                    ContentValues().apply {
                                        put("file_id_a", a)
                                        put("file_id_b", b)
                                        put("similarity", m.similarity)
                                        put("day_gap", m.dayGap)
                                        put("model_ver", modelVer)
                                    },
                                    SQLiteDatabase.CONFLICT_REPLACE,
                                )
                            }
                            sql.setTransactionSuccessful()
                        } finally {
                            sql.endTransaction()
                        }
                    }
                }
            }

            binaryCache.upsert(fileId, vector.binary96, capturedMs, modelVer)
        }
    }

    override suspend fun search(query: SearchQuery): SearchResultPage = withContext(Dispatchers.IO) {
        require(query.personClusterIds.size <= MAX_PERSON_FILTERS) {
            "At most $MAX_PERSON_FILTERS person cluster filters allowed"
        }
        require(query.offset >= 0) { "offset must be >= 0" }
        require(query.limit >= 1) { "limit must be >= 1" }
        require(query.offset.toLong() + query.limit.toLong() <= MAX_RESULT_WINDOW.toLong()) {
            "offset + limit must be <= $MAX_RESULT_WINDOW"
        }

        val archivedIds: Set<String>? = if (!query.includeArchived) {
            HashSet(hostBridge.getArchivedFileIds())
        } else {
            null
        }
        val activeModelVer = activeSemanticModelVerProvider()
        val isIndexing = isIndexingProvider()
        val totalCount = totalEligibleCountProvider()
        val requiresReindex = requiresReindexBannerProvider()

        val hasText = !query.text.isNullOrBlank()

        mlIndexDb.indexMutationMutex.withLock {
            val (eligibleFileIds, indexedCount) = mlIndexDb.withDb { sql ->
                val filtered = queryEligibleFileIds(sql, query, archivedIds)
                val semCount = if (activeModelVer != null) {
                    sql.rawQuery(
                        "SELECT COUNT(*) FROM semantic_embeddings WHERE model_ver = ?",
                        arrayOf(activeModelVer),
                    ).use { c -> if (c.moveToFirst()) c.getInt(0) else 0 }
                } else {
                    0
                }
                filtered to semCount
            }

            if (!hasText) {
                val totalMatched = eligibleFileIds.size
                val slice = paginate(eligibleFileIds, query.offset, query.limit)
                return@withLock SearchResultPage(
                    fileIds = slice,
                    totalMatched = totalMatched,
                    indexedCount = indexedCount,
                    totalCount = totalCount,
                    isIndexing = isIndexing,
                    requiresReindexBanner = requiresReindex,
                )
            }

            if (activeModelVer == null || indexedCount == 0 || eligibleFileIds.isEmpty()) {
                return@withLock SearchResultPage(
                    fileIds = emptyList(),
                    totalMatched = 0,
                    indexedCount = indexedCount,
                    totalCount = totalCount,
                    isIndexing = isIndexing,
                    requiresReindexBanner = requiresReindex,
                )
            }

            ensureCacheLoadedLocked(activeModelVer)

            val eligibleIdxList = ArrayList<Int>(eligibleFileIds.size)
            for (fileId in eligibleFileIds) {
                val idx = binaryCache.indexOf(fileId)
                if (idx >= 0) eligibleIdxList.add(idx)
            }
            if (eligibleIdxList.isEmpty()) {
                return@withLock SearchResultPage(
                    fileIds = emptyList(),
                    totalMatched = 0,
                    indexedCount = indexedCount,
                    totalCount = totalCount,
                    isIndexing = isIndexing,
                    requiresReindexBanner = requiresReindex,
                )
            }
            val eligibleIndices = eligibleIdxList.toIntArray()

            val queryL2 = MlPreprocessing.l2Normalize(embedQueryText(query.text!!))
            val queryBinary96 = QuantizationMath.toBinary96(queryL2)
            val topK = maxOf(DEFAULT_HAMMING_POOL, query.offset + query.limit)
            val topIndices = binaryCache.topKHamming(queryBinary96, eligibleIndices, topK)
            if (topIndices.isEmpty()) {
                return@withLock SearchResultPage(
                    fileIds = emptyList(),
                    totalMatched = 0,
                    indexedCount = indexedCount,
                    totalCount = totalCount,
                    isIndexing = isIndexing,
                    requiresReindexBanner = requiresReindex,
                )
            }

            val topFileIds = topIndices.map { binaryCache.fileIdAt(it) }
            val scored = mlIndexDb.withDb { sql ->
                val out = ArrayList<ScoredFile>(topFileIds.size)
                for (chunk in topFileIds.chunked(EncryptedMlIndexDb.SQLITE_BIND_CHUNK_SIZE)) {
                    val placeholders = chunk.joinToString(",") { "?" }
                    val args = Array<String>(chunk.size + 1) { i ->
                        if (i == 0) activeModelVer else chunk[i - 1]
                    }
                    sql.rawQuery(
                        """
                        SELECT file_id, int8_768b, scale
                        FROM semantic_embeddings
                        WHERE model_ver = ? AND file_id IN ($placeholders)
                        """.trimIndent(),
                        args,
                    ).use { c ->
                        while (c.moveToNext()) {
                            val id = c.getString(0)
                            val int8 = c.getBlob(1)
                            val scale = c.getFloat(2)
                            val sim = QuantizationMath.cosineInt8(queryL2, int8, scale)
                            if (sim >= query.minSimilarity) {
                                out.add(ScoredFile(id, sim))
                            }
                        }
                    }
                }
                out
            }

            scored.sortWith(
                compareByDescending<ScoredFile> { it.similarity }
                    .thenBy { it.fileId },
            )
            val orderedIds = scored.map { it.fileId }
            val slice = paginate(orderedIds, query.offset, query.limit)
            SearchResultPage(
                fileIds = slice,
                totalMatched = orderedIds.size,
                indexedCount = indexedCount,
                totalCount = totalCount,
                isIndexing = isIndexing,
                requiresReindexBanner = requiresReindex,
            )
        }
    }

    override fun invalidateBinaryCache() {
        binaryCache.invalidate()
    }

    private fun ensureCacheLoadedLocked(modelVer: String) {
        if (binaryCache.activeModelVer == modelVer) return
        val expectedCount = mlIndexDb.withDb { sql ->
            sql.rawQuery(
                "SELECT COUNT(*) FROM semantic_embeddings WHERE model_ver = ?",
                arrayOf(modelVer),
            ).use { c -> if (c.moveToFirst()) c.getInt(0) else 0 }
        }
        binaryCache.ensureLoaded(modelVer, expectedCount = expectedCount) { sink ->
            mlIndexDb.withDb { sql ->
                sql.rawQuery(
                    """
                    SELECT s.file_id, s.binary_96b, m.captured_ms
                    FROM semantic_embeddings s
                    LEFT JOIN media_index_state m ON m.file_id = s.file_id
                    WHERE s.model_ver = ?
                    """.trimIndent(),
                    arrayOf(modelVer),
                ).use { c ->
                    while (c.moveToNext()) {
                        val id = c.getString(0)
                        val bin = c.getBlob(1)
                        val capMs = if (c.isNull(2)) null else c.getLong(2)
                        sink.add(id, bin, capMs)
                    }
                }
            }
        }
    }

    private suspend fun embedQueryText(rawText: String): FloatArray {
        textEmbedder?.let { return it(rawText) }
        val env = ortEnvProvider()
        return coordinator.withSigLipTextSession { text, tokenizer ->
            val ids = tokenizer.encodeToFixed64(rawText)
            require(ids.size == GemmaTextPreprocessor.FIXED_LENGTH) {
                "Expected ${GemmaTextPreprocessor.FIXED_LENGTH} token IDs, got ${ids.size}"
            }
            val inputName = if (text.inputNames.contains("input_ids")) {
                "input_ids"
            } else {
                text.inputNames.first()
            }
            OnnxTensor.createTensor(
                env,
                LongBuffer.wrap(ids),
                longArrayOf(1, GemmaTextPreprocessor.FIXED_LENGTH.toLong()),
            ).use { tensor ->
                text.run(mapOf(inputName to tensor)).use { result ->
                    val out = when {
                        text.outputNames.contains("pooler_output") -> result.get("pooler_output").get().value
                        text.outputNames.contains("text_embeds") -> result.get("text_embeds").get().value
                        else -> result.get(0).value
                    }
                    extractFloatVector(out)
                }
            }
        }
    }

    private fun queryEligibleFileIds(
        sql: SQLiteDatabase,
        query: SearchQuery,
        archivedIds: Set<String>?,
    ): List<String> {
        val personIds = queryMatchingPersonFileIds(sql, query.personClusterIds)
        if (personIds != null && personIds.isEmpty()) return emptyList()

        val placeIds = queryMatchingPlaceFileIds(sql, query.countryCode, query.geonameId)
        if (placeIds != null && placeIds.isEmpty()) return emptyList()

        val clauses = ArrayList<String>(3)
        val args = ArrayList<String>(2)

        if (query.unlocatedOnly) {
            clauses.add(
                """
                (exif_lat IS NULL OR exif_lon IS NULL OR
                 (ABS(exif_lat) < 0.00001 AND ABS(exif_lon) < 0.00001) OR
                 exif_lat < -90.0 OR exif_lat > 90.0 OR
                 exif_lon < -180.0 OR exif_lon > 180.0)
                """.trimIndent(),
            )
        }
        val dateRange = query.dateRangeMs
        if (dateRange != null) {
            clauses.add("captured_ms IS NOT NULL AND captured_ms >= ? AND captured_ms <= ?")
            args.add(dateRange.start.toString())
            args.add(dateRange.endInclusive.toString())
        }

        val whereClause = if (clauses.isEmpty()) "" else "WHERE ${clauses.joinToString(" AND ")}"
        val result = ArrayList<String>()
        sql.rawQuery(
            """
            SELECT file_id
            FROM media_index_state
            $whereClause
            ORDER BY (captured_ms IS NULL) ASC, captured_ms DESC, file_id ASC
            """.trimIndent(),
            if (args.isEmpty()) null else args.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) {
                val fileId = c.getString(0)
                if (archivedIds != null && fileId in archivedIds) continue
                if (personIds != null && fileId !in personIds) continue
                if (placeIds != null && fileId !in placeIds) continue
                result.add(fileId)
            }
        }
        return result
    }

    private fun queryMatchingPersonFileIds(
        sql: SQLiteDatabase,
        personClusterIds: Set<String>,
    ): Set<String>? {
        if (personClusterIds.isEmpty()) return null
        val ids = personClusterIds.toList()
        val placeholders = ids.joinToString(",") { "?" }
        val result = HashSet<String>()
        // Inline validated Int literal to avoid SQLite rawQuery TEXT-vs-COUNT affinity trap (ERRORS.md #8).
        sql.rawQuery(
            """
            SELECT file_id
            FROM face_embeddings
            WHERE is_hidden = 0 AND cluster_id IN ($placeholders)
            GROUP BY file_id
            HAVING COUNT(DISTINCT cluster_id) = ${ids.size}
            """.trimIndent(),
            ids.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) {
                result.add(c.getString(0))
            }
        }
        return result
    }

    private fun queryMatchingPlaceFileIds(
        sql: SQLiteDatabase,
        countryCode: String?,
        geonameId: Int?,
    ): Set<String>? {
        if (countryCode == null && geonameId == null) return null
        val clauses = ArrayList<String>(2)
        val args = ArrayList<String>(2)
        if (countryCode != null) {
            clauses.add("country_code = ?")
            args.add(countryCode)
        }
        if (geonameId != null) {
            clauses.add("geoname_id = ?")
            args.add(geonameId.toString())
        }
        val result = HashSet<String>()
        sql.rawQuery(
            "SELECT file_id FROM photo_places WHERE ${clauses.joinToString(" AND ")}",
            args.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) {
                result.add(c.getString(0))
            }
        }
        return result
    }

    private fun paginate(items: List<String>, offset: Int, limit: Int): List<String> {
        if (offset >= items.size) return emptyList()
        val end = minOf(offset + limit, items.size)
        return items.subList(offset, end)
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractFloatVector(raw: Any?): FloatArray = when (raw) {
        is FloatArray -> raw
        is Array<*> -> (raw.firstOrNull() as? FloatArray)
            ?: error("Unsupported nested ORT output array: ${raw.javaClass}")
        else -> error("Unsupported ORT output value: ${raw?.javaClass}")
    }

    private data class ScoredFile(val fileId: String, val similarity: Float)
    private data class EchoCandidateScore(val otherFileId: String, val similarity: Float, val dayGap: Int)

    companion object {
        const val MAX_PERSON_FILTERS = 10
        const val MAX_RESULT_WINDOW = 1000
        const val DEFAULT_HAMMING_POOL = 300
        const val ECHO_HAMMING_POOL = 30
        const val MAX_ECHOES_PER_PHOTO = 15
        const val ECHO_MIN_SIMILARITY = 0.86f
        const val MIN_ECHO_DAY_GAP = 30L
    }
}
