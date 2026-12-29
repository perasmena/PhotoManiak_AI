package app.inphotomaniak.ml.face

import android.content.ContentValues
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.prefs.MlPreferences
import kotlinx.coroutines.sync.withLock
import net.zetetic.database.sqlcipher.SQLiteDatabase
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import kotlin.math.sqrt
import kotlin.random.Random

sealed interface UndoResult {
    data object Restored : UndoResult
    data class Conflict(val blockingOpIds: List<String>) : UndoResult
}

interface FaceClusterEngine {
    suspend fun assignOnline(fileId: String, faces: List<DetectedFace>, modelVer: String)
    suspend fun refineUnassignedChineseWhispers(maxBatch: Int = 500, kNeighbors: Int = 20, forceFlush: Boolean = false)
    suspend fun renameCluster(clusterId: String, newName: String?)
    suspend fun mergeClusters(sourceClusterId: String, targetClusterId: String): String
    suspend fun undoOperation(opId: String): UndoResult
    suspend fun reassignFace(faceId: String, targetClusterId: String?): String
    suspend fun hideFace(faceId: String, hidden: Boolean): String
    suspend fun setClustersHidden(clusterIds: Set<String>, hidden: Boolean)
    suspend fun setClusterPinned(clusterId: String, pinned: Boolean)
}

/**
 * Pure JVM math core for deterministic Chinese Whispers, centroid matching,
 * singleton-safe batch selection, and undo conflict detection.
 */
object ChineseWhispersMath {
    const val ONLINE_MATCH_THRESHOLD = 0.52f
    const val CW_EDGE_THRESHOLD = 0.50f
    const val DEFAULT_SEED = 42L
    const val DEFAULT_MAX_ITERATIONS = 20
    const val DEFAULT_K_NEIGHBORS = 20
    const val MIN_NORM_EPS = 1e-6f

    data class FaceVectorNode(val faceId: String, val unitVector: FloatArray)
    data class ActiveCentroid(val clusterId: String, val unitVector: FloatArray)
    data class UnassignedCandidate(val faceId: String, val createdAtMs: Long, val cwCheckedEpoch: Long)
    data class HistoryOpSummary(
        val opId: String,
        val sourceClusterId: String,
        val targetClusterId: String?,
        val faceIds: Set<String>,
    )

    fun dequantizeToFp32(int8: ByteArray, scale: Float): FloatArray {
        val out = FloatArray(int8.size)
        for (i in int8.indices) {
            out[i] = int8[i].toFloat() * scale
        }
        return out
    }

    fun readSumFp32Blob(blob: ByteArray): FloatArray {
        val dim = blob.size / 4
        val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(dim) { buf.float }
    }

    fun l2NormalizeOrNull(vec: FloatArray, minNorm: Float = MIN_NORM_EPS): FloatArray? {
        var sumSq = 0.0
        for (v in vec) {
            if (!v.isFinite()) return null
            val d = v.toDouble()
            sumSq += d * d
        }
        val norm = sqrt(sumSq).toFloat()
        if (!norm.isFinite() || norm <= minNorm) return null
        val out = FloatArray(vec.size)
        for (i in vec.indices) {
            out[i] = vec[i] / norm
        }
        return out
    }

    fun dot(a: FloatArray, b: FloatArray): Float {
        var acc = 0f
        val n = minOf(a.size, b.size)
        for (i in 0 until n) {
            acc += a[i] * b[i]
        }
        return acc
    }

    fun bestMatchingCentroid(
        unitVec: FloatArray,
        centroids: List<ActiveCentroid>,
        threshold: Float = ONLINE_MATCH_THRESHOLD,
    ): ActiveCentroid? {
        var best: ActiveCentroid? = null
        var bestScore = threshold
        var found = false
        for (c in centroids) {
            val score = dot(unitVec, c.unitVector)
            if (!score.isFinite()) continue
            if (!found) {
                if (score >= threshold) {
                    best = c
                    bestScore = score
                    found = true
                }
            } else if (score > bestScore || (score == bestScore && c.clusterId < best!!.clusterId)) {
                best = c
                bestScore = score
            }
        }
        return best
    }

    /**
     * Selects up to [maxBatch] unassigned faces preferring `cwCheckedEpoch == 0L` first
     * (preventing singleton starvation), then newest `createdAtMs DESC`, then `faceId ASC`.
     */
    fun selectUnassignedBatch(
        candidates: List<UnassignedCandidate>,
        maxBatch: Int = 500,
    ): List<UnassignedCandidate> {
        if (maxBatch <= 0 || candidates.isEmpty()) return emptyList()
        return candidates
            .sortedWith(
                compareBy<UnassignedCandidate> { if (it.cwCheckedEpoch == 0L) 0 else 1 }
                    .thenByDescending { it.createdAtMs }
                    .thenBy { it.faceId },
            )
            .take(maxBatch)
    }

    /**
     * Deterministic Chinese Whispers with k-nearest symmetric graph (`edge >= edgeThreshold`),
     * `Random(seed)` shuffle order, max [maxIterations], and lexicographical tie-break on tied
     * weighted label scores.
     */
    fun runChineseWhispers(
        nodes: List<FaceVectorNode>,
        kNeighbors: Int = DEFAULT_K_NEIGHBORS,
        edgeThreshold: Float = CW_EDGE_THRESHOLD,
        maxIterations: Int = DEFAULT_MAX_ITERATIONS,
        seed: Long = DEFAULT_SEED,
    ): Map<String, List<String>> {
        if (nodes.isEmpty()) return emptyMap()
        // Sort by faceId ASC so integer index order == lexicographical faceId order.
        val sorted = nodes.sortedBy { it.faceId }
        val n = sorted.size
        if (n == 1) return linkedMapOf(sorted[0].faceId to listOf(sorted[0].faceId))

        val vecs = Array(n) { sorted[it].unitVector }
        val dim = vecs[0].size
        val k = kNeighbors.coerceAtLeast(1)

        // Build top-k outgoing neighbors >= edgeThreshold per node, then symmetrize.
        val adjMaps = Array(n) { HashMap<Int, Float>() }
        val candIdx = IntArray(n)
        val candScore = FloatArray(n)
        for (i in 0 until n) {
            val vi = vecs[i]
            var count = 0
            for (j in 0 until n) {
                if (i == j) continue
                val vj = vecs[j]
                var s = 0f
                var d = 0
                while (d < dim) {
                    s += vi[d] * vj[d]
                    d++
                }
                if (s >= edgeThreshold && s.isFinite()) {
                    candIdx[count] = j
                    candScore[count] = s
                    count++
                }
            }
            if (count == 0) continue

            // Keep top-k highest scoring neighbors (partial selection sort if count > k).
            val take = if (count <= k) count else k
            if (count > k) {
                for (a in 0 until take) {
                    var bestPos = a
                    var bestVal = candScore[a]
                    var bestId = candIdx[a]
                    for (b in a + 1 until count) {
                        val sb = candScore[b]
                        val ib = candIdx[b]
                        if (sb > bestVal || (sb == bestVal && ib < bestId)) {
                            bestPos = b
                            bestVal = sb
                            bestId = ib
                        }
                    }
                    if (bestPos != a) {
                        val ts = candScore[a]; candScore[a] = candScore[bestPos]; candScore[bestPos] = ts
                        val ti = candIdx[a]; candIdx[a] = candIdx[bestPos]; candIdx[bestPos] = ti
                    }
                }
            }
            for (t in 0 until take) {
                val nb = candIdx[t]
                val w = candScore[t]
                adjMaps[i][nb] = w
                val rev = adjMaps[nb][i]
                if (rev == null || w > rev) {
                    adjMaps[nb][i] = w
                }
            }
        }

        // Flatten adjacency into primitive arrays for tight zero-allocation CW loop.
        val adjNodes = Array(n) { i ->
            val m = adjMaps[i]
            IntArray(m.size).also { arr ->
                var p = 0
                for (key in m.keys) arr[p++] = key
            }
        }
        val adjWeights = Array(n) { i ->
            val m = adjMaps[i]
            val ns = adjNodes[i]
            FloatArray(ns.size) { idx -> m.getValue(ns[idx]) }
        }

        val labels = IntArray(n) { it }
        val order = IntArray(n) { it }
        val labelScores = DoubleArray(n)
        val seenStamp = IntArray(n)
        val touched = IntArray(n)
        var stamp = 0

        val rng = Random(seed)
        for (iter in 0 until maxIterations) {
            // Fisher-Yates shuffle with deterministic Random(seed).
            for (i in n - 1 downTo 1) {
                val j = rng.nextInt(i + 1)
                val tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
            }

            var changed = false
            for (pos in 0 until n) {
                val u = order[pos]
                val nbs = adjNodes[u]
                if (nbs.isEmpty()) continue
                val ws = adjWeights[u]
                stamp++
                var touchedCount = 0
                for (idx in nbs.indices) {
                    val lbl = labels[nbs[idx]]
                    if (seenStamp[lbl] != stamp) {
                        seenStamp[lbl] = stamp
                        labelScores[lbl] = ws[idx].toDouble()
                        touched[touchedCount++] = lbl
                    } else {
                        labelScores[lbl] += ws[idx].toDouble()
                    }
                }
                var bestLbl = touched[0]
                var bestW = labelScores[bestLbl]
                for (t in 1 until touchedCount) {
                    val lbl = touched[t]
                    val w = labelScores[lbl]
                    // Lexicographical tie-break: smaller index == smaller faceId.
                    if (w > bestW || (w == bestW && lbl < bestLbl)) {
                        bestLbl = lbl
                        bestW = w
                    }
                }
                if (bestLbl != labels[u]) {
                    labels[u] = bestLbl
                    changed = true
                }
            }
            if (!changed) break
        }

        val grouped = LinkedHashMap<String, MutableList<String>>()
        for (i in 0 until n) {
            val rootId = sorted[labels[i]].faceId
            grouped.getOrPut(rootId) { ArrayList() }.add(sorted[i].faceId)
        }
        return grouped
    }

    fun findUndoConflicts(
        targetSourceClusterId: String,
        targetTargetClusterId: String?,
        targetFaceIds: Set<String>,
        newerActiveOps: List<HistoryOpSummary>,
    ): List<String> {
        val targetClusters = HashSet<String>(2)
        if (targetSourceClusterId.isNotBlank()) targetClusters.add(targetSourceClusterId)
        if (!targetTargetClusterId.isNullOrBlank()) targetClusters.add(targetTargetClusterId)

        val blocking = ArrayList<String>()
        for (op in newerActiveOps) {
            val sharesCluster = (op.sourceClusterId.isNotBlank() && op.sourceClusterId in targetClusters) ||
                (!op.targetClusterId.isNullOrBlank() && op.targetClusterId in targetClusters)
            val sharesFace = targetFaceIds.isNotEmpty() && op.faceIds.any { it in targetFaceIds }
            if (sharesCluster || sharesFace) {
                blocking.add(op.opId)
            }
        }
        return blocking
    }
}

class DefaultFaceClusterEngine(
    private val mlIndexDb: EncryptedMlIndexDb,
    private val mlPrefs: MlPreferences,
) : FaceClusterEngine {

    override suspend fun assignOnline(
        fileId: String,
        faces: List<DetectedFace>,
        modelVer: String,
    ): Unit = mlIndexDb.indexMutationMutex.withLock {
        val nowMs = System.currentTimeMillis()
        mlIndexDb.withDb { sql ->
            sql.beginTransaction()
            try {
                val affectedClusters = HashSet<String>()

                // 1. Collect old clusters impacted by replacing this file's face rows.
                sql.rawQuery(
                    "SELECT cluster_id FROM face_embeddings WHERE file_id = ? AND cluster_id IS NOT NULL",
                    arrayOf(fileId),
                ).use { c ->
                    while (c.moveToNext()) {
                        affectedClusters.add(c.getString(0))
                    }
                }

                // 2. Always delete existing face rows for file_id (including when faces.isEmpty())
                //    so re-indexing never duplicates faces or leaves stale old-model_ver rows.
                sql.delete("face_embeddings", "file_id = ?", arrayOf(fileId))

                // 3. Match new faces against ALL non-merged clusters with face_count > 0
                //    (norm > 1e-6f; INCLUDING is_hidden = 1 so strangers stay hidden).
                if (faces.isNotEmpty()) {
                    val centroids = loadActiveCentroidsLocked(sql)
                    for (face in faces) {
                        if (face.embeddingInt8.size != FacePipelineUtils.SFACE_DIM) continue
                        if (!face.scale.isFinite() || face.scale <= 0f) continue
                        val deq = ChineseWhispersMath.dequantizeToFp32(face.embeddingInt8, face.scale)
                        val unitVec = ChineseWhispersMath.l2NormalizeOrNull(deq) ?: continue

                        val match = ChineseWhispersMath.bestMatchingCentroid(
                            unitVec = unitVec,
                            centroids = centroids,
                            threshold = ChineseWhispersMath.ONLINE_MATCH_THRESHOLD,
                        )

                        val faceId = UUID.randomUUID().toString()
                        sql.insert(
                            "face_embeddings",
                            null,
                            ContentValues().apply {
                                put("face_id", faceId)
                                put("file_id", fileId)
                                put("bbox_x", face.bboxX)
                                put("bbox_y", face.bboxY)
                                put("bbox_w", face.bboxW)
                                put("bbox_h", face.bboxH)
                                put("score", face.score)
                                put("embedding_int8", face.embeddingInt8)
                                put("scale", face.scale)
                                put("model_ver", modelVer)
                                if (match != null) {
                                    put("cluster_id", match.clusterId)
                                    affectedClusters.add(match.clusterId)
                                } else {
                                    putNull("cluster_id")
                                }
                                put("assigned_by", "ONLINE")
                                put("is_hidden", 0)
                                put("cw_checked_epoch", 0)
                                put("created_at_ms", nowMs)
                            },
                        )
                    }
                }

                // 4. Atomically update media_index_state.face_model_ver in the same transaction.
                sql.update(
                    "media_index_state",
                    ContentValues().apply {
                        put("face_model_ver", modelVer)
                        put("indexed_at_ms", nowMs)
                    },
                    "file_id = ?",
                    arrayOf(fileId),
                )

                // 5. Recompute sum_fp32/counts/cover from exact dequantized INT8 * scale rows
                //    for all affected clusters (both removed old and newly assigned).
                recomputeAffectedClustersLocked(sql, affectedClusters, nowMs)
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
    }

    override suspend fun refineUnassignedChineseWhispers(
        maxBatch: Int,
        kNeighbors: Int,
        forceFlush: Boolean,
    ): Unit = mlIndexDb.indexMutationMutex.withLock {
        val safeMaxBatch = maxBatch.coerceAtLeast(1)
        val safeK = kNeighbors.coerceAtLeast(1)
        val minFacesThreshold = mlPrefs.minFacesThreshold.coerceAtLeast(1)
        val nowMs = System.currentTimeMillis()

        mlIndexDb.withDb { sql ->
            var newUncheckedCount = 0
            var totalUnassigned = 0
            sql.rawQuery(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(CASE WHEN cw_checked_epoch = 0 THEN 1 ELSE 0 END), 0)
                FROM face_embeddings
                WHERE cluster_id IS NULL AND is_hidden = 0
                """.trimIndent(),
                null,
            ).use { c ->
                if (c.moveToFirst()) {
                    totalUnassigned = c.getInt(0)
                    newUncheckedCount = c.getInt(1)
                }
            }

            // Never run or bump ml_cw_epoch when zero new unchecked faces exist.
            if (newUncheckedCount == 0) return@withDb
            if (!forceFlush && totalUnassigned < minFacesThreshold) return@withDb

            val nodes = ArrayList<ChineseWhispersMath.FaceVectorNode>(minOf(totalUnassigned, safeMaxBatch))
            val vectorByFaceId = HashMap<String, Pair<ByteArray, Float>>()
            val invalidFaceIds = ArrayList<String>()

            // Non-starving selection: cw_checked_epoch = 0 first, then newest created_at_ms DESC, face_id ASC.
            // Inline validated Int literal (ERRORS.md #8).
            sql.rawQuery(
                """
                SELECT face_id, embedding_int8, scale
                FROM face_embeddings
                WHERE cluster_id IS NULL AND is_hidden = 0
                ORDER BY CASE WHEN cw_checked_epoch = 0 THEN 0 ELSE 1 END ASC,
                         created_at_ms DESC,
                         face_id ASC
                LIMIT $safeMaxBatch
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val faceId = c.getString(0)
                    val emb = c.getBlob(1)
                    val scale = c.getFloat(2)
                    if (emb.size != FacePipelineUtils.SFACE_DIM || !scale.isFinite() || scale <= 0f) {
                        invalidFaceIds.add(faceId)
                        continue
                    }
                    val deq = ChineseWhispersMath.dequantizeToFp32(emb, scale)
                    val unit = ChineseWhispersMath.l2NormalizeOrNull(deq)
                    if (unit == null) {
                        invalidFaceIds.add(faceId)
                        continue
                    }
                    nodes.add(ChineseWhispersMath.FaceVectorNode(faceId, unit))
                    vectorByFaceId[faceId] = emb to scale
                }
            }

            val centroids = loadActiveCentroidsLocked(sql)
            val components = ChineseWhispersMath.runChineseWhispers(
                nodes = nodes,
                kNeighbors = safeK,
                edgeThreshold = ChineseWhispersMath.CW_EDGE_THRESHOLD,
                maxIterations = ChineseWhispersMath.DEFAULT_MAX_ITERATIONS,
                seed = ChineseWhispersMath.DEFAULT_SEED,
            )

            sql.beginTransaction()
            try {
                val affectedClusters = HashSet<String>()
                val singletonFaceIds = ArrayList<String>()
                singletonFaceIds.addAll(invalidFaceIds)

                for (memberIds in components.values) {
                    if (memberIds.size < 2) {
                        singletonFaceIds.addAll(memberIds)
                        continue
                    }

                    val sumVec = FloatArray(FacePipelineUtils.SFACE_DIM)
                    for (fid in memberIds) {
                        val (emb, sc) = vectorByFaceId.getValue(fid)
                        for (i in 0 until FacePipelineUtils.SFACE_DIM) {
                            sumVec[i] += emb[i].toFloat() * sc
                        }
                    }
                    val compCentroid = ChineseWhispersMath.l2NormalizeOrNull(sumVec)
                    if (compCentroid == null) {
                        singletonFaceIds.addAll(memberIds)
                        continue
                    }

                    val match = ChineseWhispersMath.bestMatchingCentroid(
                        unitVec = compCentroid,
                        centroids = centroids,
                        threshold = ChineseWhispersMath.ONLINE_MATCH_THRESHOLD,
                    )
                    val targetClusterId = if (match != null) {
                        match.clusterId
                    } else {
                        val newClusterId = UUID.randomUUID().toString()
                        sql.insert(
                            "person_clusters",
                            null,
                            ContentValues().apply {
                                put("cluster_id", newClusterId)
                                putNull("display_name")
                                putNull("cover_face_id")
                                put("sum_fp32", ByteArray(FacePipelineUtils.SFACE_DIM * 4))
                                put("face_count", 0)
                                put("photo_count", 0)
                                put("is_pinned", 0)
                                put("is_hidden", 0)
                                putNull("is_merged_into")
                                put("mute_mode", "NONE")
                                put("updated_at_ms", nowMs)
                            },
                        )
                        newClusterId
                    }

                    for (chunk in EncryptedMlIndexDb.chunkedIds(memberIds)) {
                        val placeholders = chunk.joinToString(",") { "?" }
                        sql.update(
                            "face_embeddings",
                            ContentValues().apply {
                                put("cluster_id", targetClusterId)
                                put("assigned_by", "CHINESE_WHISPERS")
                            },
                            "face_id IN ($placeholders)",
                            chunk.toTypedArray(),
                        )
                    }
                    affectedClusters.add(targetClusterId)
                }

                if (singletonFaceIds.isNotEmpty()) {
                    val nextEpoch = mlPrefs.incrementCwEpoch()
                    for (chunk in EncryptedMlIndexDb.chunkedIds(singletonFaceIds)) {
                        val placeholders = chunk.joinToString(",") { "?" }
                        sql.update(
                            "face_embeddings",
                            ContentValues().apply {
                                put("cw_checked_epoch", nextEpoch)
                            },
                            "face_id IN ($placeholders)",
                            chunk.toTypedArray(),
                        )
                    }
                }

                recomputeAffectedClustersLocked(sql, affectedClusters, nowMs)
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
    }

    override suspend fun renameCluster(clusterId: String, newName: String?): Unit =
        mlIndexDb.indexMutationMutex.withLock {
            val nowMs = System.currentTimeMillis()
            val cleanName = newName?.trim()?.takeIf { it.isNotEmpty() }
            mlIndexDb.withDb { sql ->
                val cluster = loadClusterSnapshotLocked(sql, clusterId)
                    ?: throw IllegalArgumentException("Cluster not found: $clusterId")
                if (cluster.isMergedInto != null) {
                    throw IllegalArgumentException("Cannot rename tombstoned cluster: $clusterId")
                }
                sql.update(
                    "person_clusters",
                    ContentValues().apply {
                        if (cleanName != null) put("display_name", cleanName) else putNull("display_name")
                        put("updated_at_ms", nowMs)
                    },
                    "cluster_id = ?",
                    arrayOf(clusterId),
                )
            }
        }

    override suspend fun mergeClusters(sourceClusterId: String, targetClusterId: String): String =
        mlIndexDb.indexMutationMutex.withLock {
            require(sourceClusterId != targetClusterId) {
                "Cannot merge cluster into itself: $sourceClusterId"
            }
            val nowMs = System.currentTimeMillis()
            val opId = UUID.randomUUID().toString()
            mlIndexDb.withDb { sql ->
                sql.beginTransaction()
                try {
                    val source = loadClusterSnapshotLocked(sql, sourceClusterId)
                        ?: throw IllegalArgumentException("Source cluster not found: $sourceClusterId")
                    val target = loadClusterSnapshotLocked(sql, targetClusterId)
                        ?: throw IllegalArgumentException("Target cluster not found: $targetClusterId")
                    if (source.isMergedInto != null) {
                        throw IllegalArgumentException("Source cluster is tombstoned: $sourceClusterId")
                    }
                    if (target.isMergedInto != null) {
                        throw IllegalArgumentException("Target cluster is tombstoned: $targetClusterId")
                    }

                    val movedFaces = ArrayList<FaceSnapshot>()
                    sql.rawQuery(
                        "SELECT face_id, cluster_id, assigned_by, is_hidden FROM face_embeddings WHERE cluster_id = ?",
                        arrayOf(sourceClusterId),
                    ).use { c ->
                        while (c.moveToNext()) {
                            movedFaces.add(
                                FaceSnapshot(
                                    faceId = c.getString(0),
                                    prevClusterId = if (c.isNull(1)) null else c.getString(1),
                                    prevAssignedBy = c.getString(2),
                                    prevHidden = c.getInt(3) != 0,
                                ),
                            )
                        }
                    }

                    val snapshotJson = buildSnapshotJson(
                        sourceCluster = source,
                        targetPrev = target,
                        faces = movedFaces,
                    )

                    sql.update(
                        "person_clusters",
                        ContentValues().apply {
                            put("is_merged_into", targetClusterId)
                            put("sum_fp32", ByteArray(FacePipelineUtils.SFACE_DIM * 4))
                            put("face_count", 0)
                            put("photo_count", 0)
                            putNull("cover_face_id")
                            put("updated_at_ms", nowMs)
                        },
                        "cluster_id = ?",
                        arrayOf(sourceClusterId),
                    )
                    sql.update(
                        "face_embeddings",
                        ContentValues().apply {
                            put("cluster_id", targetClusterId)
                            put("assigned_by", "USER")
                        },
                        "cluster_id = ?",
                        arrayOf(sourceClusterId),
                    )

                    recomputeAffectedClustersLocked(sql, setOf(targetClusterId), nowMs)
                    insertHistoryLocked(
                        sql = sql,
                        opId = opId,
                        opType = "MERGE",
                        sourceClusterId = sourceClusterId,
                        targetClusterId = targetClusterId,
                        snapshotJson = snapshotJson,
                        nowMs = nowMs,
                    )
                    sql.setTransactionSuccessful()
                } finally {
                    sql.endTransaction()
                }
            }
            opId
        }

    override suspend fun reassignFace(faceId: String, targetClusterId: String?): String =
        mlIndexDb.indexMutationMutex.withLock {
            val nowMs = System.currentTimeMillis()
            val opId = UUID.randomUUID().toString()
            mlIndexDb.withDb { sql ->
                sql.beginTransaction()
                try {
                    val face = loadFaceSnapshotLocked(sql, faceId)
                        ?: throw IllegalArgumentException("Face not found: $faceId")
                    val isSplit = targetClusterId == null

                    val targetPrev = if (!isSplit) {
                        val t = loadClusterSnapshotLocked(sql, targetClusterId!!)
                            ?: throw IllegalArgumentException("Target cluster not found: $targetClusterId")
                        if (t.isMergedInto != null) {
                            throw IllegalArgumentException("Target cluster is tombstoned: $targetClusterId")
                        }
                        t
                    } else {
                        null
                    }

                    val sourcePrev = face.prevClusterId?.let { loadClusterSnapshotLocked(sql, it) }

                    val effectiveTargetId = if (isSplit) {
                        val newClusterId = UUID.randomUUID().toString()
                        sql.insert(
                            "person_clusters",
                            null,
                            ContentValues().apply {
                                put("cluster_id", newClusterId)
                                putNull("display_name")
                                putNull("cover_face_id")
                                put("sum_fp32", ByteArray(FacePipelineUtils.SFACE_DIM * 4))
                                put("face_count", 0)
                                put("photo_count", 0)
                                put("is_pinned", 0)
                                put("is_hidden", 0)
                                putNull("is_merged_into")
                                put("mute_mode", "NONE")
                                put("updated_at_ms", nowMs)
                            },
                        )
                        newClusterId
                    } else {
                        targetClusterId!!
                    }

                    val snapshotJson = buildSnapshotJson(
                        sourceCluster = sourcePrev,
                        targetPrev = targetPrev,
                        faces = listOf(face),
                    )

                    sql.update(
                        "face_embeddings",
                        ContentValues().apply {
                            put("cluster_id", effectiveTargetId)
                            put("assigned_by", "USER")
                        },
                        "face_id = ?",
                        arrayOf(faceId),
                    )

                    val affected = HashSet<String>(2)
                    face.prevClusterId?.let { affected.add(it) }
                    affected.add(effectiveTargetId)
                    // Retain 0-face clusters cleanly for undo.
                    recomputeAffectedClustersLocked(sql, affected, nowMs)

                    insertHistoryLocked(
                        sql = sql,
                        opId = opId,
                        opType = if (isSplit) "SPLIT" else "REASSIGN",
                        sourceClusterId = face.prevClusterId ?: "",
                        targetClusterId = effectiveTargetId,
                        snapshotJson = snapshotJson,
                        nowMs = nowMs,
                    )
                    sql.setTransactionSuccessful()
                } finally {
                    sql.endTransaction()
                }
            }
            opId
        }

    override suspend fun hideFace(faceId: String, hidden: Boolean): String =
        mlIndexDb.indexMutationMutex.withLock {
            val nowMs = System.currentTimeMillis()
            val opId = UUID.randomUUID().toString()
            mlIndexDb.withDb { sql ->
                sql.beginTransaction()
                try {
                    val face = loadFaceSnapshotLocked(sql, faceId)
                        ?: throw IllegalArgumentException("Face not found: $faceId")
                    val snapshotJson = buildSnapshotJson(
                        sourceCluster = null,
                        targetPrev = null,
                        faces = listOf(face),
                    )

                    sql.update(
                        "face_embeddings",
                        ContentValues().apply {
                            put("is_hidden", if (hidden) 1 else 0)
                        },
                        "face_id = ?",
                        arrayOf(faceId),
                    )

                    if (face.prevClusterId != null) {
                        recomputeAffectedClustersLocked(sql, setOf(face.prevClusterId), nowMs)
                    }

                    insertHistoryLocked(
                        sql = sql,
                        opId = opId,
                        opType = "HIDE_FACE",
                        sourceClusterId = face.prevClusterId ?: "",
                        targetClusterId = null,
                        snapshotJson = snapshotJson,
                        nowMs = nowMs,
                    )
                    sql.setTransactionSuccessful()
                } finally {
                    sql.endTransaction()
                }
            }
            opId
        }

    override suspend fun undoOperation(opId: String): UndoResult =
        mlIndexDb.indexMutationMutex.withLock {
            val nowMs = System.currentTimeMillis()
            mlIndexDb.withDb { sql ->
                sql.beginTransaction()
                try {
                    var targetRowId = -1L
                    var sourceClusterId = ""
                    var targetClusterId: String? = null
                    var snapshotJsonStr = ""
                    var undone = 0

                    sql.rawQuery(
                        """
                        SELECT rowid, source_cluster_id, target_cluster_id, snapshot_json, undone
                        FROM cluster_history
                        WHERE op_id = ?
                        """.trimIndent(),
                        arrayOf(opId),
                    ).use { c ->
                        if (!c.moveToFirst()) {
                            throw IllegalArgumentException("History operation not found: $opId")
                        }
                        targetRowId = c.getLong(0)
                        sourceClusterId = c.getString(1)
                        targetClusterId = if (c.isNull(2)) null else c.getString(2)
                        snapshotJsonStr = c.getString(3)
                        undone = c.getInt(4)
                    }
                    if (undone != 0) {
                        throw IllegalArgumentException("History operation already undone: $opId")
                    }

                    val snapshotObj = JSONObject(snapshotJsonStr)
                    val targetFaces = parseFaceSnapshots(snapshotObj)
                    val targetFaceIds = targetFaces.map { it.faceId }.toSet()

                    // Inline validated Long literal for rowid comparison (ERRORS.md #8).
                    val newerOps = ArrayList<ChineseWhispersMath.HistoryOpSummary>()
                    sql.rawQuery(
                        """
                        SELECT op_id, source_cluster_id, target_cluster_id, snapshot_json
                        FROM cluster_history
                        WHERE undone = 0 AND rowid > $targetRowId
                        ORDER BY rowid ASC
                        """.trimIndent(),
                        null,
                    ).use { c ->
                        while (c.moveToNext()) {
                            val nOpId = c.getString(0)
                            val nSource = c.getString(1)
                            val nTarget = if (c.isNull(2)) null else c.getString(2)
                            val nSnap = JSONObject(c.getString(3))
                            val nFaceIds = parseFaceIds(nSnap)
                            newerOps.add(
                                ChineseWhispersMath.HistoryOpSummary(
                                    opId = nOpId,
                                    sourceClusterId = nSource,
                                    targetClusterId = nTarget,
                                    faceIds = nFaceIds,
                                ),
                            )
                        }
                    }

                    val conflicts = ChineseWhispersMath.findUndoConflicts(
                        targetSourceClusterId = sourceClusterId,
                        targetTargetClusterId = targetClusterId,
                        targetFaceIds = targetFaceIds,
                        newerActiveOps = newerOps,
                    )
                    if (conflicts.isNotEmpty()) {
                        return@withDb UndoResult.Conflict(conflicts)
                    }

                    val affectedClusters = HashSet<String>()
                    if (sourceClusterId.isNotBlank()) affectedClusters.add(sourceClusterId)
                    if (!targetClusterId.isNullOrBlank()) affectedClusters.add(targetClusterId!!)

                    snapshotObj.optJSONObject("sourceCluster")?.let { scJson ->
                        val snap = parseClusterSnapshot(scJson)
                        restoreClusterMetadataLocked(sql, snap, nowMs)
                        affectedClusters.add(snap.clusterId)
                    }
                    snapshotObj.optJSONObject("targetPrev")?.let { tpJson ->
                        val snap = parseClusterSnapshot(tpJson)
                        restoreClusterMetadataLocked(sql, snap, nowMs)
                        affectedClusters.add(snap.clusterId)
                    }

                    // Restore each face still present in face_embeddings (skip purged faces).
                    for (face in targetFaces) {
                        var exists = false
                        var currentClusterId: String? = null
                        sql.rawQuery(
                            "SELECT cluster_id FROM face_embeddings WHERE face_id = ?",
                            arrayOf(face.faceId),
                        ).use { c ->
                            if (c.moveToFirst()) {
                                exists = true
                                currentClusterId = if (c.isNull(0)) null else c.getString(0)
                            }
                        }
                        if (!exists) continue
                        currentClusterId?.let { affectedClusters.add(it) }
                        face.prevClusterId?.let { affectedClusters.add(it) }

                        sql.update(
                            "face_embeddings",
                            ContentValues().apply {
                                if (face.prevClusterId != null) put("cluster_id", face.prevClusterId) else putNull("cluster_id")
                                put("assigned_by", face.prevAssignedBy)
                                put("is_hidden", if (face.prevHidden) 1 else 0)
                            },
                            "face_id = ?",
                            arrayOf(face.faceId),
                        )
                    }

                    // ALWAYS recompute sum_fp32/face_count/photo_count/cover_face_id from current face_embeddings.
                    recomputeAffectedClustersLocked(sql, affectedClusters, nowMs)

                    sql.update(
                        "cluster_history",
                        ContentValues().apply { put("undone", 1) },
                        "op_id = ?",
                        arrayOf(opId),
                    )
                    sql.setTransactionSuccessful()
                    UndoResult.Restored
                } finally {
                    sql.endTransaction()
                }
            }
        }

    override suspend fun setClustersHidden(clusterIds: Set<String>, hidden: Boolean): Unit =
        mlIndexDb.indexMutationMutex.withLock {
            if (clusterIds.isEmpty()) return@withLock
            val nowMs = System.currentTimeMillis()
            mlIndexDb.withDb { sql ->
                sql.beginTransaction()
                try {
                    for (chunk in EncryptedMlIndexDb.chunkedIds(clusterIds)) {
                        val placeholders = chunk.joinToString(",") { "?" }
                        sql.update(
                            "person_clusters",
                            ContentValues().apply {
                                put("is_hidden", if (hidden) 1 else 0)
                                put("updated_at_ms", nowMs)
                            },
                            "cluster_id IN ($placeholders)",
                            chunk.toTypedArray(),
                        )
                    }
                    sql.setTransactionSuccessful()
                } finally {
                    sql.endTransaction()
                }
            }
        }

    override suspend fun setClusterPinned(clusterId: String, pinned: Boolean): Unit =
        mlIndexDb.indexMutationMutex.withLock {
            val nowMs = System.currentTimeMillis()
            mlIndexDb.withDb { sql ->
                val cluster = loadClusterSnapshotLocked(sql, clusterId)
                    ?: throw IllegalArgumentException("Cluster not found: $clusterId")
                if (cluster.isMergedInto != null) {
                    throw IllegalArgumentException("Cannot pin tombstoned cluster: $clusterId")
                }
                sql.update(
                    "person_clusters",
                    ContentValues().apply {
                        put("is_pinned", if (pinned) 1 else 0)
                        put("updated_at_ms", nowMs)
                    },
                    "cluster_id = ?",
                    arrayOf(clusterId),
                )
            }
        }

    private fun loadActiveCentroidsLocked(sql: SQLiteDatabase): List<ChineseWhispersMath.ActiveCentroid> {
        val out = ArrayList<ChineseWhispersMath.ActiveCentroid>()
        // No 200 cap; includes is_hidden = 1 so strangers stay hidden; zombie guard face_count > 0 AND norm > 1e-6f.
        sql.rawQuery(
            """
            SELECT cluster_id, sum_fp32
            FROM person_clusters
            WHERE is_merged_into IS NULL AND face_count > 0
            ORDER BY cluster_id ASC
            """.trimIndent(),
            null,
        ).use { c ->
            while (c.moveToNext()) {
                val clusterId = c.getString(0)
                val sumBlob = c.getBlob(1)
                if (sumBlob.size != FacePipelineUtils.SFACE_DIM * 4) continue
                val sumVec = ChineseWhispersMath.readSumFp32Blob(sumBlob)
                val unit = ChineseWhispersMath.l2NormalizeOrNull(sumVec) ?: continue
                out.add(ChineseWhispersMath.ActiveCentroid(clusterId, unit))
            }
        }
        return out
    }

    private fun recomputeAffectedClustersLocked(
        sql: SQLiteDatabase,
        clusterIds: Set<String>,
        nowMs: Long,
    ) {
        for (clusterId in clusterIds) {
            if (clusterId.isBlank()) continue
            var exists = false
            var currentCover: String? = null
            sql.rawQuery(
                "SELECT cover_face_id FROM person_clusters WHERE cluster_id = ?",
                arrayOf(clusterId),
            ).use { c ->
                if (c.moveToFirst()) {
                    exists = true
                    currentCover = if (c.isNull(0)) null else c.getString(0)
                }
            }
            if (!exists) continue

            val vectors = ArrayList<Pair<ByteArray, Float>>()
            val distinctFiles = HashSet<String>()
            var bestFaceId: String? = null
            var coverStillValid = false

            sql.rawQuery(
                """
                SELECT face_id, file_id, embedding_int8, scale
                FROM face_embeddings
                WHERE cluster_id = ? AND is_hidden = 0
                ORDER BY score DESC, face_id ASC
                """.trimIndent(),
                arrayOf(clusterId),
            ).use { c ->
                while (c.moveToNext()) {
                    val faceId = c.getString(0)
                    val fileId = c.getString(1)
                    val emb = c.getBlob(2)
                    val scale = c.getFloat(3)
                    if (bestFaceId == null) bestFaceId = faceId
                    if (faceId == currentCover) coverStillValid = true
                    distinctFiles.add(fileId)
                    vectors.add(emb to scale)
                }
            }

            val sumFp32 = EncryptedMlIndexDb.recomputeClusterSumFp32(vectors)
            val newCover = if (coverStillValid) currentCover else bestFaceId
            sql.update(
                "person_clusters",
                ContentValues().apply {
                    put("sum_fp32", sumFp32)
                    put("face_count", vectors.size)
                    put("photo_count", distinctFiles.size)
                    if (newCover != null) put("cover_face_id", newCover) else putNull("cover_face_id")
                    put("updated_at_ms", nowMs)
                },
                "cluster_id = ?",
                arrayOf(clusterId),
            )
        }
    }

    private fun insertHistoryLocked(
        sql: SQLiteDatabase,
        opId: String,
        opType: String,
        sourceClusterId: String,
        targetClusterId: String?,
        snapshotJson: String,
        nowMs: Long,
    ) {
        sql.insert(
            "cluster_history",
            null,
            ContentValues().apply {
                put("op_id", opId)
                put("op_type", opType)
                put("source_cluster_id", sourceClusterId)
                if (targetClusterId != null) put("target_cluster_id", targetClusterId) else putNull("target_cluster_id")
                put("snapshot_json", snapshotJson)
                put("created_at_ms", nowMs)
                put("undone", 0)
            },
        )
    }

    private data class ClusterSnapshot(
        val clusterId: String,
        val displayName: String?,
        val coverFaceId: String?,
        val isPinned: Boolean,
        val isHidden: Boolean,
        val isMergedInto: String?,
        val muteMode: String,
    )

    private data class FaceSnapshot(
        val faceId: String,
        val prevClusterId: String?,
        val prevAssignedBy: String,
        val prevHidden: Boolean,
    )

    private fun loadClusterSnapshotLocked(sql: SQLiteDatabase, clusterId: String): ClusterSnapshot? =
        sql.rawQuery(
            """
            SELECT cluster_id, display_name, cover_face_id, is_pinned, is_hidden, is_merged_into, mute_mode
            FROM person_clusters
            WHERE cluster_id = ?
            """.trimIndent(),
            arrayOf(clusterId),
        ).use { c ->
            if (!c.moveToFirst()) return@use null
            ClusterSnapshot(
                clusterId = c.getString(0),
                displayName = if (c.isNull(1)) null else c.getString(1),
                coverFaceId = if (c.isNull(2)) null else c.getString(2),
                isPinned = c.getInt(3) != 0,
                isHidden = c.getInt(4) != 0,
                isMergedInto = if (c.isNull(5)) null else c.getString(5),
                muteMode = c.getString(6),
            )
        }

    private fun loadFaceSnapshotLocked(sql: SQLiteDatabase, faceId: String): FaceSnapshot? =
        sql.rawQuery(
            "SELECT face_id, cluster_id, assigned_by, is_hidden FROM face_embeddings WHERE face_id = ?",
            arrayOf(faceId),
        ).use { c ->
            if (!c.moveToFirst()) return@use null
            FaceSnapshot(
                faceId = c.getString(0),
                prevClusterId = if (c.isNull(1)) null else c.getString(1),
                prevAssignedBy = c.getString(2),
                prevHidden = c.getInt(3) != 0,
            )
        }

    private fun restoreClusterMetadataLocked(sql: SQLiteDatabase, snap: ClusterSnapshot, nowMs: Long) {
        sql.update(
            "person_clusters",
            ContentValues().apply {
                if (snap.displayName != null) put("display_name", snap.displayName) else putNull("display_name")
                if (snap.coverFaceId != null) put("cover_face_id", snap.coverFaceId) else putNull("cover_face_id")
                put("is_pinned", if (snap.isPinned) 1 else 0)
                put("is_hidden", if (snap.isHidden) 1 else 0)
                if (snap.isMergedInto != null) put("is_merged_into", snap.isMergedInto) else putNull("is_merged_into")
                put("mute_mode", snap.muteMode)
                put("updated_at_ms", nowMs)
            },
            "cluster_id = ?",
            arrayOf(snap.clusterId),
        )
    }

    private fun buildSnapshotJson(
        sourceCluster: ClusterSnapshot?,
        targetPrev: ClusterSnapshot?,
        faces: List<FaceSnapshot>,
    ): String {
        val root = JSONObject()
        if (sourceCluster != null) root.put("sourceCluster", clusterToJson(sourceCluster))
        if (targetPrev != null) root.put("targetPrev", clusterToJson(targetPrev))
        val arr = JSONArray()
        for (f in faces) {
            arr.put(
                JSONObject().apply {
                    put("faceId", f.faceId)
                    if (f.prevClusterId != null) put("prevClusterId", f.prevClusterId) else put("prevClusterId", JSONObject.NULL)
                    put("prevAssignedBy", f.prevAssignedBy)
                    put("prevHidden", f.prevHidden)
                },
            )
        }
        root.put("faces", arr)
        return root.toString()
    }

    private fun clusterToJson(c: ClusterSnapshot): JSONObject = JSONObject().apply {
        put("clusterId", c.clusterId)
        if (c.displayName != null) put("displayName", c.displayName) else put("displayName", JSONObject.NULL)
        if (c.coverFaceId != null) put("coverFaceId", c.coverFaceId) else put("coverFaceId", JSONObject.NULL)
        put("isPinned", c.isPinned)
        put("isHidden", c.isHidden)
        if (c.isMergedInto != null) put("isMergedInto", c.isMergedInto) else put("isMergedInto", JSONObject.NULL)
        put("muteMode", c.muteMode)
    }

    private fun parseClusterSnapshot(obj: JSONObject): ClusterSnapshot = ClusterSnapshot(
        clusterId = obj.getString("clusterId"),
        displayName = if (obj.isNull("displayName")) null else obj.getString("displayName"),
        coverFaceId = if (obj.isNull("coverFaceId")) null else obj.getString("coverFaceId"),
        isPinned = obj.getBoolean("isPinned"),
        isHidden = obj.getBoolean("isHidden"),
        isMergedInto = if (obj.isNull("isMergedInto")) null else obj.getString("isMergedInto"),
        muteMode = obj.getString("muteMode"),
    )

    private fun parseFaceSnapshots(root: JSONObject): List<FaceSnapshot> {
        val arr = root.optJSONArray("faces") ?: return emptyList()
        val out = ArrayList<FaceSnapshot>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            out.add(
                FaceSnapshot(
                    faceId = obj.getString("faceId"),
                    prevClusterId = if (obj.isNull("prevClusterId")) null else obj.getString("prevClusterId"),
                    prevAssignedBy = obj.getString("prevAssignedBy"),
                    prevHidden = obj.getBoolean("prevHidden"),
                ),
            )
        }
        return out
    }

    private fun parseFaceIds(root: JSONObject): Set<String> {
        val arr = root.optJSONArray("faces") ?: return emptySet()
        val out = HashSet<String>(arr.length())
        for (i in 0 until arr.length()) {
            out.add(arr.getJSONObject(i).getString("faceId"))
        }
        return out
    }
}
