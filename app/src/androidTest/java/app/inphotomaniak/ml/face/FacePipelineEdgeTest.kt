package app.inphotomaniak.ml.face

import android.content.ContentValues
import android.content.Context
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.prefs.MlPreferences
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.KeyStore
import kotlin.math.cos
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class FacePipelineEdgeTest {

    private lateinit var context: Context
    private val testDbName = "test_face_cluster.db"
    private val testKeysPrefs = "test_face_ml_keys"
    private val testSettingsPrefs = "test_face_ml_settings"
    private val testKeyAlias = "test_face_photomaniak_key"

    private lateinit var db: EncryptedMlIndexDb
    private lateinit var prefs: MlPreferences
    private lateinit var engine: DefaultFaceClusterEngine

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        cleanupArtifacts()
        db = EncryptedMlIndexDb(
            context = context,
            keyAlias = testKeyAlias,
            dbName = testDbName,
            prefsName = testKeysPrefs,
        )
        prefs = MlPreferences(context.getSharedPreferences(testSettingsPrefs, Context.MODE_PRIVATE))
        engine = DefaultFaceClusterEngine(db, prefs)
    }

    @After
    fun tearDown() {
        runCatching { db.resetWipeLatch() }
        runCatching { db.closeAndDeleteAllFiles() }
        cleanupArtifacts()
    }

    private fun cleanupArtifacts() {
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { suffix ->
            File(dbFile.absolutePath + suffix).delete()
        }
        context.deleteSharedPreferences(testKeysPrefs)
        context.deleteSharedPreferences(testSettingsPrefs)
        runCatching {
            val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            if (ks.containsAlias(testKeyAlias)) ks.deleteEntry(testKeyAlias)
        }
    }

    private fun unitVecAngle(angleDeg: Double): FloatArray {
        val v = FloatArray(128)
        val rad = Math.toRadians(angleDeg)
        v[0] = cos(rad).toFloat()
        v[1] = sin(rad).toFloat()
        return v
    }

    private fun unitVecBasis(dim: Int, angleOffsetDeg: Double = 0.0): FloatArray {
        val v = FloatArray(128)
        val next = (dim + 1) % 128
        val rad = Math.toRadians(angleOffsetDeg)
        v[dim] = cos(rad).toFloat()
        v[next] = sin(rad).toFloat()
        return v
    }

    private fun detectedFace(
        vec: FloatArray,
        score: Float = 0.95f,
        bboxX: Float = 0.1f,
        bboxY: Float = 0.1f,
    ): DetectedFace {
        val (int8, scale) = FacePipelineUtils.quantizeInt8128(vec)
        return DetectedFace(
            bboxX = bboxX,
            bboxY = bboxY,
            bboxW = 0.2f,
            bboxH = 0.2f,
            score = score,
            embeddingInt8 = int8,
            scale = scale,
        )
    }

    private fun readSumFp32(clusterId: String): FloatArray = db.withDb { sql ->
        sql.rawQuery(
            "SELECT sum_fp32 FROM person_clusters WHERE cluster_id = ?",
            arrayOf(clusterId),
        ).use { c ->
            assertTrue("Missing cluster $clusterId", c.moveToFirst())
            val bytes = c.getBlob(0)
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            FloatArray(128) { buf.float }
        }
    }

    private data class ClusterRow(
        val clusterId: String,
        val displayName: String?,
        val coverFaceId: String?,
        val faceCount: Int,
        val photoCount: Int,
        val isPinned: Int,
        val isHidden: Int,
        val isMergedInto: String?,
    )

    private fun readCluster(clusterId: String): ClusterRow? = db.withDb { sql ->
        sql.rawQuery(
            """
            SELECT cluster_id, display_name, cover_face_id, face_count, photo_count, is_pinned, is_hidden, is_merged_into
            FROM person_clusters WHERE cluster_id = ?
            """.trimIndent(),
            arrayOf(clusterId),
        ).use { c ->
            if (!c.moveToFirst()) return@use null
            ClusterRow(
                clusterId = c.getString(0),
                displayName = if (c.isNull(1)) null else c.getString(1),
                coverFaceId = if (c.isNull(2)) null else c.getString(2),
                faceCount = c.getInt(3),
                photoCount = c.getInt(4),
                isPinned = c.getInt(5),
                isHidden = c.getInt(6),
                isMergedInto = if (c.isNull(7)) null else c.getString(7),
            )
        }
    }

    private fun readFaceIdsForFile(fileId: String): List<String> = db.withDb { sql ->
        val out = mutableListOf<String>()
        sql.rawQuery("SELECT face_id FROM face_embeddings WHERE file_id = ? ORDER BY face_id", arrayOf(fileId)).use { c ->
            while (c.moveToNext()) out.add(c.getString(0))
        }
        out
    }

    private fun readFaceCluster(faceId: String): String? = db.withDb { sql ->
        sql.rawQuery("SELECT cluster_id FROM face_embeddings WHERE face_id = ?", arrayOf(faceId)).use { c ->
            if (!c.moveToFirst() || c.isNull(0)) null else c.getString(0)
        }
    }

    private fun readFaceHidden(faceId: String): Int = db.withDb { sql ->
        sql.rawQuery("SELECT is_hidden FROM face_embeddings WHERE face_id = ?", arrayOf(faceId)).use { c ->
            assertTrue(c.moveToFirst())
            c.getInt(0)
        }
    }

    @Test
    fun yuNetDecoderCapsAtTop50FiltersSmallLowScoreAndSuppressesOverlap() {
        val dummyLms = Array(5) { Point2f(10f, 10f) }
        val raw = mutableListOf<YuNetDecoder.RawFaceDetection>()

        // 75 valid non-overlapping faces in a 384x384 image with distinct scores 0.701..0.997
        for (i in 0 until 75) {
            val col = i % 10
            val row = i / 10
            val x = (col * 36).toFloat()
            val y = (row * 44).toFloat()
            val score = 0.701f + i * 0.003f
            raw.add(YuNetDecoder.RawFaceDetection(x, y, 28f, 28f, score, dummyLms))
        }
        // Add low-score face (< 0.70)
        raw.add(YuNetDecoder.RawFaceDetection(0f, 340f, 30f, 30f, 0.69f, dummyLms))
        // Add too-small face (< 20px)
        raw.add(YuNetDecoder.RawFaceDetection(50f, 340f, 19f, 30f, 0.99f, dummyLms))
        // Add overlapping duplicate of highest-score detection (i=74: col=4, row=7 -> x=144, y=308)
        raw.add(YuNetDecoder.RawFaceDetection(145f, 309f, 28f, 28f, 0.9215f, dummyLms))

        val decoded = YuNetDecoder.filterNmsAndNormalize(raw, srcWidth = 384, srcHeight = 384)
        assertEquals(50, decoded.size)
        // Highest score must be index 74 (0.701 + 74*0.003 = 0.923), NOT the 0.99 small face
        assertEquals(0.923f, decoded[0].score, 1e-4f)
        // Strictly descending scores
        for (i in 1 until decoded.size) {
            assertTrue(decoded[i - 1].score >= decoded[i].score)
        }
        // Overlapping duplicate (0.9215) suppressed
        assertFalse(decoded.any { kotlin.math.abs(it.score - 0.9215f) < 1e-4f })
    }

    @Test
    fun assignOnlineMatchesHiddenStrangerIgnoresZombieAndUsesExactDequantizedSum() = runBlocking {
        val vecA = unitVecAngle(5.0)
        val faceA = detectedFace(vecA)
        // Seed hidden stranger cluster with faceA
        engine.assignOnline("f_stranger_1", listOf(faceA), "sface-v1")
        engine.assignOnline("f_stranger_2", listOf(detectedFace(unitVecAngle(7.0))), "sface-v1")
        engine.refineUnassignedChineseWhispers(forceFlush = true)

        val strangerFaceId = readFaceIdsForFile("f_stranger_1").single()
        val strangerClusterId = readFaceCluster(strangerFaceId)!!
        engine.setClustersHidden(setOf(strangerClusterId), hidden = true)
        assertEquals(1, readCluster(strangerClusterId)!!.isHidden)

        // Seed a zombie cluster (face_count = 0, zero sum_fp32)
        db.withDb { sql ->
            sql.insert(
                "person_clusters",
                null,
                ContentValues().apply {
                    put("cluster_id", "zombie")
                    put("sum_fp32", ByteArray(512))
                    put("face_count", 0)
                    put("photo_count", 0)
                    put("updated_at_ms", 1000L)
                },
            )
        }

        // New face matching hidden stranger should be absorbed into the hidden cluster!
        val faceA3 = detectedFace(unitVecAngle(9.0))
        engine.assignOnline("f_stranger_3", listOf(faceA3), "sface-v1")
        val strangerFace3Id = readFaceIdsForFile("f_stranger_3").single()
        assertEquals(strangerClusterId, readFaceCluster(strangerFace3Id))
        assertEquals(3, readCluster(strangerClusterId)!!.faceCount)

        // Verify sum_fp32 equals exact dequantized INT8 * scale sum of all 3 faces
        val pairs = db.withDb { sql ->
            val list = mutableListOf<Pair<ByteArray, Float>>()
            sql.rawQuery(
                "SELECT embedding_int8, scale FROM face_embeddings WHERE cluster_id = ? AND is_hidden = 0 ORDER BY score DESC, face_id ASC",
                arrayOf(strangerClusterId),
            ).use { c ->
                while (c.moveToNext()) list.add(c.getBlob(0) to c.getFloat(1))
            }
            list
        }
        val expectedBytes = EncryptedMlIndexDb.recomputeClusterSumFp32(pairs)
        val expectedBuf = ByteBuffer.wrap(expectedBytes).order(ByteOrder.LITTLE_ENDIAN)
        val actualSum = readSumFp32(strangerClusterId)
        for (i in 0 until 128) {
            assertEquals(expectedBuf.float, actualSum[i], 0f)
        }

        // Zero-norm vector must be skipped safely (no NaN embedding inserted)
        val zeroFace = DetectedFace(0.1f, 0.1f, 0.2f, 0.2f, 0.9f, ByteArray(128), 1f)
        engine.assignOnline("f_zero", listOf(zeroFace), "sface-v1")
        assertTrue(readFaceIdsForFile("f_zero").isEmpty())
    }

    @Test
    fun cwZeroNewFacesSkipsWithoutIncrementingEpochAndHandlesSmallLibraryFlush() = runBlocking {
        prefs.minFacesThreshold = 3
        val v1 = unitVecBasis(0)
        val v2 = unitVecBasis(0, 4.0)
        engine.assignOnline("p1", listOf(detectedFace(v1)), "sface-v1")
        engine.assignOnline("p2", listOf(detectedFace(v2)), "sface-v1")
        engine.assignOnline("p_solo", listOf(detectedFace(unitVecBasis(50))), "sface-v1")

        // totalUnassigned == 3 == minFacesThreshold -> CW runs
        engine.refineUnassignedChineseWhispers(forceFlush = false)
        val epochAfterFirst = prefs.cwEpoch
        assertEquals(1L, epochAfterFirst)
        assertNotNull(readFaceCluster(readFaceIdsForFile("p1").single()))
        assertEquals(
            readFaceCluster(readFaceIdsForFile("p1").single()),
            readFaceCluster(readFaceIdsForFile("p2").single()),
        )
        assertNull(readFaceCluster(readFaceIdsForFile("p_solo").single()))

        // Zero new unchecked faces -> must NOT increment ml_cw_epoch
        engine.refineUnassignedChineseWhispers(forceFlush = false)
        engine.refineUnassignedChineseWhispers(forceFlush = true)
        assertEquals(epochAfterFirst, prefs.cwEpoch)
    }

    @Test
    fun cwNonStarvingAcrossMoreThan500Singletons() = runBlocking {
        // Insert 520 already-checked singletons (orthogonal via 2D combos)
        val baseTime = 1_000_000L
        db.withDb { sql ->
            sql.beginTransaction()
            try {
                for (i in 0 until 520) {
                    val vec = FloatArray(128)
                    val a = i % 128
                    val b = (i / 128 + 1) % 128
                    vec[a] = 0.8f
                    vec[b] = if (i % 2 == 0) 0.6f else -0.6f
                    val (q, sc) = FacePipelineUtils.quantizeInt8128(vec)
                    sql.insert(
                        "face_embeddings",
                        null,
                        ContentValues().apply {
                            put("face_id", "singleton_$i")
                            put("file_id", "file_s_$i")
                            put("bbox_x", 0.1f)
                            put("bbox_y", 0.1f)
                            put("bbox_w", 0.2f)
                            put("bbox_h", 0.2f)
                            put("score", 0.9f)
                            put("embedding_int8", q)
                            put("scale", sc)
                            put("model_ver", "sface-v1")
                            putNull("cluster_id")
                            put("assigned_by", "ONLINE")
                            put("is_hidden", 0)
                            put("cw_checked_epoch", 1)
                            put("created_at_ms", baseTime + 5000 + i)
                        },
                    )
                }
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
        // Add 2 brand new unchecked matching faces with OLDER created_at_ms
        val pairVec = unitVecBasis(120)
        engine.assignOnline("new_pair_1", listOf(detectedFace(pairVec)), "sface-v1")
        engine.assignOnline("new_pair_2", listOf(detectedFace(unitVecBasis(120, 3.0))), "sface-v1")
        // Force older timestamps to prove cw_checked_epoch == 0 takes priority over created_at_ms!
        db.withDb { sql ->
            sql.execSQL("UPDATE face_embeddings SET created_at_ms = 100 WHERE file_id IN ('new_pair_1', 'new_pair_2')")
        }

        engine.refineUnassignedChineseWhispers(maxBatch = 500, forceFlush = true)
        val c1 = readFaceCluster(readFaceIdsForFile("new_pair_1").single())
        val c2 = readFaceCluster(readFaceIdsForFile("new_pair_2").single())
        assertNotNull("New unchecked face should not be starved by >500 singletons", c1)
        assertEquals(c1, c2)
    }

    @Test
    fun mergeSplitRenameHideUndoConflictAndPurgedFaceSkip() = runBlocking {
        // Seed Cluster A (2 faces) and Cluster B (1 face)
        engine.assignOnline("fa1", listOf(detectedFace(unitVecBasis(0))), "sface-v1")
        engine.assignOnline("fa2", listOf(detectedFace(unitVecBasis(0, 3.0))), "sface-v1")
        engine.assignOnline("fb1", listOf(detectedFace(unitVecBasis(20))), "sface-v1")
        engine.assignOnline("fb2", listOf(detectedFace(unitVecBasis(20, 3.0))), "sface-v1")
        engine.refineUnassignedChineseWhispers(forceFlush = true)

        val fA1 = readFaceIdsForFile("fa1").single()
        val fA2 = readFaceIdsForFile("fa2").single()
        val fB1 = readFaceIdsForFile("fb1").single()
        val fB2 = readFaceIdsForFile("fb2").single()
        val clusterA = readFaceCluster(fA1)!!
        val clusterB = readFaceCluster(fB1)!!

        engine.renameCluster(clusterA, "Alice")
        engine.renameCluster(clusterB, "Bob")
        engine.setClusterPinned(clusterA, true)
        assertEquals("Alice", readCluster(clusterA)!!.displayName)
        assertEquals(1, readCluster(clusterA)!!.isPinned)

        // Merge Bob -> Alice
        val mergeOpId = engine.mergeClusters(clusterB, clusterA)
        assertEquals(clusterA, readCluster(clusterB)!!.isMergedInto)
        assertEquals(4, readCluster(clusterA)!!.faceCount)
        assertEquals(clusterA, readFaceCluster(fB1))

        // Mutations targeting tombstoned clusterB must throw IllegalArgumentException
        try {
            engine.renameCluster(clusterB, "Ghost")
            fail("Expected IllegalArgumentException for tombstoned rename")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            engine.mergeClusters(clusterA, clusterB)
            fail("Expected IllegalArgumentException for tombstoned merge target")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            engine.reassignFace(fA1, clusterB)
            fail("Expected IllegalArgumentException for tombstoned reassign target")
        } catch (_: IllegalArgumentException) {
            // expected
        }

        // SPLIT fB2 into a brand new cluster (targetClusterId = null) -> stores new cluster ID in target_cluster_id!
        val splitOpId = engine.reassignFace(fB2, null)
        val splitClusterId = readFaceCluster(fB2)!!
        assertTrue(splitClusterId != clusterA && splitClusterId != clusterB)
        val recordedTarget = db.withDb { sql ->
            sql.rawQuery(
                "SELECT op_type, target_cluster_id FROM cluster_history WHERE op_id = ?",
                arrayOf(splitOpId),
            ).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals("SPLIT", c.getString(0))
                c.getString(1)
            }
        }
        assertEquals(splitClusterId, recordedTarget)

        // Undoing mergeOpId MUST return UndoResult.Conflict(listOf(splitOpId))
        val conflict = engine.undoOperation(mergeOpId)
        assertTrue("Expected Conflict, got $conflict", conflict is UndoResult.Conflict)
        assertEquals(listOf(splitOpId), (conflict as UndoResult.Conflict).blockingOpIds)

        // Hide face fA2 and verify clusterA recomputation
        val hideOpId = engine.hideFace(fA2, true)
        assertEquals(1, readFaceHidden(fA2))
        assertEquals(2, readCluster(clusterA)!!.faceCount)

        // Undo hideOpId
        assertEquals(UndoResult.Restored, engine.undoOperation(hideOpId))
        assertEquals(0, readFaceHidden(fA2))
        assertEquals(3, readCluster(clusterA)!!.faceCount)

        // Undo splitOpId (LIFO unblocks merge!)
        assertEquals(UndoResult.Restored, engine.undoOperation(splitOpId))
        assertEquals(clusterA, readFaceCluster(fB2))
        assertEquals(4, readCluster(clusterA)!!.faceCount)
        assertEquals(0, readCluster(splitClusterId)!!.faceCount)

        // Delete photo fb1 BEFORE undoing mergeOpId -> purged face skipped cleanly, remaining fB2 restored!
        db.deleteFiles(listOf("fb1"))
        assertEquals(3, readCluster(clusterA)!!.faceCount)

        assertEquals(UndoResult.Restored, engine.undoOperation(mergeOpId))
        assertNull(readCluster(clusterB)!!.isMergedInto)
        assertEquals("Bob", readCluster(clusterB)!!.displayName)
        assertEquals(1, readCluster(clusterB)!!.faceCount)
        assertEquals(clusterB, readFaceCluster(fB2))
        assertEquals(2, readCluster(clusterA)!!.faceCount)
    }

    @Test
    fun cw500FacesAgainst500ActiveClustersCompletesUnder500Ms() = runBlocking {
        // Seed 500 active clusters
        val clusterIds = (0 until 500).map { "c_$it" }
        db.withDb { sql ->
            sql.beginTransaction()
            try {
                for (i in 0 until 500) {
                    val vec = FloatArray(128)
                    val a = i % 128
                    val b = (i / 128 + 1) % 128
                    vec[a] = 0.7f
                    vec[b] = 0.7f
                    val (q, sc) = FacePipelineUtils.quantizeInt8128(vec)
                    val sum = EncryptedMlIndexDb.recomputeClusterSumFp32(listOf(q to sc))
                    sql.insert(
                        "person_clusters",
                        null,
                        ContentValues().apply {
                            put("cluster_id", clusterIds[i])
                            put("cover_face_id", "cf_$i")
                            put("sum_fp32", sum)
                            put("face_count", 1)
                            put("photo_count", 1)
                            put("updated_at_ms", 1000L)
                        },
                    )
                }
                // Seed 500 unassigned faces
                for (i in 0 until 500) {
                    val vec = FloatArray(128)
                    val a = i % 128
                    val b = (i + 37) % 128
                    vec[a] = 0.8f
                    vec[b] = 0.6f
                    val (q, sc) = FacePipelineUtils.quantizeInt8128(vec)
                    sql.insert(
                        "face_embeddings",
                        null,
                        ContentValues().apply {
                            put("face_id", "uf_$i")
                            put("file_id", "ufile_$i")
                            put("bbox_x", 0.1f)
                            put("bbox_y", 0.1f)
                            put("bbox_w", 0.2f)
                            put("bbox_h", 0.2f)
                            put("score", 0.9f)
                            put("embedding_int8", q)
                            put("scale", sc)
                            put("model_ver", "sface-v1")
                            putNull("cluster_id")
                            put("assigned_by", "ONLINE")
                            put("is_hidden", 0)
                            put("cw_checked_epoch", 0)
                            put("created_at_ms", 10_000L + i)
                        },
                    )
                }
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }

        val startMs = SystemClock.elapsedRealtime()
        engine.refineUnassignedChineseWhispers(maxBatch = 500, kNeighbors = 20, forceFlush = true)
        val elapsedMs = SystemClock.elapsedRealtime() - startMs
        android.util.Log.i("FacePerf", "CW 500x500 completed in ${elapsedMs}ms")
        assertTrue("Expected CW 500x500 < 500 ms, took ${elapsedMs}ms", elapsedMs < 500L)
    }

    private fun insertMediaIndexState(fileId: String, faceModelVer: String? = null) {
        db.withDb { sql ->
            sql.insert(
                "media_index_state",
                null,
                ContentValues().apply {
                    put("file_id", fileId)
                    put("etag", "etag_$fileId")
                    if (faceModelVer != null) put("face_model_ver", faceModelVer) else putNull("face_model_ver")
                    put("indexed_at_ms", 1000L)
                },
            )
        }
    }

    private fun readFaceModelVer(fileId: String): String? = db.withDb { sql ->
        sql.rawQuery(
            "SELECT face_model_ver FROM media_index_state WHERE file_id = ?",
            arrayOf(fileId),
        ).use { c ->
            assertTrue("Missing media_index_state for $fileId", c.moveToFirst())
            if (c.isNull(0)) null else c.getString(0)
        }
    }

    private fun readEmbeddingModelVers(fileId: String): List<String> = db.withDb { sql ->
        val out = mutableListOf<String>()
        sql.rawQuery(
            "SELECT model_ver FROM face_embeddings WHERE file_id = ? ORDER BY face_id",
            arrayOf(fileId),
        ).use { c ->
            while (c.moveToNext()) out.add(c.getString(0))
        }
        out
    }

    @Test
    fun assignOnlineReindexReplacesRowsUpdatesModelVerAndKeepsExactClusterSum() = runBlocking {
        insertMediaIndexState("re_a1")
        insertMediaIndexState("re_a2")
        insertMediaIndexState("re_b1")
        insertMediaIndexState("re_b2")

        val faceA1 = detectedFace(unitVecBasis(0, 0.0), score = 0.90f)
        val faceA2Old = detectedFace(unitVecBasis(0, 3.0), score = 0.92f)
        val faceB1 = detectedFace(unitVecBasis(24, 0.0), score = 0.91f)
        val faceB2 = detectedFace(unitVecBasis(24, 3.0), score = 0.93f)

        engine.assignOnline("re_a1", listOf(faceA1), "sface-v1")
        engine.assignOnline("re_a2", listOf(faceA2Old), "sface-v1")
        engine.assignOnline("re_b1", listOf(faceB1), "sface-v1")
        engine.assignOnline("re_b2", listOf(faceB2), "sface-v1")
        assertEquals("sface-v1", readFaceModelVer("re_a1"))
        assertEquals("sface-v1", readFaceModelVer("re_a2"))

        engine.refineUnassignedChineseWhispers(forceFlush = true)
        val clusterA = readFaceCluster(readFaceIdsForFile("re_a1").single())!!
        val clusterB = readFaceCluster(readFaceIdsForFile("re_b1").single())!!
        assertEquals(2, readCluster(clusterA)!!.faceCount)
        assertEquals(2, readCluster(clusterB)!!.faceCount)

        // Re-index re_a2 with new model version still matching clusterA.
        val faceA2New = detectedFace(unitVecBasis(0, 6.0), score = 0.94f)
        engine.assignOnline("re_a2", listOf(faceA2New), "sface-v2")

        assertEquals(1, readFaceIdsForFile("re_a2").size)
        assertEquals(listOf("sface-v2"), readEmbeddingModelVers("re_a2"))
        assertEquals("sface-v2", readFaceModelVer("re_a2"))
        assertEquals("sface-v1", readFaceModelVer("re_a1"))
        assertEquals(clusterA, readFaceCluster(readFaceIdsForFile("re_a2").single()))
        assertEquals(2, readCluster(clusterA)!!.faceCount)
        assertEquals(2, readCluster(clusterA)!!.photoCount)

        val expectedBytesA = EncryptedMlIndexDb.recomputeClusterSumFp32(
            listOf(
                faceA1.embeddingInt8 to faceA1.scale,
                faceA2New.embeddingInt8 to faceA2New.scale,
            ),
        )
        val expectedBufA = ByteBuffer.wrap(expectedBytesA).order(ByteOrder.LITTLE_ENDIAN)
        val actualSumA = readSumFp32(clusterA)
        for (i in 0 until 128) {
            assertEquals("dim $i mismatch for clusterA", expectedBufA.float, actualSumA[i], 0f)
        }

        // Re-index re_a2 with a face matching clusterB -> decrements clusterA and updates clusterB.
        val faceMovedToB = detectedFace(unitVecBasis(24, 5.0), score = 0.95f)
        engine.assignOnline("re_a2", listOf(faceMovedToB), "sface-v3")

        assertEquals(1, readFaceIdsForFile("re_a2").size)
        assertEquals(listOf("sface-v3"), readEmbeddingModelVers("re_a2"))
        assertEquals("sface-v3", readFaceModelVer("re_a2"))
        assertEquals(clusterB, readFaceCluster(readFaceIdsForFile("re_a2").single()))
        assertEquals(1, readCluster(clusterA)!!.faceCount)
        assertEquals(1, readCluster(clusterA)!!.photoCount)
        assertEquals(3, readCluster(clusterB)!!.faceCount)
        assertEquals(3, readCluster(clusterB)!!.photoCount)

        val expectedOnlyA1 = EncryptedMlIndexDb.recomputeClusterSumFp32(
            listOf(faceA1.embeddingInt8 to faceA1.scale),
        )
        val expectedBufOnlyA1 = ByteBuffer.wrap(expectedOnlyA1).order(ByteOrder.LITTLE_ENDIAN)
        val actualSumOnlyA1 = readSumFp32(clusterA)
        for (i in 0 until 128) {
            assertEquals("dim $i mismatch after move out of clusterA", expectedBufOnlyA1.float, actualSumOnlyA1[i], 0f)
        }
    }

    @Test
    fun assignOnlineEmptyListDeletesOldFacesUpdatesModelVerAndDecrementsCluster() = runBlocking {
        insertMediaIndexState("em_1")
        insertMediaIndexState("em_2")

        val face1 = detectedFace(unitVecBasis(4, 0.0), score = 0.90f)
        val face2 = detectedFace(unitVecBasis(4, 2.0), score = 0.98f)
        engine.assignOnline("em_1", listOf(face1), "sface-v1")
        engine.assignOnline("em_2", listOf(face2), "sface-v1")
        engine.refineUnassignedChineseWhispers(forceFlush = true)

        val face1Id = readFaceIdsForFile("em_1").single()
        val face2Id = readFaceIdsForFile("em_2").single()
        val clusterId = readFaceCluster(face1Id)!!
        assertEquals(2, readCluster(clusterId)!!.faceCount)
        assertEquals(2, readCluster(clusterId)!!.photoCount)
        assertEquals(face2Id, readCluster(clusterId)!!.coverFaceId)

        // Re-run with emptyList() on em_2: old face removed, model_ver updated, cluster decremented & cover rotated.
        engine.assignOnline("em_2", emptyList(), "sface-v2")

        assertTrue(readFaceIdsForFile("em_2").isEmpty())
        assertEquals("sface-v2", readFaceModelVer("em_2"))
        assertEquals("sface-v1", readFaceModelVer("em_1"))

        val afterFirstClear = readCluster(clusterId)!!
        assertEquals(1, afterFirstClear.faceCount)
        assertEquals(1, afterFirstClear.photoCount)
        assertEquals(face1Id, afterFirstClear.coverFaceId)

        val expectedOne = EncryptedMlIndexDb.recomputeClusterSumFp32(
            listOf(face1.embeddingInt8 to face1.scale),
        )
        val expectedBufOne = ByteBuffer.wrap(expectedOne).order(ByteOrder.LITTLE_ENDIAN)
        val actualSumOne = readSumFp32(clusterId)
        for (i in 0 until 128) {
            assertEquals("dim $i mismatch after clearing em_2", expectedBufOne.float, actualSumOne[i], 0f)
        }

        // Re-run with emptyList() on last member em_1: cluster drops to 0 cleanly.
        engine.assignOnline("em_1", emptyList(), "sface-v2")

        assertTrue(readFaceIdsForFile("em_1").isEmpty())
        assertEquals("sface-v2", readFaceModelVer("em_1"))
        val afterSecondClear = readCluster(clusterId)!!
        assertEquals(0, afterSecondClear.faceCount)
        assertEquals(0, afterSecondClear.photoCount)
        assertNull(afterSecondClear.coverFaceId)
        val actualSumZero = readSumFp32(clusterId)
        for (i in 0 until 128) {
            assertEquals(0f, actualSumZero[i], 0f)
        }
    }
}
