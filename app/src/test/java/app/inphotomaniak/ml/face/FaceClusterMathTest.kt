package app.inphotomaniak.ml.face

import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class FaceClusterMathTest {

    private fun unitVecDim2(angleDeg: Double): FloatArray {
        val v = FloatArray(128)
        val rad = Math.toRadians(angleDeg)
        v[0] = cos(rad).toFloat()
        v[1] = sin(rad).toFloat()
        return v
    }

    @Test
    fun quantizeAndDequantizeSumIsBitExactWithClusterRecompute() {
        val rawA = unitVecDim2(10.0)
        val rawB = unitVecDim2(18.0)
        val (int8A, scaleA) = FacePipelineUtils.quantizeInt8128(rawA)
        val (int8B, scaleB) = FacePipelineUtils.quantizeInt8128(rawB)

        val deqA = ChineseWhispersMath.dequantizeToFp32(int8A, scaleA)
        val deqB = ChineseWhispersMath.dequantizeToFp32(int8B, scaleB)
        val onlineSum = FloatArray(128) { deqA[it] + deqB[it] }

        val recomputedBytes = EncryptedMlIndexDb.recomputeClusterSumFp32(listOf(int8A to scaleA, int8B to scaleB))
        val buf = java.nio.ByteBuffer.wrap(recomputedBytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until 128) {
            assertEquals("dim $i mismatch", onlineSum[i], buf.float, 0f)
        }

        // Subtracting A recovers B exactly
        for (i in 0 until 128) {
            val afterSub = onlineSum[i] - deqA[i]
            assertEquals(deqB[i], afterSub, 1e-6f)
        }
    }

    @Test
    fun zeroNormCentroidIsRejectedByZombieGuard() {
        assertNull(ChineseWhispersMath.l2NormalizeOrNull(FloatArray(128)))
        assertNull(ChineseWhispersMath.l2NormalizeOrNull(FloatArray(128) { 1e-9f }))
        val valid = ChineseWhispersMath.l2NormalizeOrNull(unitVecDim2(0.0))
        assertNotNull(valid)
        assertEquals(1.0f, ChineseWhispersMath.dot(valid!!, valid), 1e-5f)
    }

    @Test
    fun chineseWhispersIsDeterministicAndSeparatesClusters() {
        val nodes = listOf(
            ChineseWhispersMath.FaceVectorNode("a1", unitVecDim2(0.0)),
            ChineseWhispersMath.FaceVectorNode("a2", unitVecDim2(5.0)),
            ChineseWhispersMath.FaceVectorNode("a3", unitVecDim2(10.0)),
            ChineseWhispersMath.FaceVectorNode("b1", unitVecDim2(90.0)),
            ChineseWhispersMath.FaceVectorNode("b2", unitVecDim2(96.0)),
            ChineseWhispersMath.FaceVectorNode("b3", unitVecDim2(102.0)),
            ChineseWhispersMath.FaceVectorNode("solo", unitVecDim2(200.0)),
        )
        val run1 = ChineseWhispersMath.runChineseWhispers(nodes, kNeighbors = 20, seed = 42L)
        val run2 = ChineseWhispersMath.runChineseWhispers(nodes, kNeighbors = 20, seed = 42L)
        assertEquals(run1, run2)

        val groups = run1.values.map { it.toSet() }.toSet()
        assertEquals(
            setOf(setOf("a1", "a2", "a3"), setOf("b1", "b2", "b3"), setOf("solo")),
            groups,
        )
    }

    @Test
    fun chineseWhispersLexicographicalTieBreakPicksSmallestId() {
        // Two equidistant neighbors at exact same angle -> tied weighted score.
        val v = unitVecDim2(0.0)
        val nodes = listOf(
            ChineseWhispersMath.FaceVectorNode("z_node", v),
            ChineseWhispersMath.FaceVectorNode("a_node", v),
            ChineseWhispersMath.FaceVectorNode("m_node", v),
        )
        val clusters = ChineseWhispersMath.runChineseWhispers(nodes, kNeighbors = 20, seed = 42L)
        assertEquals(1, clusters.size)
        assertEquals("a_node", clusters.keys.first())
    }

    @Test
    fun selectUnassignedBatchPrefersUncheckedFacesToPreventSingletonStarvation() {
        val candidates = ArrayList<ChineseWhispersMath.UnassignedCandidate>()
        // 550 previously checked singletons (newer timestamps)
        for (i in 0 until 550) {
            candidates.add(
                ChineseWhispersMath.UnassignedCandidate(
                    faceId = "old_$i",
                    createdAtMs = 10_000L + i,
                    cwCheckedEpoch = 1L,
                ),
            )
        }
        // 10 brand new unchecked faces (older timestamps)
        for (i in 0 until 10) {
            candidates.add(
                ChineseWhispersMath.UnassignedCandidate(
                    faceId = "new_$i",
                    createdAtMs = 1_000L + i,
                    cwCheckedEpoch = 0L,
                ),
            )
        }
        val selected = ChineseWhispersMath.selectUnassignedBatch(candidates, maxBatch = 500)
        assertEquals(500, selected.size)
        val selectedIds = selected.map { it.faceId }.toSet()
        for (i in 0 until 10) {
            assertTrue("Missing unchecked face new_$i", "new_$i" in selectedIds)
        }
    }

    @Test
    fun findUndoConflictsDetectsSharedClustersAndFaceIds() {
        val newerOps = listOf(
            ChineseWhispersMath.HistoryOpSummary(
                opId = "op_cluster",
                sourceClusterId = "c_target",
                targetClusterId = "c_other",
                faceIds = emptySet(),
            ),
            ChineseWhispersMath.HistoryOpSummary(
                opId = "op_face",
                sourceClusterId = "c_unrelated_1",
                targetClusterId = "c_unrelated_2",
                faceIds = setOf("f2"),
            ),
            ChineseWhispersMath.HistoryOpSummary(
                opId = "op_clean",
                sourceClusterId = "c_clean_1",
                targetClusterId = "c_clean_2",
                faceIds = setOf("f_other"),
            ),
        )
        val conflicts = ChineseWhispersMath.findUndoConflicts(
            targetSourceClusterId = "c_source",
            targetTargetClusterId = "c_target",
            targetFaceIds = setOf("f1", "f2"),
            newerActiveOps = newerOps,
        )
        assertEquals(listOf("op_cluster", "op_face"), conflicts)
    }

    @Test
    fun findUndoConflictsIgnoresBlankSourceClusterId() {
        val newerOps = listOf(
            ChineseWhispersMath.HistoryOpSummary(
                opId = "op_other_unassigned",
                sourceClusterId = "",
                targetClusterId = null,
                faceIds = setOf("f_other"),
            ),
        )
        val conflicts = ChineseWhispersMath.findUndoConflicts(
            targetSourceClusterId = "",
            targetTargetClusterId = null,
            targetFaceIds = setOf("f_mine"),
            newerActiveOps = newerOps,
        )
        assertTrue(conflicts.isEmpty())
    }
}
