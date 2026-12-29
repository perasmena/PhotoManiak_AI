package app.inphotomaniak.ml.vector

import app.inphotomaniak.ml.models.MlPreprocessing
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class QuantizationMathTest {

    @Test
    fun toBinary96EncodesMsbFirstExactBitPositions() {
        val v = FloatArray(768) { -1f }
        // Byte 0: set bits 7 (index 0), 5 (index 2), 0 (index 7) -> 1010_0001 = 0xA1
        v[0] = 0f      // >= 0f -> 1
        v[2] = 0.25f   // >= 0f -> 1
        v[7] = 10f     // >= 0f -> 1
        // Byte 1: set bit 6 (index 9) -> 0100_0000 = 0x40
        v[9] = 0.0001f
        // Byte 95: set bit 0 (index 767) -> 0000_0001 = 0x01
        v[767] = 0f
        // Negative tiny value must be 0
        v[1] = -0.00001f

        val bin = QuantizationMath.toBinary96(v)
        assertEquals(96, bin.size)
        assertEquals(0xA1.toByte(), bin[0])
        assertEquals(0x40.toByte(), bin[1])
        assertEquals(0x01.toByte(), bin[95])
        for (i in 2..94) {
            assertEquals("Expected byte $i to be 0", 0.toByte(), bin[i])
        }
    }

    @Test
    fun toInt8RespectsBoundsAndZeroNormSafety() {
        val zero = FloatArray(768)
        val qZero = QuantizationMath.quantize768(zero)
        assertEquals(96, qZero.binary96.size)
        assertEquals(768, qZero.int8.size)
        assertTrue(qZero.scale.isFinite() && qZero.scale > 0f)
        for (b in qZero.int8) {
            assertEquals(0.toByte(), b)
        }
        // All 0f are >= 0f so all 96 bytes are 0xFF
        for (b in qZero.binary96) {
            assertEquals(0xFF.toByte(), b)
        }

        val extreme = FloatArray(768) { if (it % 2 == 0) 5f else -5f }
        extreme[10] = 100f
        extreme[11] = -100f
        val (int8, scale) = QuantizationMath.toInt8(extreme)
        assertEquals(768, int8.size)
        assertEquals(100f / 127f, scale, 1e-6f)
        assertEquals(127.toByte(), int8[10])
        assertEquals((-127).toByte(), int8[11])
        for (b in int8) {
            assertTrue("Byte $b out of [-127, 127]", b.toInt() in -127..127)
        }
    }

    @Test
    fun hammingDistance96MatchesByteByByteBitCount() {
        val rng = Random(12345L)
        val a = ByteArray(128).also { rng.nextBytes(it) }
        val b = ByteArray(128).also { rng.nextBytes(it) }
        val aOffset = 13
        val bOffset = 27

        var expected = 0
        for (i in 0 until 96) {
            expected += ((a[aOffset + i].toInt() xor b[bOffset + i].toInt()) and 0xFF).countOneBits()
        }
        val actual = QuantizationMath.hammingDistance96(a, aOffset, b, bOffset)
        assertEquals(expected, actual)

        // Identical vectors have distance 0
        assertEquals(0, QuantizationMath.hammingDistance96(a, aOffset, a, aOffset))
    }

    @Test
    fun quantizedVectorEqualsAndHashCodeUseContent() {
        val v1 = QuantizationMath.quantize768(FloatArray(768) { (it % 7 - 3).toFloat() })
        val v2 = QuantizationMath.quantize768(FloatArray(768) { (it % 7 - 3).toFloat() })
        val v3 = QuantizationMath.quantize768(FloatArray(768) { (it % 5 - 2).toFloat() })
        assertEquals(v1, v2)
        assertEquals(v1.hashCode(), v2.hashCode())
        assertNotEquals(v1, v3)
    }

    @Test
    fun quantizationPreservesRecallAt20Over1000SyntheticVectors() {
        val rng = Random(42L)
        val numDocs = 1000
        val dim = 768

        // Generate 1000 synthetic unit vectors
        val docsFp32 = Array(numDocs) {
            MlPreprocessing.l2Normalize(FloatArray(dim) { (rng.nextFloat() * 2f - 1f) })
        }
        val docsQ = docsFp32.map { QuantizationMath.quantize768(it) }
        val packed = LongArray(numDocs * QuantizationMath.BINARY_LONGS)
        for (i in 0 until numDocs) {
            QuantizationMath.packBinary96ToLongs(docsQ[i].binary96, packed, i * QuantizationMath.BINARY_LONGS)
        }

        // Check 25 queries correlated with planted docs to exercise realistic nearest-neighbor recall.
        var totalHits = 0
        var totalPossible = 0
        val numQueries = 25
        val k = 20
        val pool = 300

        for (qIdx in 0 until numQueries) {
            val base = docsFp32[qIdx * 37]
            val query = MlPreprocessing.l2Normalize(
                FloatArray(dim) { d -> base[d] + 0.15f * (rng.nextFloat() * 2f - 1f) },
            )
            val qBin = QuantizationMath.toBinary96(query)

            // Ground truth top-20 via exact FP32 cosine
            val exactTop20 = (0 until numDocs)
                .map { i -> i to MlPreprocessing.cosineSimilarity(query, docsFp32[i]) }
                .sortedByDescending { it.second }
                .take(k)
                .map { it.first }
                .toSet()

            // Two-stage binary -> INT8 rerank
            val candidateIdx = QuantizationMath.topKHamming(qBin, packed, numDocs, null, pool)
            val rerankedTop20 = candidateIdx
                .map { i -> i to QuantizationMath.cosineInt8(query, docsQ[i].int8, docsQ[i].scale) }
                .sortedByDescending { it.second }
                .take(k)
                .map { it.first }
                .toSet()

            // Sanity: cosineInt8 stays very close to FP32 cosine
            for (i in rerankedTop20) {
                val exact = MlPreprocessing.cosineSimilarity(query, docsFp32[i])
                val approx = QuantizationMath.cosineInt8(query, docsQ[i].int8, docsQ[i].scale)
                assertTrue("cosineInt8 drift too high: exact=$exact approx=$approx", abs(exact - approx) < 0.01f)
            }

            totalHits += exactTop20.intersect(rerankedTop20).size
            totalPossible += k
        }

        val recall = totalHits.toDouble() / totalPossible.toDouble()
        assertTrue("Expected Recall@20 >= 0.95, got $recall", recall >= 0.95)
    }
}
