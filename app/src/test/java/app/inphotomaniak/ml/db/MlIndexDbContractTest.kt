package app.inphotomaniak.ml.db

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MlIndexDbContractTest {

    @Test
    fun formatRawHexKeyProducesLowercaseSqlCipherLiteral() {
        val bytes = ByteArray(32) { i -> (i * 7 + 3).toByte() }
        val key = EncryptedMlIndexDb.formatRawHexKey(bytes)

        assertTrue("Expected x'<64-hex>' format, got: $key", EncryptedMlIndexDb.isValidRawHexKey(key))
        assertEquals(67, key.length)
        assertTrue(key.startsWith("x'"))
        assertTrue(key.endsWith("'"))
        assertEquals(key.lowercase(), key)
    }

    @Test(expected = IllegalArgumentException::class)
    fun formatRawHexKeyRejectsShortByteArray() {
        EncryptedMlIndexDb.formatRawHexKey(ByteArray(31))
    }

    @Test(expected = IllegalArgumentException::class)
    fun formatRawHexKeyRejectsLongByteArray() {
        EncryptedMlIndexDb.formatRawHexKey(ByteArray(33))
    }

    @Test
    fun isValidRawHexKeyRejectsMalformedInputs() {
        assertFalse(EncryptedMlIndexDb.isValidRawHexKey(""))
        assertFalse(EncryptedMlIndexDb.isValidRawHexKey("x'" + "A".repeat(64) + "'"))
        assertFalse(EncryptedMlIndexDb.isValidRawHexKey("x'" + "a".repeat(63) + "'"))
        assertFalse(EncryptedMlIndexDb.isValidRawHexKey("a".repeat(64)))
        assertFalse(EncryptedMlIndexDb.isValidRawHexKey("x'" + "g".repeat(64) + "'"))
    }

    @Test
    fun computeOutdatedFlagsDetectsOnlyDifferingNonNullTargets() {
        val flags = EncryptedMlIndexDb.computeOutdatedFlags(
            existingFaceVers = listOf("face-v1", "face-v1"),
            existingSemVers = listOf("siglip-v1", "siglip-v2"),
            existingGeoVers = emptyList(),
            faceVer = "face-v1",
            semVer = "siglip-v1",
            geoVer = "geo-v2",
        )
        assertFalse(flags.face)
        assertTrue(flags.semantic)
        assertFalse(flags.geo)

        val nullTargetFlags = EncryptedMlIndexDb.computeOutdatedFlags(
            existingFaceVers = listOf("face-v1"),
            existingSemVers = listOf("siglip-v1"),
            existingGeoVers = listOf("geo-v1"),
            faceVer = null,
            semVer = null,
            geoVer = null,
        )
        assertFalse(nullTargetFlags.face)
        assertFalse(nullTargetFlags.semantic)
        assertFalse(nullTargetFlags.geo)
    }

    @Test
    fun recomputeClusterSumFp32UsesDequantizedInt8TimesScale() {
        val v1 = ByteArray(128).apply {
            this[0] = 100
            this[1] = -50
        }
        val scale1 = 0.01f
        val v2 = ByteArray(128).apply {
            this[0] = 20
            this[1] = 127
        }
        val scale2 = 0.02f

        val bytes = EncryptedMlIndexDb.recomputeClusterSumFp32(listOf(v1 to scale1, v2 to scale2))
        assertEquals(512, bytes.size)

        val floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        assertEquals(100f * 0.01f + 20f * 0.02f, floats.get(0), 1e-6f)
        assertEquals(-50f * 0.01f + 127f * 0.02f, floats.get(1), 1e-6f)
        for (i in 2 until 128) {
            assertEquals(0f, floats.get(i), 0f)
        }
    }

    @Test
    fun recomputeClusterSumFp32ReturnsZeroVectorWhenEmpty() {
        val bytes = EncryptedMlIndexDb.recomputeClusterSumFp32(emptyList())
        assertEquals(512, bytes.size)
        assertTrue(bytes.all { it == 0.toByte() })
    }

    @Test(expected = IllegalArgumentException::class)
    fun recomputeClusterSumFp32RejectsWrongVectorLength() {
        EncryptedMlIndexDb.recomputeClusterSumFp32(listOf(ByteArray(64) to 0.01f))
    }

    @Test
    fun chunkedIdsNeverExceeds900() {
        assertTrue(EncryptedMlIndexDb.chunkedIds(emptyList()).isEmpty())

        val ids = (1..2505).map { "f$it" }
        val chunks = EncryptedMlIndexDb.chunkedIds(ids)
        assertEquals(3, chunks.size)
        assertEquals(900, chunks[0].size)
        assertEquals(900, chunks[1].size)
        assertEquals(705, chunks[2].size)
        assertEquals(ids, chunks.flatten())
    }

    @Test(expected = IllegalArgumentException::class)
    fun chunkedIdsRejectsSizeAbove900() {
        EncryptedMlIndexDb.chunkedIds(listOf("a"), chunkSize = 901)
    }

    @Test
    fun nextCorruptStateMarksCorruptStrictlyAtThree() {
        assertEquals(1 to null, EncryptedMlIndexDb.nextCorruptState(0))
        assertEquals(2 to null, EncryptedMlIndexDb.nextCorruptState(1))
        assertEquals(3 to "CORRUPT", EncryptedMlIndexDb.nextCorruptState(2))
        assertEquals(4 to "CORRUPT", EncryptedMlIndexDb.nextCorruptState(3))
        assertNull(EncryptedMlIndexDb.nextCorruptState(1).second)
    }
}
