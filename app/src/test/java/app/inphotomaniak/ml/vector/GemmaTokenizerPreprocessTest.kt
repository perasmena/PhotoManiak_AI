package app.inphotomaniak.ml.vector

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class GemmaTokenizerPreprocessTest {

    @Test
    fun normalizeAppliesNfkcTrimCollapseWhitespaceAndLowercaseMultilingual() {
        // Fullwidth ASCII (NFKC), extra whitespace/tabs/newlines, mixed case EN/FR/DE/IT/ES
        assertEquals("dog in snow", GemmaTextPreprocessor.normalize("  Ｄｏｇ \t\n  IN   Snow  "))
        assertEquals("café à paris", GemmaTextPreprocessor.normalize("  CAFÉ   À\tParis "))
        assertEquals("straße in zürich", GemmaTextPreprocessor.normalize("  Straße   in  ZÜRICH\n"))
        assertEquals("spiaggia al tramonto", GemmaTextPreprocessor.normalize("Spiaggia  al\r\nTramonto"))
        assertEquals("niño en la montaña", GemmaTextPreprocessor.normalize("  NIÑO   en  la   Montaña "))
    }

    @Test
    fun padOrTruncateShortSequencePlacesEosAndPadsWithoutBos() {
        val raw = intArrayOf(11, 22, 33)
        val result = GemmaTextPreprocessor.padOrTruncate(rawIds = raw, eosId = 1, padId = 0)
        assertEquals(64, result.size)
        // Must NOT prepend BOS token
        assertEquals(11L, result[0])
        assertEquals(22L, result[1])
        assertEquals(33L, result[2])
        assertEquals(1L, result[3])
        for (i in 4 until 64) {
            assertEquals("Expected padId=0 at index $i", 0L, result[i])
        }
    }

    @Test
    fun padOrTruncateEmptySequenceSetsEosAtZeroAndPadsRest() {
        val result = GemmaTextPreprocessor.padOrTruncate(rawIds = intArrayOf(), eosId = 2, padId = 9)
        assertEquals(64, result.size)
        assertEquals(2L, result[0])
        for (i in 1 until 64) {
            assertEquals(9L, result[i])
        }
    }

    @Test
    fun padOrTruncateLongOr64SequenceTruncatesTo63AndPlacesEosAtIndex63() {
        val exactly64 = IntArray(64) { 100 + it }
        val res64 = GemmaTextPreprocessor.padOrTruncate(rawIds = exactly64, eosId = 1, padId = 0)
        assertEquals(64, res64.size)
        for (i in 0 until 63) {
            assertEquals((100 + i).toLong(), res64[i])
        }
        assertEquals(1L, res64[63])

        val long100 = IntArray(100) { 200 + it }
        val res100 = GemmaTextPreprocessor.padOrTruncate(rawIds = long100, eosId = 7, padId = 3)
        assertEquals(64, res100.size)
        val expected = LongArray(64) { if (it < 63) (200 + it).toLong() else 7L }
        assertArrayEquals(expected, res100)
    }

    @Test
    fun padOrTruncateExactly63PlacesEosAtIndex63() {
        val ids63 = IntArray(63) { 50 + it }
        val res = GemmaTextPreprocessor.padOrTruncate(rawIds = ids63, eosId = 5, padId = 0)
        assertEquals(64, res.size)
        assertEquals(50L, res[0])
        assertEquals(112L, res[62])
        assertEquals(5L, res[63])
    }
}
