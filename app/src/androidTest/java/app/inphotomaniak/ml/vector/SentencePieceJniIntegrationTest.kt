package app.inphotomaniak.ml.vector

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class SentencePieceJniIntegrationTest {

    private fun copyMiniModelToCache(): File {
        val instrCtx = InstrumentationRegistry.getInstrumentation().context
        val targetCtx = InstrumentationRegistry.getInstrumentation().targetContext
        val outFile = File(targetCtx.cacheDir, "mini_tokenizer.model")
        instrCtx.assets.open("ml_test/mini_tokenizer.model").use { input ->
            outFile.outputStream().use { output -> input.copyTo(output) }
        }
        return outFile
    }

    @Test
    fun loadsMiniTokenizerEncodesAndClosesCleanly() {
        val modelFile = copyMiniModelToCache()
        val handle = SentencePieceNative.openOrThrow(modelFile.absolutePath)
        try {
            assertTrue("Expected non-zero native handle", handle != 0L)
            val padId = SentencePieceNative.nativePadId(handle)
            val eosId = SentencePieceNative.nativeEosId(handle)
            assertEquals("Expected <pad> id 3", 3, padId)
            assertEquals("Expected </s> id 2", 2, eosId)

            val ids = SentencePieceNative.nativeEncode(handle, "dog in snow")
            assertTrue("Expected non-empty token ids for 'dog in snow'", ids.isNotEmpty())
            assertTrue("Expected all token ids to be non-negative", ids.all { it >= 0 })

            // Single supplementary code point (U+1F415 DOG emoji) must be encoded as valid RFC 3629
            // UTF-8 (1 unknown code point), never 6 CESU-8 surrogate bytes.
            val singleEmoji = SentencePieceNative.nativeEncode(handle, "\uD83D\uDC15")
            assertTrue("Expected non-empty result for emoji query", singleEmoji.isNotEmpty())
            assertTrue(
                "Expected <= 2 pieces for single emoji (not 6 surrogate error tokens), got ${singleEmoji.size}",
                singleEmoji.size <= 2,
            )
        } finally {
            SentencePieceNative.nativeClose(handle)
        }
    }

    @Test
    fun missingPathReturnsZeroAndThrowsTokenizerLoadException() {
        val missingPath = File(
            InstrumentationRegistry.getInstrumentation().targetContext.cacheDir,
            "does_not_exist_tokenizer.model"
        ).absolutePath
        assertEquals(0L, SentencePieceNative.nativeOpen(missingPath))
        try {
            SentencePieceNative.openOrThrow(missingPath)
            fail("Expected TokenizerLoadException for missing model path")
        } catch (expected: TokenizerLoadException) {
            assertTrue(expected.message.orEmpty().contains(missingPath))
        }
    }

    @Test
    fun corruptFileReturnsZeroAndThrowsTokenizerLoadException() {
        val targetCtx = InstrumentationRegistry.getInstrumentation().targetContext
        val corrupt = File(targetCtx.cacheDir, "corrupt_tokenizer.model")
        corrupt.writeBytes(byteArrayOf(0xFF.toByte(), 0xFE.toByte(), 0x00, 0x01, 0x02, 0x03))
        try {
            assertEquals(0L, SentencePieceNative.nativeOpen(corrupt.absolutePath))
            try {
                SentencePieceNative.openOrThrow(corrupt.absolutePath)
                fail("Expected TokenizerLoadException for corrupt model file")
            } catch (expected: TokenizerLoadException) {
                assertTrue(expected.message.orEmpty().contains(corrupt.absolutePath))
            }
        } finally {
            corrupt.delete()
        }
    }
}
