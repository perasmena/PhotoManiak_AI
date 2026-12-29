package app.inphotomaniak.ml.vector

import java.io.Closeable
import java.text.Normalizer
import java.util.Locale

/**
 * Minimal tokenizer contract shared between InferenceSessionCoordinator / GoldenSelfTest (Task 4)
 * and the concrete SentencePiece-backed implementation (Task 7).
 */
interface GemmaTokenizer {
    fun encodeToFixed64(rawQuery: String): LongArray
}

object GemmaTextPreprocessor {
    const val FIXED_LENGTH: Int = 64
    private val WHITESPACE_REGEX = Regex("\\s+")

    /**
     * NFKC normalize, trim, collapse internal whitespace runs to a single space, lowercase (Locale.ROOT).
     */
    fun normalize(rawQuery: String): String {
        return Normalizer.normalize(rawQuery, Normalizer.Form.NFKC)
            .trim()
            .replace(WHITESPACE_REGEX, " ")
            .lowercase(Locale.ROOT)
    }

    /**
     * Truncates/pads raw token IDs to exactly 64 int64 entries with add_bos_token = false.
     * - If rawIds.size >= 64: rawIds.take(63) + eosId (exact eosId at index 63).
     * - Else: rawIds + eosId + padId * (63 - rawIds.size).
     */
    fun padOrTruncate(rawIds: IntArray, eosId: Int, padId: Int): LongArray {
        val out = LongArray(FIXED_LENGTH)
        val copyCount = minOf(rawIds.size, FIXED_LENGTH - 1)
        for (i in 0 until copyCount) {
            out[i] = rawIds[i].toLong()
        }
        out[copyCount] = eosId.toLong()
        val padLong = padId.toLong()
        for (i in copyCount + 1 until FIXED_LENGTH) {
            out[i] = padLong
        }
        return out
    }
}

class DefaultGemmaTokenizer(
    private val processor: SentencePieceNative,
    private val handle: Long,
) : GemmaTokenizer, Closeable {

    private val lock = Any()
    private var closed = false

    private val eosIdValue: Int
    private val padIdValue: Int

    init {
        // ARM64 tagged/Scudo pointers can be negative jlong; validate strictly against 0L.
        SentencePieceNative.requireValidHandle(handle, "<native handle>")
        eosIdValue = processor.nativeEosId(handle)
        padIdValue = processor.nativePadId(handle)
    }

    override fun encodeToFixed64(rawQuery: String): LongArray {
        val normalized = GemmaTextPreprocessor.normalize(rawQuery)
        val rawIds = synchronized(lock) {
            check(!closed) { "GemmaTokenizer is closed" }
            processor.nativeEncode(handle, normalized)
        }
        return GemmaTextPreprocessor.padOrTruncate(rawIds, eosId = eosIdValue, padId = padIdValue)
    }

    override fun close() {
        synchronized(lock) {
            if (!closed) {
                closed = true
                processor.nativeClose(handle)
            }
        }
    }

    companion object {
        fun open(modelPath: String): DefaultGemmaTokenizer {
            val handle = SentencePieceNative.openOrThrow(modelPath)
            return DefaultGemmaTokenizer(SentencePieceNative, handle)
        }
    }
}
