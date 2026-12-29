package app.inphotomaniak.ml.vector

class TokenizerLoadException(message: String, cause: Throwable? = null) : RuntimeException(message, cause)

object SentencePieceNative {
    @Volatile
    private var loaded: Boolean = false

    fun ensureLoaded() {
        if (!loaded) {
            synchronized(this) {
                if (!loaded) {
                    System.loadLibrary("sentencepiece_jni")
                    loaded = true
                }
            }
        }
    }

    internal fun requireValidHandle(handle: Long, path: String): Long {
        if (handle == 0L) {
            throw TokenizerLoadException("Failed to load SentencePiece model at '$path'")
        }
        return handle
    }

    fun openOrThrow(path: String): Long {
        ensureLoaded()
        return requireValidHandle(nativeOpen(path), path)
    }

    external fun nativeOpen(path: String): Long
    external fun nativeEncode(h: Long, text: String): IntArray
    external fun nativePadId(h: Long): Int
    external fun nativeEosId(h: Long): Int
    external fun nativeClose(h: Long)
}
