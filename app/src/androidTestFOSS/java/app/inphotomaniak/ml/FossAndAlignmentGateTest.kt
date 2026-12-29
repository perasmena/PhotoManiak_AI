package app.inphotomaniak.ml

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.BuildConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipFile

@RunWith(AndroidJUnit4::class)
class FossAndAlignmentGateTest {

    @Test
    fun fossBuildExcludesProprietaryClasses() {
        assertEquals("FOSS", BuildConfig.FLAVOR)
        val forbidden = listOf(
            "com.google.android.gms.cast.framework.CastContext",
            "com.google.firebase.FirebaseApp",
            "com.google.mlkit.vision.face.FaceDetection",
        )
        for (className in forbidden) {
            val loaded = runCatching { Class.forName(className) }.isSuccess
            assertTrue("Forbidden proprietary class present in FOSS build: $className", !loaded)
        }
    }

    @Test
    fun packagedNativeLibrariesHave16KbElfLoadAlignment() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val failures = mutableListOf<String>()
        var checked = 0

        val extractedSoFiles = if (nativeDir.isDirectory) {
            nativeDir.listFiles { file -> file.isFile && file.name.endsWith(".so") }.orEmpty()
        } else {
            emptyArray()
        }

        if (extractedSoFiles.isNotEmpty()) {
            for (so in extractedSoFiles) {
                val minAlign = parseElf64MinPtLoadAlign(so.readBytes()) ?: continue
                checked++
                if (minAlign < MIN_PAGE_ALIGNMENT_BYTES) {
                    failures.add("${so.name} (p_align=$minAlign < $MIN_PAGE_ALIGNMENT_BYTES)")
                }
            }
        } else {
            // When packaging.jniLibs.useLegacyPackaging = false, Android reads uncompressed .so entries directly from sourceDir APK.
            val apkFile = File(context.applicationInfo.sourceDir)
            assertTrue("sourceDir APK does not exist: ${apkFile.absolutePath}", apkFile.isFile)
            ZipFile(apkFile).use { zip ->
                val entries = zip.entries()
                while (entries.hasMoreElements()) {
                    val entry = entries.nextElement()
                    if (!entry.name.endsWith(".so")) continue
                    if (!entry.name.startsWith("lib/arm64-v8a/") && !entry.name.startsWith("lib/x86_64/")) continue
                    val bytes = zip.getInputStream(entry).use(InputStream::readBytes)
                    val minAlign = parseElf64MinPtLoadAlign(bytes) ?: continue
                    checked++
                    if (minAlign < MIN_PAGE_ALIGNMENT_BYTES) {
                        failures.add("${entry.name} (p_align=$minAlign < $MIN_PAGE_ALIGNMENT_BYTES)")
                    }
                }
            }
        }

        assertTrue("Expected at least one packaged 64-bit .so library to verify", checked > 0)
        assertTrue(
            "Native libraries failed 16 KB PT_LOAD alignment check:\n${failures.joinToString("\n")}",
            failures.isEmpty(),
        )
    }

    private fun parseElf64MinPtLoadAlign(bytes: ByteArray): Long? {
        if (bytes.size < 64) return null
        if (bytes[0] != 0x7F.toByte() ||
            bytes[1] != 'E'.code.toByte() ||
            bytes[2] != 'L'.code.toByte() ||
            bytes[3] != 'F'.code.toByte()
        ) {
            return null
        }
        // EI_CLASS == 2 -> ELF64
        if (bytes[4].toInt() != 2) return null
        val byteOrder = when (bytes[5].toInt()) {
            1 -> ByteOrder.LITTLE_ENDIAN
            2 -> ByteOrder.BIG_ENDIAN
            else -> return null
        }
        val hdrBuf = ByteBuffer.wrap(bytes).order(byteOrder)
        val ePhoff = hdrBuf.getLong(32)
        val ePhentsize = hdrBuf.getShort(54).toInt() and 0xFFFF
        val ePhnum = hdrBuf.getShort(56).toInt() and 0xFFFF
        if (ePhentsize < 56 || ePhnum <= 0) return null

        var minAlign = Long.MAX_VALUE
        var foundLoad = false
        for (i in 0 until ePhnum) {
            val offset = (ePhoff + i.toLong() * ePhentsize.toLong()).toInt()
            if (offset < 0 || offset + ePhentsize > bytes.size) return null
            val pType = hdrBuf.getInt(offset)
            if (pType == PT_LOAD) {
                val pAlign = hdrBuf.getLong(offset + 48)
                foundLoad = true
                if (pAlign < minAlign) {
                    minAlign = pAlign
                }
            }
        }
        return if (foundLoad) minAlign else null
    }

    companion object {
        private const val PT_LOAD = 1
        private const val MIN_PAGE_ALIGNMENT_BYTES = 16_384L
    }
}
