package app.inphotomaniak.ml.vector

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class SentencePieceContractTest {

    @Test
    fun `openOrThrow wraps zero native handle into TokenizerLoadException`() {
        try {
            SentencePieceNative.requireValidHandle(0L, "/nonexistent/tokenizer.model")
            fail("Expected TokenizerLoadException for 0L handle")
        } catch (e: TokenizerLoadException) {
            assertTrue(e.message.orEmpty().contains("/nonexistent/tokenizer.model"))
        }
    }

    @Test
    fun `openOrThrow returns positive handle unchanged`() {
        val handle = SentencePieceNative.requireValidHandle(42L, "/valid/tokenizer.model")
        assertEquals(42L, handle)
    }

    @Test
    fun `backup_rules xml uses only valid Android backup domains and excludes cache`() {
        val file = locateProjectFile("app/src/main/res/xml/backup_rules.xml")
        assertTrue("Expected backup_rules.xml at ${file.absolutePath}", file.isFile)
        val xml = file.readText(Charsets.UTF_8)
        assertValidBackupRulesXml(xml)
    }

    @Test
    fun `backup_rules validator rejects invalid cache domain`() {
        val badXml = """
            <full-backup-content>
                <exclude domain="cache" path="." />
            </full-backup-content>
        """.trimIndent()
        try {
            assertValidBackupRulesXml(badXml)
            fail("Expected validator to reject domain=\"cache\"")
        } catch (e: AssertionError) {
            assertTrue(e.message.orEmpty().contains("cache"))
        }
    }

    @Test
    fun `foss guard rules in build gradle reject mlkit and insightface coordinates`() {
        val gradleFile = locateProjectFile("app/build.gradle.kts")
        val content = gradleFile.readText(Charsets.UTF_8)
        val requiredBlockedTokens = listOf(
            "com.google.android.gms",
            "com.google.firebase",
            "com.google.android.play",
            "com.google.ads",
            "com.google.mlkit",
            "com.google.ai.edge.litert.playservices",
            "insightface",
            "buffalo_",
            "scrfd_",
            "w600k_"
        )
        requiredBlockedTokens.forEach { token ->
            assertTrue("Expected FOSS guard to block '$token'", content.contains(token))
        }
    }

    @Test
    fun `cmake build has zero FetchContent network calls and enforces 16KB page size`() {
        val cmakeFile = locateProjectFile("app/src/main/cpp/CMakeLists.txt")
        assertTrue("Expected CMakeLists.txt at ${cmakeFile.absolutePath}", cmakeFile.isFile)
        val content = cmakeFile.readText(Charsets.UTF_8)
        val activeLines = content.lineSequence()
            .map { it.substringBefore('#').trim() }
            .filter { it.isNotEmpty() }
            .joinToString("\n")
        assertFalse("CMakeLists.txt must not use FetchContent", activeLines.contains("FetchContent", ignoreCase = true))
        assertTrue("CMakeLists.txt must set C++20", content.contains("CMAKE_CXX_STANDARD 20"))
        assertTrue("CMakeLists.txt must set 16KB max-page-size", content.contains("max-page-size=16384"))
        assertTrue("CMakeLists.txt must disable shared SPM build", content.contains("SPM_ENABLE_SHARED"))
        assertTrue("CMakeLists.txt must use internal protobuf", content.contains("SPM_PROTOBUF_PROVIDER"))
        assertTrue("CMakeLists.txt must use internal absl", content.contains("SPM_ABSL_PROVIDER"))
    }

    private fun assertValidBackupRulesXml(xml: String) {
        val validDomains = setOf("root", "file", "database", "sharedpref", "external")
        val factory = DocumentBuilderFactory.newInstance()
        val doc = factory.newDocumentBuilder().parse(xml.byteInputStream(Charsets.UTF_8))
        val root = doc.documentElement
        assertEquals("full-backup-content", root.tagName)
        val excludes = root.getElementsByTagName("exclude")
        val seenDomains = mutableSetOf<String>()
        for (i in 0 until excludes.length) {
            val node = excludes.item(i) as Element
            val domain = node.getAttribute("domain")
            val path = node.getAttribute("path")
            assertNotNull("exclude domain must be present", domain)
            assertTrue("Invalid backup domain: '$domain' (allowed: $validDomains)", domain in validDomains)
            assertEquals("Expected path='.' for domain '$domain'", ".", path)
            seenDomains += domain
        }
        assertEquals("backup_rules.xml must exclude all 5 valid domains", validDomains, seenDomains)
    }

    private fun locateProjectFile(relativePath: String): File {
        val cwd = File(System.getProperty("user.dir") ?: ".")
        val candidates = listOf(
            File(cwd, relativePath),
            File(cwd.parentFile ?: cwd, relativePath),
            File(cwd, "photomaniak/$relativePath")
        )
        return candidates.firstOrNull { it.exists() } ?: candidates.first()
    }
}
