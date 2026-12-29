package app.inphotomaniak.ml.ui

import android.content.pm.ApplicationInfo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.R
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.xmlpull.v1.XmlPullParser

@RunWith(AndroidJUnit4::class)
class BackupExclusionTest {

    private val validBackupDomains = setOf("root", "file", "database", "sharedpref", "external")

    @Test
    fun manifestDisablesAllowBackup() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val flags = context.applicationInfo.flags
        assertEquals(0, flags and ApplicationInfo.FLAG_ALLOW_BACKUP)
    }

    @Test
    fun backupRulesUsesOnlyFiveValidDomainsAndExcludesAllSensitivePaths() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val excluded = parseExcludesFromXmlRes(context.resources.getXml(R.xml.backup_rules))
        assertEquals(validBackupDomains, excluded.map { it.first }.toSet())
        assertTrue(excluded.all { it.second == "." })
        assertFalse("domain=\"cache\" is invalid in Android backup XML", excluded.any { it.first == "cache" })

        // Verify exact domain coverage for ml_index.db*, ml_keys.xml, ml_settings.xml, mbgl-offline.db* (incl. -journal).
        val domains = excluded.map { it.first }.toSet()
        assertTrue("database" in domains)   // covers ml_index.db, -wal, -shm, -journal
        assertTrue("sharedpref" in domains) // covers ml_keys.xml, ml_settings.xml
        assertTrue("file" in domains)       // covers ml_models/, mbgl-offline.db, -wal, -shm, -journal
        assertTrue("root" in domains)
        assertTrue("external" in domains)
    }

    @Test
    fun dataExtractionRulesExcludesAllFiveValidDomainsForCloudAndDeviceTransfer() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val parser = context.resources.getXml(R.xml.data_extraction_rules)
        val cloudExcludes = mutableSetOf<Pair<String, String>>()
        val transferExcludes = mutableSetOf<Pair<String, String>>()
        var section: String? = null

        var event = parser.eventType
        while (event != XmlPullParser.END_DOCUMENT) {
            when (event) {
                XmlPullParser.START_TAG -> when (parser.name) {
                    "cloud-backup" -> section = "cloud"
                    "device-transfer" -> section = "transfer"
                    "exclude" -> {
                        val domain = parser.getAttributeValue(null, "domain").orEmpty()
                        val path = parser.getAttributeValue(null, "path").orEmpty()
                        assertTrue("Invalid domain: $domain", domain in validBackupDomains)
                        if (section == "cloud") cloudExcludes.add(domain to path)
                        if (section == "transfer") transferExcludes.add(domain to path)
                    }
                }
                XmlPullParser.END_TAG -> when (parser.name) {
                    "cloud-backup", "device-transfer" -> section = null
                }
            }
            event = parser.next()
        }

        assertEquals(validBackupDomains, cloudExcludes.map { it.first }.toSet())
        assertEquals(validBackupDomains, transferExcludes.map { it.first }.toSet())
        assertTrue(cloudExcludes.all { it.second == "." })
        assertTrue(transferExcludes.all { it.second == "." })
    }

    private fun parseExcludesFromXmlRes(parser: XmlPullParser): List<Pair<String, String>> {
        val excludes = mutableListOf<Pair<String, String>>()
        var event = parser.eventType
        while (event != XmlPullParser.END_DOCUMENT) {
            if (event == XmlPullParser.START_TAG && parser.name == "exclude") {
                excludes.add(
                    parser.getAttributeValue(null, "domain").orEmpty() to
                        parser.getAttributeValue(null, "path").orEmpty(),
                )
            }
            event = parser.next()
        }
        return excludes
    }
}
