package app.inphotomaniak.ml.prefs

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MlPreferencesTest {

    @Test
    fun `defaults match design doc exactly`() {
        val prefs = MlPreferences(InMemorySharedPreferences())
        assertFalse(prefs.mlEnabled)
        assertTrue(prefs.wifiOnlyDownloads)
        assertTrue(prefs.memoriesEnabled)
        assertEquals(3, prefs.minFacesThreshold)
        assertFalse(prefs.mapTilesEnabled)
        assertEquals("https://tiles.openfreemap.org/styles/liberty", prefs.mapStyleUrl)
        assertNull(prefs.backendLatched)
        assertNull(prefs.backendReason)
        assertNull(prefs.backendBuildFp)
        assertNull(prefs.selftestPassedFp)
        assertNull(prefs.selftestPassedFpFace)
        assertNull(prefs.selftestPassedFpVision)
        assertNull(prefs.selftestPassedFpText)
        assertFalse(prefs.thermalPausedV26)
        assertEquals(0L, prefs.cwEpoch)
    }

    @Test
    fun `values persist across MlPreferences instances backed by same SharedPreferences`() {
        val backing = InMemorySharedPreferences()
        val first = MlPreferences(backing)
        first.mlEnabled = true
        first.wifiOnlyDownloads = false
        first.memoriesEnabled = false
        first.minFacesThreshold = 5
        first.mapTilesEnabled = true
        first.mapStyleUrl = "https://tiles.openfreemap.org/styles/bright"
        first.backendLatched = "CPU_FALLBACK_2T"
        first.backendReason = "Self-test cosine 0.72"
        first.backendBuildFp = "google/husky:15/AP2A:user/release-keys"
        first.selftestPassedFp = "google/husky:15/AP2A:16"
        first.selftestPassedFpFace = "face-fp:16"
        first.selftestPassedFpVision = "vision-fp:16"
        first.selftestPassedFpText = "text-fp:16"
        first.thermalPausedV26 = true

        val second = MlPreferences(backing)
        assertTrue(second.mlEnabled)
        assertFalse(second.wifiOnlyDownloads)
        assertFalse(second.memoriesEnabled)
        assertEquals(5, second.minFacesThreshold)
        assertTrue(second.mapTilesEnabled)
        assertEquals("https://tiles.openfreemap.org/styles/bright", second.mapStyleUrl)
        assertEquals("CPU_FALLBACK_2T", second.backendLatched)
        assertEquals("Self-test cosine 0.72", second.backendReason)
        assertEquals("google/husky:15/AP2A:user/release-keys", second.backendBuildFp)
        assertEquals("google/husky:15/AP2A:16", second.selftestPassedFp)
        assertEquals("face-fp:16", second.selftestPassedFpFace)
        assertEquals("vision-fp:16", second.selftestPassedFpVision)
        assertEquals("text-fp:16", second.selftestPassedFpText)
        assertTrue(second.thermalPausedV26)
    }

    @Test
    fun `nullable backend fields can be cleared back to null`() {
        val prefs = MlPreferences(InMemorySharedPreferences())
        prefs.backendLatched = "CPU_FALLBACK_2T"
        prefs.backendReason = "Crash"
        prefs.backendBuildFp = "fp1"
        prefs.selftestPassedFp = "fp1:16"

        prefs.backendLatched = null
        prefs.backendReason = null
        prefs.backendBuildFp = null
        prefs.selftestPassedFp = null

        assertNull(prefs.backendLatched)
        assertNull(prefs.backendReason)
        assertNull(prefs.backendBuildFp)
        assertNull(prefs.selftestPassedFp)
    }

    @Test
    fun `incrementCwEpoch is strictly monotonic`() {
        val prefs = MlPreferences(InMemorySharedPreferences())
        assertEquals(0L, prefs.cwEpoch)
        assertEquals(1L, prefs.incrementCwEpoch())
        assertEquals(2L, prefs.incrementCwEpoch())
        assertEquals(3L, prefs.incrementCwEpoch())
        assertEquals(3L, prefs.cwEpoch)
    }

    @Test
    fun `clear resets all preferences back to defaults`() {
        val prefs = MlPreferences(InMemorySharedPreferences())
        prefs.mlEnabled = true
        prefs.mapTilesEnabled = true
        prefs.selftestPassedFpFace = "face-fp"
        prefs.selftestPassedFpVision = "vision-fp"
        prefs.selftestPassedFpText = "text-fp"
        prefs.incrementCwEpoch()
        prefs.clear()

        assertFalse(prefs.mlEnabled)
        assertFalse(prefs.mapTilesEnabled)
        assertNull(prefs.selftestPassedFpFace)
        assertNull(prefs.selftestPassedFpVision)
        assertNull(prefs.selftestPassedFpText)
        assertEquals(0L, prefs.cwEpoch)
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            (data[key] as? String) ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            (data[key] as? Set<String>)?.toMutableSet() ?: defValues
        override fun getInt(key: String?, defValue: Int): Int =
            (data[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long =
            (data[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            (data[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            (data[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit

        private inner class EditorImpl : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private var clearRequested = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = values?.toSet()
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = null
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearRequested = true
            }
            override fun commit(): Boolean {
                if (clearRequested) data.clear()
                for ((k, v) in pending) {
                    if (v == null) data.remove(k) else data[k] = v
                }
                return true
            }
            override fun apply() {
                commit()
            }
        }
    }
}
