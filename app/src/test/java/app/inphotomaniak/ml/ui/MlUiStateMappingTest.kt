package app.inphotomaniak.ml.ui

import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.OutdatedModelFlags
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus
import app.inphotomaniak.ml.host.PauseReason
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MlUiStateMappingTest {

    @Test
    fun zeroInstalledPacksForcesIndexedCountToZero() {
        val packs = mapOf(
            ModelPackId.FACE_PACK to PackDownloadState(ModelPackId.FACE_PACK, PackDownloadStatus.NOT_INSTALLED),
            ModelPackId.SIGLIP2_PACK to PackDownloadState(ModelPackId.SIGLIP2_PACK, PackDownloadStatus.DOWNLOADING, 100L, 1000L),
            ModelPackId.GEONAMES_CITIES5000 to PackDownloadState(ModelPackId.GEONAMES_CITIES5000, PackDownloadStatus.ERROR, errorMessage = "boom"),
        )
        val state = buildMlUiState(
            mlEnabled = true,
            isIndexing = false,
            packStates = packs,
            rawIndexedCount = 42,
            totalEligibleCount = 100,
            activePauseReason = null,
            activeBackend = ExecutionBackend.HARDWARE_ACCELERATED,
            backendFallbackReason = null,
            outdatedFlags = OutdatedModelFlags(false, false, false),
            mapTilesEnabled = false,
            mapStyleUrl = MlUiState.DEFAULT_MAP_STYLE_URL,
            memoriesEnabled = true,
            minFacesThreshold = 3,
            keystoreResetNotice = false,
        )
        assertEquals(0, state.indexedCount)
        assertEquals(100, state.totalEligibleCount)
    }

    @Test
    fun installedPackPreservesIndexedCountAndIsIndexingTransition() {
        val packs = mapOf(
            ModelPackId.FACE_PACK to PackDownloadState(ModelPackId.FACE_PACK, PackDownloadStatus.INSTALLED),
        )
        val idle = buildMlUiState(
            mlEnabled = true,
            isIndexing = false,
            packStates = packs,
            rawIndexedCount = 27,
            totalEligibleCount = 80,
            activePauseReason = PauseReason.MANUAL,
            activeBackend = ExecutionBackend.CPU_FALLBACK_2T,
            backendFallbackReason = "cosine=0.72",
            outdatedFlags = OutdatedModelFlags(face = true, semantic = false, geo = false),
            mapTilesEnabled = true,
            mapStyleUrl = "https://tiles.openfreemap.org/styles/bright",
            memoriesEnabled = true,
            minFacesThreshold = 3,
            keystoreResetNotice = true,
        )
        val running = idle.copy(isIndexing = true, activePauseReason = null)

        assertEquals(27, idle.indexedCount)
        assertFalse(idle.isIndexing)
        assertTrue(running.isIndexing)
        assertNull(running.activePauseReason)
        assertTrue(idle.keystoreResetNotice)
        assertTrue(hasAnyOutdated(idle.outdatedFlags))
        assertFalse(hasAnyOutdated(OutdatedModelFlags(false, false, false)))
    }

    @Test
    fun pauseReasonLabelsCoverEveryEnumValue() {
        assertNull(pauseReasonLabel(null))
        for (reason in PauseReason.entries) {
            val label = pauseReasonLabel(reason)
            assertNotNull("Expected label for $reason", label)
            assertTrue("Expected non-blank label for $reason", label!!.isNotBlank())
        }
        assertEquals("Paused manually", pauseReasonLabel(PauseReason.MANUAL))
        assertEquals("Waiting for charger and Wi-Fi", pauseReasonLabel(PauseReason.WAITING_CHARGER_WIFI))
        assertEquals("Paused: device too warm", pauseReasonLabel(PauseReason.THERMAL))
        assertEquals("Paused: low memory", pauseReasonLabel(PauseReason.LOW_MEMORY))
        assertEquals("Paused: authentication error", pauseReasonLabel(PauseReason.AUTH_ERROR))
        assertEquals("Paused: low storage", pauseReasonLabel(PauseReason.STORAGE_LOW))
    }

    @Test
    fun backendBadgeAndPackStatusLabelsAreClearEnglish() {
        assertEquals(
            "Hardware Accelerated",
            backendBadgeLabel(ExecutionBackend.HARDWARE_ACCELERATED, null),
        )
        assertEquals(
            "CPU Fallback (2T)",
            backendBadgeLabel(ExecutionBackend.CPU_FALLBACK_2T, null),
        )
        assertEquals(
            "CPU Fallback (2T) — delegate error",
            backendBadgeLabel(ExecutionBackend.CPU_FALLBACK_2T, "delegate error"),
        )
        assertEquals(
            "Verifying SHA-256...",
            packStatusLabel(PackDownloadState(ModelPackId.FACE_PACK, PackDownloadStatus.VERIFYING_SHA256)),
        )
        assertEquals(
            "Installed",
            packStatusLabel(PackDownloadState(ModelPackId.GEONAMES_CITIES5000, PackDownloadStatus.INSTALLED)),
        )
        assertEquals(
            "Not installed",
            packStatusLabel(PackDownloadState(ModelPackId.SIGLIP2_PACK, PackDownloadStatus.NOT_INSTALLED)),
        )
    }

    @Test
    fun mandatoryAttributionsContainAllNineRequiredEntries() {
        assertEquals(9, MANDATORY_ATTRIBUTIONS.size)
        val joined = MANDATORY_ATTRIBUTIONS.joinToString("\n") { "${it.title} ${it.license} ${it.detail}" }
        assertTrue(joined.contains("YuNet") && joined.contains("MIT"))
        assertTrue(joined.contains("SFace") && joined.contains("Apache-2.0") && joined.contains("MS1M"))
        assertTrue(joined.contains("SigLIP 2") && joined.contains("Apache-2.0"))
        assertTrue(joined.contains("ONNX Runtime") && joined.contains("MIT"))
        assertTrue(joined.contains("SentencePiece") && joined.contains("v0.2.1") && joined.contains("Apache-2.0"))
        assertTrue(joined.contains("MapLibre") && joined.contains("BSD-2-Clause"))
        assertTrue(joined.contains("SQLCipher") && joined.contains("BSD-3-Clause"))
        assertTrue(joined.contains("GeoNames") && joined.contains("CC BY 4.0") && joined.contains("modified", ignoreCase = true))
        assertTrue(joined.contains("© OpenStreetMap contributors") && joined.contains("ODbL"))
    }
}
