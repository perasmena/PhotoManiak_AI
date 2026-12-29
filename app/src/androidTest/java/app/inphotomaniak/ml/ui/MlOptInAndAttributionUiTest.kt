package app.inphotomaniak.ml.ui

import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.hasScrollToNodeAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performScrollToNode
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus
import app.inphotomaniak.ml.host.PauseReason
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class MlOptInAndAttributionUiTest {

    @get:Rule
    val compose = createComposeRule()

    @Test
    fun defaultOffOptInMeteredPromptPackStatesAndKeystoreNoticeWork() {
        val state = mutableStateOf(
            MlUiState(
                mlEnabled = false,
                keystoreResetNotice = true,
                activePauseReason = PauseReason.WAITING_CHARGER_WIFI,
                activeBackend = ExecutionBackend.CPU_FALLBACK_2T,
                backendFallbackReason = "delegate failed",
                packStates = mapOf(
                    ModelPackId.FACE_PACK to PackDownloadState(ModelPackId.FACE_PACK, PackDownloadStatus.NOT_INSTALLED),
                    ModelPackId.SIGLIP2_PACK to PackDownloadState(ModelPackId.SIGLIP2_PACK, PackDownloadStatus.VERIFYING_SHA256),
                    ModelPackId.GEONAMES_CITIES5000 to PackDownloadState(ModelPackId.GEONAMES_CITIES5000, PackDownloadStatus.INSTALLED),
                ),
            ),
        )
        var downloadedMetered: Pair<ModelPackId, Boolean>? = null
        var deletedPack: ModelPackId? = null
        var noticeDismissed = false

        compose.setContent {
            MlSettingsScreen(
                state = state.value,
                freeStorageBytes = 4L * 1024L * 1024L * 1024L,
                isMeteredConnection = true,
                onToggleMlEnabled = { enabled -> state.value = state.value.copy(mlEnabled = enabled) },
                onDismissKeystoreNotice = {
                    noticeDismissed = true
                    state.value = state.value.copy(keystoreResetNotice = false)
                },
                onDownloadPack = { id, allow -> downloadedMetered = id to allow },
                onPausePack = {},
                onCancelPack = {},
                onDeletePack = { deletedPack = it },
                onReindexPack = {},
                onIndexNow = {},
                onPauseIndexing = {},
                onClearMlIndex = {},
                onOpenMapTiles = {},
                onOpenMutedMemories = {},
                onOpenLicenses = {},
                onBack = {},
            )
        }

        // Keystore reset banner visible & dismissible.
        compose.onNodeWithContentDescription("Dismiss encryption reset notice").assertIsDisplayed().performClick()
        assertTrue(noticeDismissed)

        // Default-off switch toggles on.
        compose.onNodeWithContentDescription("Enable On-Device Intelligence").assertIsOff().performClick().assertIsOn()

        // Verifying SHA-256 status is rendered.
        compose.onNodeWithText("Verifying SHA-256...").performScrollTo().assertIsDisplayed()

        // Metered connection shows confirmation prompt before downloading.
        compose.onNodeWithContentDescription("Download Face Recognition Pack").performScrollTo().performClick()
        compose.onNodeWithText("Download on mobile data?").assertIsDisplayed()
        compose.onNodeWithText("Download now").performClick()
        assertEquals(ModelPackId.FACE_PACK to true, downloadedMetered)

        // Delete button works on installed GeoNames pack.
        compose.onNodeWithContentDescription("Delete Offline Places (GeoNames)").performScrollTo().performClick()
        assertEquals(ModelPackId.GEONAMES_CITIES5000, deletedPack)
    }

    @Test
    fun licensesAttributionScreenRendersAllNineMandatoryAttributions() {
        compose.setContent {
            LicensesAttributionScreen(onBack = {})
        }

        val requiredChecks = listOf(
            "OpenCV Zoo YuNet",
            "OpenCV Zoo SFace",
            "Google SigLIP 2",
            "ONNX Runtime",
            "Google SentencePiece v0.2.1",
            "MapLibre Native Android",
            "SQLCipher Community",
            "GeoNames",
            "OpenStreetMap",
        )
        for (title in requiredChecks) {
            compose.onNode(hasScrollToNodeAction()).performScrollToNode(hasText(title))
            compose.onNodeWithText(title).assertIsDisplayed()
        }

        compose.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("Modification disclosure", substring = true))
        compose.onNodeWithText("CC BY 4.0", substring = true).assertIsDisplayed()

        compose.onNode(hasScrollToNodeAction()).performScrollToNode(hasText("© OpenStreetMap contributors", substring = true))
        compose.onNodeWithText("ODbL").assertIsDisplayed()
    }
}
