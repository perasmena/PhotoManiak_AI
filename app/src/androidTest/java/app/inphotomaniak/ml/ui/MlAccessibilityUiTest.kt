package app.inphotomaniak.ml.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.assertHeightIsAtLeast
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.host.MutedItem
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.memories.MemoryCard
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class MlAccessibilityUiTest {

    @get:Rule
    val compose = createComposeRule()

    private fun setLargeFontContent(content: @Composable () -> Unit) {
        compose.setContent {
            val d = LocalDensity.current
            CompositionLocalProvider(LocalDensity provides Density(d.density, fontScale = 1.5f)) {
                content()
            }
        }
    }

    @Test
    fun mlSettingsScreenIsAccessibleAtLargeFontScale() {
        setLargeFontContent {
            MlSettingsScreen(
                state = MlUiState(mlEnabled = true),
                freeStorageBytes = 1024L * 1024L * 1024L,
                isMeteredConnection = false,
                onToggleMlEnabled = {},
                onDismissKeystoreNotice = {},
                onDownloadPack = { _, _ -> },
                onPausePack = {},
                onCancelPack = {},
                onDeletePack = {},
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
        compose.onNodeWithContentDescription("Back from On-Device Intelligence")
            .assertIsDisplayed()
            .assertHeightIsAtLeast(48.dp)
        compose.onNodeWithContentDescription("Enable On-Device Intelligence")
            .assertIsDisplayed()
    }

    @Test
    fun searchScreenIsAccessibleAtLargeFontScale() {
        val samplePerson = PersonClusterUi("c1", "Alice", 4, 4, true, false)
        val samplePlace = PlaceSummary(1, "Bern", "CH", "Switzerland", 3, "f1")
        setLargeFontContent {
            SearchScreen(
                mlEnabled = true,
                queryText = "",
                selectedPersons = emptyList(),
                availablePersons = listOf(samplePerson),
                selectedPlace = null,
                availablePlaces = listOf(samplePlace),
                resultFileIds = listOf("f1"),
                indexedCount = 1,
                totalCount = 1,
                showUpgradeBanner = false,
                onQueryChange = {},
                onTogglePersonChip = {},
                onSelectPlaceChip = {},
                onSearchSubmit = {},
                onReindexClick = {},
                onOpenPeople = {},
                onOpenPlacesMap = {},
                onOpenMlSettings = {},
                onOpenPhoto = { _, _ -> },
            )
        }
        compose.onNodeWithContentDescription("Search photos locally").assertIsDisplayed()
        compose.onNodeWithText("Apply filters").assertHeightIsAtLeast(48.dp)
    }

    @Test
    fun peopleScreenIsAccessibleAtLargeFontScale() {
        val samplePerson = PersonClusterUi("c1", "Alice", 4, 4, true, false)
        setLargeFontContent {
            PeopleScreen(
                clusters = listOf(samplePerson),
                minFacesThreshold = 3,
                lastUndoOp = UndoHistoryUi("op1", "Rename"),
                undoConflictMessage = null,
                showUpgradeBanner = false,
                onReindexClick = {},
                onRenameCluster = { _, _ -> },
                onMergeClusters = { _, _ -> },
                onToggleHidden = { _, _ -> },
                onTogglePinned = { _, _ -> },
                onUndoLast = {},
                onDismissConflict = {},
                onSelectCluster = {},
                onBack = {},
            )
        }
        compose.onNodeWithContentDescription("Back from People").assertHeightIsAtLeast(48.dp)
        compose.onNodeWithContentDescription("Rename Alice").assertHeightIsAtLeast(48.dp)
    }

    @Test
    fun placesMapScreenIsAccessibleAtLargeFontScale() {
        val samplePlace = PlaceSummary(1, "Bern", "CH", "Switzerland", 3, "f1")
        setLargeFontContent {
            PlacesMapScreen(
                mapTilesEnabled = false,
                mapStyleUrl = MlUiState.DEFAULT_MAP_STYLE_URL,
                styleValidationError = null,
                places = listOf(samplePlace),
                pins = emptyList(),
                unlocatedCount = 1,
                onEnableMapTiles = {},
                onStayOffline = {},
                onApplyStyleUrl = {},
                onSelectPlace = {},
                onOpenUnlocated = {},
                onOpenClusterPhotos = { _, _ -> },
                onBack = {},
                showConsentSheetInitial = false,
            )
        }
        compose.onNodeWithContentDescription("Back from Places and Map").assertHeightIsAtLeast(48.dp)
        compose.onNodeWithContentDescription("1 photos without location").assertHeightIsAtLeast(48.dp)
    }

    @Test
    fun discoverScreenIsAccessibleAtLargeFontScale() {
        val sampleCard = MemoryCard.OnThisDay(
            "otd:01-01:2024",
            "1 year ago today",
            "3 photos",
            "f1",
            listOf("f1", "f2", "f3"),
            1,
        )
        setLargeFontContent {
            DiscoverScreen(
                mlEnabled = true,
                memoriesEnabled = true,
                cards = listOf(sampleCard),
                showUpgradeBanner = false,
                onReindexClick = {},
                onOpenMlSettings = {},
                onOpenMutedMemories = {},
                onOpenMemoryPhotos = { _, _ -> },
                onHideMemory = { _, _ -> },
                onSetPersonMute = { _, _ -> },
                onMuteDateRange = { _, _, _ -> },
            )
        }
        compose.onNodeWithContentDescription("Memory options for 1 year ago today").assertHeightIsAtLeast(48.dp)
    }

    @Test
    fun mutedMemoriesScreenIsAccessibleAtLargeFontScale() {
        val sampleMute = MutedItem("c1", "PERSON", "Alice", PersonMuteMode.SHOW_LESS)
        setLargeFontContent {
            MutedMemoriesScreen(
                items = listOf(sampleMute),
                onUnmutePerson = {},
                onUnmuteMemoryOrDate = {},
                onBack = {},
            )
        }
        compose.onNodeWithContentDescription("Unmute Alice").assertHeightIsAtLeast(48.dp)
    }

    @Test
    fun licensesAttributionScreenIsAccessibleAtLargeFontScale() {
        setLargeFontContent {
            LicensesAttributionScreen(onBack = {})
        }
        compose.onNodeWithContentDescription("Back from Licenses").assertHeightIsAtLeast(48.dp)
    }
}
