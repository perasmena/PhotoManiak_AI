package app.inphotomaniak.ml.ui

import android.app.Application
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.lifecycle.ViewModelStore
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.Account
import app.inphotomaniak.Asset
import app.inphotomaniak.CaptureDate
import app.inphotomaniak.GalleryModel
import app.inphotomaniak.GalleryState
import app.inphotomaniak.PhotoManiakTheme
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.ThemeMode
import app.inphotomaniak.Timeline
import app.inphotomaniak.ml.geo.MapPhotoPin
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.host.MutedItem
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.memories.MemoryCard
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class MapPrivacyAndDiscoverUiTest {

    @get:Rule
    val compose = createComposeRule()

    @Test
    fun mapConsentSheetClusterBottomSheetUnlocatedPillAndStyleErrorWork() {
        val tilesEnabled = mutableStateOf(false)
        val styleError = mutableStateOf<String?>(null)
        var stayedOffline = false
        var openedPhoto: Pair<List<String>, Int>? = null

        compose.setContent {
            PlacesMapScreen(
                mapTilesEnabled = tilesEnabled.value,
                mapStyleUrl = MlUiState.DEFAULT_MAP_STYLE_URL,
                styleValidationError = styleError.value,
                places = listOf(PlaceSummary(1, "Geneva", "CH", "Switzerland", 4, "f1")),
                pins = listOf(MapPhotoPin("f1", 46.2, 6.1), MapPhotoPin("f2", 46.21, 6.12)),
                unlocatedCount = 7,
                onEnableMapTiles = { tilesEnabled.value = true },
                onStayOffline = { stayedOffline = true },
                onApplyStyleUrl = { styleError.value = "Blocked OSM tile host" },
                onSelectPlace = {},
                onOpenUnlocated = {},
                onOpenClusterPhotos = { ids, idx -> openedPhoto = ids to idx },
                onBack = {},
                mapContentOverride = { pins, onClusterClick ->
                    Button(onClick = { onClusterClick(pins.map { it.fileId }) }) {
                        Text("Tap cluster")
                    }
                },
            )
        }

        // Consent sheet appears first.
        compose.onNodeWithText("Enable online map tiles?").assertIsDisplayed()
        compose.onNodeWithText("Stay Offline (Places List)").performClick()
        assertTrue(stayedOffline)
        compose.onNodeWithText("Geneva").assertIsDisplayed()
        compose.onNodeWithText("7 photos without location").assertIsDisplayed()

        // Enable map tiles -> verify cluster bottom sheet + style error.
        compose.onNodeWithText("Map Tiles").performClick()
        compose.onNodeWithText("Enable Map Tiles").performClick()
        compose.onNodeWithText("Apply").performClick()
        compose.onNodeWithText("Blocked OSM tile host").assertIsDisplayed()

        compose.onNodeWithText("Tap cluster").performClick()
        compose.onNodeWithText("2 photos at this location").assertIsDisplayed()
        compose.onNodeWithText("f1").performClick()
        assertEquals(listOf("f1", "f2") to 0, openedPhoto)
        assertFalse(tilesEnabled.value.not())
    }

    @Test
    fun discoverMuteMenuAndMutedMemoriesUnmuteWork() {
        var hiddenMemory: String? = null
        var mutedPerson: Pair<String, PersonMuteMode>? = null
        var unmutedPerson: String? = null
        val card = MemoryCard.CoPresenceArc(
            memoryId = "copres:c1-c2",
            title = "Alice & Bob",
            subtitle = "2024–2026 • 6 photos",
            coverFileId = "f1",
            fileIds = listOf("f1", "f2"),
            clusterIds = listOf("c1", "c2"),
        )
        val noPeopleCard = MemoryCard.Trip(
            memoryId = "trip:1:100",
            title = "Trip to Geneva",
            subtitle = "May 2026 • 5 photos",
            coverFileId = "f3",
            fileIds = listOf("f3", "f4"),
            geonameId = 1,
            cityName = "Geneva",
            countryCode = "CH",
        )
        val screen = mutableStateOf("discover")

        compose.setContent {
            if (screen.value == "discover") {
                DiscoverScreen(
                    mlEnabled = true,
                    memoriesEnabled = true,
                    cards = listOf(card, noPeopleCard),
                    cardPeople = mapOf(
                        card.memoryId to listOf(
                            ClusterOption("c1", "Alice", null),
                            ClusterOption("c2", "Bob", null),
                        ),
                    ),
                    showUpgradeBanner = true,
                    onReindexClick = {},
                    onOpenMlSettings = {},
                    onOpenMutedMemories = { screen.value = "muted" },
                    onOpenMemoryPhotos = { _, _ -> },
                    onHideMemory = { id, _ -> hiddenMemory = id },
                    onSetPersonMute = { id, mode -> mutedPerson = id to mode },
                    onMuteDateRange = { _, _, _ -> },
                )
            } else {
                MutedMemoriesScreen(
                    items = listOf(MutedItem("c1", "PERSON", "Alice", PersonMuteMode.NEVER_FEATURE)),
                    onUnmutePerson = { unmutedPerson = it },
                    onUnmuteMemoryOrDate = {},
                    onBack = { screen.value = "discover" },
                )
            }
        }

        // 0-person card must hide person-mute items.
        compose.onNodeWithContentDescription("Memory options for Trip to Geneva").performClick()
        compose.onNodeWithText("Hide memory").assertIsDisplayed()
        compose.onNodeWithText("Show less").assertDoesNotExist()
        compose.onNodeWithText("Never feature").assertDoesNotExist()
        compose.onNodeWithText("Mute date range").assertIsDisplayed()
        compose.onNodeWithText("Hide memory").performClick()
        assertEquals("trip:1:100", hiddenMemory)

        // Multi-person card opens picker so user selects which person to mute.
        compose.onNodeWithContentDescription("Memory options for Alice & Bob").performClick()
        compose.onNodeWithText("Never feature").performClick()
        compose.onNodeWithText("Never feature person").assertIsDisplayed()
        compose.onNodeWithText("Alice").performClick()
        assertEquals("c1" to PersonMuteMode.NEVER_FEATURE, mutedPerson)

        compose.onNodeWithContentDescription("Memory options for Alice & Bob").performClick()
        compose.onNodeWithText("Hide memory").performClick()
        assertEquals("copres:c1-c2", hiddenMemory)

        compose.onNodeWithText("Muted").performClick()
        compose.onNodeWithContentDescription("Unmute Alice").performClick()
        assertEquals("c1", unmutedPerson)
    }

    @Test
    fun timelineScreenContainsZeroMlBannersOrCards() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val store = ViewModelStore()
        val model = GalleryModel(context.applicationContext as Application)
        store.put("timeline-check", model)
        try {
            compose.waitUntil(5000) { model.state.value.ready }
            val asset = Asset(
                RemoteEntry("/100~photo.jpg", "photo.jpg", false, "image/jpeg", 1, "etag1"),
                CaptureDate(1L, "2026-11-14", "Filename"),
                true,
            )
            compose.setContent {
                PhotoManiakTheme(ThemeMode.LIGHT) {
                    val grid = rememberLazyGridState()
                    Timeline(
                        s = GalleryState(ready = true, account = Account("123", "tok"), assets = listOf(asset)),
                        model = model,
                        grid = grid,
                        onOpen = {},
                    )
                }
            }
            compose.onNodeWithText("On-Device Intelligence", substring = true).assertDoesNotExist()
            compose.onNodeWithText("Re-index", substring = true).assertDoesNotExist()
            compose.onNodeWithText("Indexed", substring = true).assertDoesNotExist()
            compose.onNodeWithText("Discover", substring = true).assertDoesNotExist()
            compose.onNodeWithText("Visual Echo", substring = true).assertDoesNotExist()
        } finally {
            store.clear()
        }
    }
}
