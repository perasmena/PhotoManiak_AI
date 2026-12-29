package app.inphotomaniak.ml.ui

import android.graphics.RectF
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.Asset
import app.inphotomaniak.CaptureDate
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.PhotoInfoSheetContent
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.host.PhotoFaceChip
import app.inphotomaniak.ml.host.PhotoMlInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ComposableSearchAndPeopleUiTest {

    @get:Rule
    val compose = createComposeRule()

    @Test
    fun composableSearchSupportsPersonPlaceAndQueryChips() {
        val query = mutableStateOf("")
        val selectedPersons = mutableStateOf<List<PersonClusterUi>>(emptyList())
        val selectedPlace = mutableStateOf<PlaceSummary?>(null)
        var openedPhoto: Pair<List<String>, Int>? = null

        val alice = PersonClusterUi("c_alice", "Alice", 5, 5, true, false)
        val zurich = PlaceSummary(100, "Zurich", "CH", "Switzerland", 12, "f1")

        compose.setContent {
            SearchScreen(
                mlEnabled = true,
                queryText = query.value,
                selectedPersons = selectedPersons.value,
                availablePersons = listOf(alice),
                selectedPlace = selectedPlace.value,
                availablePlaces = listOf(zurich),
                resultFileIds = listOf("f1", "f2"),
                indexedCount = 10,
                totalCount = 20,
                showUpgradeBanner = true,
                onQueryChange = { query.value = it },
                onTogglePersonChip = { p ->
                    selectedPersons.value = if (selectedPersons.value.any { it.clusterId == p.clusterId }) {
                        selectedPersons.value.filterNot { it.clusterId == p.clusterId }
                    } else {
                        selectedPersons.value + p
                    }
                },
                onSelectPlaceChip = { selectedPlace.value = it },
                onSearchSubmit = {},
                onReindexClick = {},
                onOpenPeople = {},
                onOpenPlacesMap = {},
                onOpenMlSettings = {},
                onOpenPhoto = { ids, idx -> openedPhoto = ids to idx },
            )
        }

        compose.onNodeWithText("Indexed 10 of 20 photos").assertIsDisplayed()
        compose.onNodeWithText("Re-index").assertIsDisplayed()

        compose.onNodeWithText("Alice").performClick()
        compose.onNodeWithText("Zurich").performClick()
        compose.onNodeWithContentDescription("Search photos locally").performTextInput("snow")
        assertEquals(listOf("c_alice"), selectedPersons.value.map { it.clusterId })
        assertEquals(100, selectedPlace.value?.geonameId)
        assertEquals("snow", query.value)

        compose.onNodeWithContentDescription("Open photo f1").performClick()
        assertEquals(listOf("f1", "f2") to 0, openedPhoto)
    }

    @Test
    fun peopleScreenSupportsMergeAndLifoUndoWithConflictBanner() {
        var merged: Pair<String, String>? = null
        var undoneOp: String? = null
        val alice = PersonClusterUi("c1", "Alice", 5, 5, true, false)
        val bob = PersonClusterUi("c2", "Bob", 3, 3, false, false)
        val tiny = PersonClusterUi("c3", "Tiny", 1, 1, false, false)

        compose.setContent {
            PeopleScreen(
                clusters = listOf(bob, alice, tiny),
                minFacesThreshold = 3,
                lastUndoOp = UndoHistoryUi("op-99", "Merge"),
                undoConflictMessage = "Undo blocked by 1 newer change(s).",
                showUpgradeBanner = true,
                onReindexClick = {},
                onRenameCluster = { _, _ -> },
                onMergeClusters = { src, dst -> merged = src to dst },
                onToggleHidden = { _, _ -> },
                onTogglePinned = { _, _ -> },
                onUndoLast = { undoneOp = it },
                onDismissConflict = {},
                onSelectCluster = {},
                onBack = {},
            )
        }

        compose.onNodeWithText("Alice (Pinned)").assertIsDisplayed()
        compose.onNodeWithText("Tiny").assertDoesNotExist()
        compose.onNodeWithText("Undo blocked by 1 newer change(s).").assertIsDisplayed()

        compose.onNodeWithContentDescription("Merge Alice").performClick()
        compose.onNodeWithText("Bob (3)").performClick()
        assertEquals("c1" to "c2", merged)

        compose.onNodeWithContentDescription("Undo Merge").performClick()
        assertEquals("op-99", undoneOp)
    }

    @Test
    fun photoInfoSheetShowsOfflineCityAndFaceChipActions() {
        val asset = Asset(
            RemoteEntry("/123~img.jpg", "img.jpg", false, "image/jpeg", 1, "e1"),
            CaptureDate(1L, "2026-05-01", "Filename"),
            true,
        )
        var reassigned: Pair<String, String>? = null
        var splitFace: String? = null
        var hiddenFace: String? = null

        val info = PhotoMlInfo(
            placeLabel = "Zurich, Switzerland",
            faces = listOf(PhotoFaceChip("face1", "c1", "Alice", RectF(0.1f, 0.1f, 0.3f, 0.3f))),
            availableClusters = listOf(ClusterOption("c2", "Bob", null)),
            onReassign = { f, c -> reassigned = f to c },
            onSplit = { splitFace = it },
            onHideFace = { hiddenFace = it },
        )

        compose.setContent {
            PhotoInfoSheetContent(
                asset = asset,
                tags = emptyMap(),
                failed = false,
                mlInfo = info,
                onDismiss = {},
            )
        }

        compose.onNodeWithText("Zurich, Switzerland").assertIsDisplayed()
        compose.onNodeWithText("Alice").performClick()
        compose.onNodeWithText("Reassign").performClick()
        compose.onNodeWithText("Bob").performClick()
        assertEquals("face1" to "c2", reassigned)

        compose.onNodeWithText("Alice").performClick()
        compose.onNodeWithText("Not this person").performClick()
        assertEquals("face1", splitFace)

        compose.onNodeWithText("Alice").performClick()
        compose.onNodeWithText("Hide face").performClick()
        assertEquals("face1", hiddenFace)
        assertTrue(reassigned != null)
    }
}
