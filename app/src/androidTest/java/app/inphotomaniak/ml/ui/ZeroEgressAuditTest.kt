package app.inphotomaniak.ml.ui

import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.Account
import app.inphotomaniak.DriveClient
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.memories.MemoryCard
import okhttp3.Interceptor
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.maplibre.android.MapLibre
import org.maplibre.android.module.http.HttpRequestUtil
import java.io.IOException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean

@RunWith(AndroidJUnit4::class)
class ZeroEgressAuditTest {

    @get:Rule
    val compose = createComposeRule()

    @Test
    fun zeroOutboundRequestsDuringOfflinePlacesSearchPeopleDiscoverAndUnconsentedMap() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val recordedUrls = CopyOnWriteArrayList<String>()
        val recorder = Interceptor { chain ->
            recordedUrls.add(chain.request().url.toString())
            throw IOException("Unexpected outbound request during offline audit: ${chain.request().url}")
        }

        val driveHttp = DriveClient(Account("123", "tok")).http.newBuilder()
            .addInterceptor(recorder)
            .build()
        val mlDownloadHttp = DriveClient.createMlDownloadHttp { builder ->
            builder.addInterceptor(recorder)
        }
        val mapTilesEnabled = AtomicBoolean(false)
        val mapLibreHttp = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { mapTilesEnabled.get() },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor(recorder)
        }

        // Enforce exact ERRORS.md #3 order: MapLibre.getInstance() FIRST, THEN HttpRequestUtil.setOkHttpClient().
        compose.runOnUiThread {
            MapLibre.getInstance(context.applicationContext)
            HttpRequestUtil.setOkHttpClient(mapLibreHttp)
        }

        val place = PlaceSummary(1, "Zurich", "CH", "Switzerland", 5, "f1")
        val person = PersonClusterUi("c1", "Alice", 4, 4, true, false)
        val card = MemoryCard.OnThisDay("otd:05-01:2024", "1 year ago today", "3 photos", "f1", listOf("f1", "f2", "f3"), 1)
        val activeScreen = mutableStateOf("places")

        compose.setContent {
            when (activeScreen.value) {
                "places" -> PlacesMapScreen(
                    mapTilesEnabled = false,
                    mapStyleUrl = MlUiState.DEFAULT_MAP_STYLE_URL,
                    styleValidationError = null,
                    places = listOf(place),
                    pins = emptyList(),
                    unlocatedCount = 2,
                    onEnableMapTiles = {},
                    onStayOffline = {},
                    onApplyStyleUrl = {},
                    onSelectPlace = {},
                    onOpenUnlocated = {},
                    onOpenClusterPhotos = { _, _ -> },
                    onBack = {},
                    mapLibreHttp = mapLibreHttp,
                    showConsentSheetInitial = false,
                )
                "search" -> SearchScreen(
                    mlEnabled = true,
                    queryText = "",
                    selectedPersons = listOf(person),
                    availablePersons = listOf(person),
                    selectedPlace = place,
                    availablePlaces = listOf(place),
                    resultFileIds = listOf("f1"),
                    indexedCount = 5,
                    totalCount = 10,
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
                "people" -> PeopleScreen(
                    clusters = listOf(person),
                    minFacesThreshold = 3,
                    lastUndoOp = null,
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
                "discover" -> DiscoverScreen(
                    mlEnabled = true,
                    memoriesEnabled = true,
                    cards = listOf(card),
                    cardPeople = mapOf(card.memoryId to listOf(ClusterOption("c1", "Alice", null))),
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
        }

        // 1. Unconsented PlacesMapScreen
        compose.onNodeWithText("Zurich").assertIsDisplayed()

        // 2. Real SearchScreen
        compose.runOnUiThread { activeScreen.value = "search" }
        compose.onNodeWithText("Indexed 5 of 10 photos").assertIsDisplayed()

        // 3. Real PeopleScreen
        compose.runOnUiThread { activeScreen.value = "people" }
        compose.onNodeWithText("Alice (Pinned)").assertIsDisplayed()

        // 4. Real DiscoverScreen
        compose.runOnUiThread { activeScreen.value = "discover" }
        compose.onNodeWithText("1 year ago today").assertIsDisplayed()

        // Ensure direct calls via mapLibreHttp fail closed when consent is false.
        val unconsentedResult = runCatching {
            mapLibreHttp.newCall(
                Request.Builder().url("https://tiles.openfreemap.org/styles/liberty").build(),
            ).execute()
        }
        assertTrue(unconsentedResult.isFailure)

        // Assert zero outbound requests across all 3 intercepted clients.
        assertEquals(0, driveHttp.dispatcher.runningCallsCount())
        assertEquals(0, mlDownloadHttp.dispatcher.runningCallsCount())
        assertEquals(0, mapLibreHttp.dispatcher.runningCallsCount())
        assertTrue("Expected zero outbound network hits, got: $recordedUrls", recordedUrls.isEmpty())
    }

    @Test
    fun mapLibreHttpBlocks302RedirectToHttpOrOpenStreetMapTileHost() {
        val cert = HeldCertificate.Builder()
            .addSubjectAlternativeName("localhost")
            .addSubjectAlternativeName("127.0.0.1")
            .build()
        val serverCerts = HandshakeCertificates.Builder().heldCertificate(cert).build()
        val clientCerts = HandshakeCertificates.Builder().addTrustedCertificate(cert.certificate).build()

        val server = MockWebServer()
        server.useHttps(serverCerts.sslSocketFactory(), false)
        server.start()
        try {
            val mapLibreHttp = DriveClient.createMapLibreHttp(
                isMapTilesEnabled = { true },
                appVersion = "0.9.2",
            ) { builder ->
                builder.sslSocketFactory(clientCerts.sslSocketFactory(), clientCerts.trustManager)
                builder.hostnameVerifier { _, _ -> true }
            }

            // 1. 302 redirect to http:// MUST be blocked.
            server.enqueue(
                MockResponse()
                    .setResponseCode(302)
                    .addHeader("Location", "http://example.com/tiles/0/0/0.png"),
            )
            try {
                mapLibreHttp.newCall(Request.Builder().url(server.url("/style-http")).build()).execute().use {
                    fail("Expected IOException blocking 302 redirect to http://")
                }
            } catch (e: IOException) {
                assertTrue(e.message.orEmpty().contains("HTTPS", ignoreCase = true))
            }

            // 2. 302 redirect to *.tile.openstreetmap.org MUST be blocked.
            server.enqueue(
                MockResponse()
                    .setResponseCode(302)
                    .addHeader("Location", "https://a.tile.openstreetmap.org/0/0/0.png"),
            )
            try {
                mapLibreHttp.newCall(Request.Builder().url(server.url("/style-osm")).build()).execute().use {
                    fail("Expected IOException blocking 302 redirect to *.tile.openstreetmap.org")
                }
            } catch (e: IOException) {
                assertTrue(e.message.orEmpty().contains("OSM", ignoreCase = true))
            }

            // 3. Direct request with non-blocked mocked response succeeds.
            val stubClient = DriveClient.createMapLibreHttp(
                isMapTilesEnabled = { true },
                appVersion = "0.9.2",
            ) { builder ->
                builder.addInterceptor { chain ->
                    Response.Builder()
                        .request(chain.request())
                        .protocol(Protocol.HTTP_1_1)
                        .code(200)
                        .message("OK")
                        .body("{}".toResponseBody())
                        .build()
                }
            }
            stubClient.newCall(Request.Builder().url("https://tiles.openfreemap.org/styles/liberty").build()).execute().use { resp ->
                assertEquals(200, resp.code)
                assertTrue(resp.request.header("User-Agent").orEmpty().startsWith("PhotoManiak/0.9.2"))
            }
        } finally {
            server.shutdown()
        }
    }
}
