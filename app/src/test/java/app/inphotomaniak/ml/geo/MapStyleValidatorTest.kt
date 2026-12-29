package app.inphotomaniak.ml.geo

import app.inphotomaniak.DriveClient
import kotlinx.coroutines.runBlocking
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException

class MapStyleValidatorTest {

    private val allowedStyleUrl = "https://tiles.openfreemap.org/styles/liberty"

    private fun validator(
        enabled: Boolean = true,
        maxResponseBytes: Long = 256L * 1024,
        httpClient: okhttp3.OkHttpClient = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { enabled },
            appVersion = "0.9.2",
        ),
    ) = MapStyleValidator(
        mapLibreHttp = httpClient,
        isMapTilesEnabled = { enabled },
        maxResponseBytes = maxResponseBytes,
    )

    @Test
    fun `valid style with legacy sprite string glyphs and recursive TileJSON passes`() {
        val styleJson = """
            {
              "version": 8,
              "sprite": "https://tiles.openfreemap.org/sprites/ofm_f384/ofm",
              "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
              "sources": {
                "openmaptiles": {
                  "type": "vector",
                  "url": "https://tiles.openfreemap.org/planet"
                }
              }
            }
        """.trimIndent()
        val tileJson = """
            {
              "tilejson": "3.0.0",
              "tiles": ["https://tiles.openfreemap.org/planet/{z}/{x}/{y}.pbf"]
            }
        """.trimIndent()

        val result = validator().validateStyleJson(allowedStyleUrl, styleJson) { url ->
            assertEquals("https://tiles.openfreemap.org/planet", url)
            tileJson
        }
        assertTrue("Expected Valid, got $result", result is StyleValidationResult.Valid)
        assertEquals(allowedStyleUrl, (result as StyleValidationResult.Valid).styleUrl)
    }

    @Test
    fun `valid style with MapLibre v13 sprite array passes`() {
        val styleJson = """
            {
              "version": 8,
              "sprite": [
                {"id": "default", "url": "https://tiles.openfreemap.org/sprites/default"},
                {"id": "icons", "url": "https://tiles.versatiles.org/sprites/icons"}
              ],
              "sources": {
                "v": {
                  "type": "vector",
                  "tiles": ["https://tiles.versatiles.org/tiles/osm/{z}/{x}/{y}"]
                }
              }
            }
        """.trimIndent()
        val result = validator().validateStyleJson(allowedStyleUrl, styleJson) { error("No TileJSON fetch expected") }
        assertTrue("Expected Valid, got $result", result is StyleValidationResult.Valid)
    }

    @Test
    fun `rejects http and osm hosts in style URL`() {
        val json = """{"version":8,"sources":{}}"""
        val v = validator()
        assertTrue(v.validateStyleJson("http://tiles.openfreemap.org/styles/liberty", json) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson("https://tile.openstreetmap.org/style.json", json) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson("https://a.tile.openstreetmap.org/style.json", json) { "{}" } is StyleValidationResult.Invalid)
    }

    @Test
    fun `rejects legacy sprite string and v13 sprite array pointing to http or osm`() {
        val v = validator()
        val legacyHttp = """{"version":8,"sprite":"http://tiles.openfreemap.org/sprite","sources":{}}"""
        val legacyOsm = """{"version":8,"sprite":"https://a.tile.openstreetmap.org/sprite","sources":{}}"""
        val arrayOsm = """{"version":8,"sprite":[{"id":"ok","url":"https://tiles.openfreemap.org/s"},{"id":"bad","url":"https://b.tile.openstreetmap.org/s"}],"sources":{}}"""
        val arrayHttp = """{"version":8,"sprite":[{"id":"bad","url":"http://tiles.openfreemap.org/s"}],"sources":{}}"""

        assertTrue(v.validateStyleJson(allowedStyleUrl, legacyHttp) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, legacyOsm) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, arrayOsm) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, arrayHttp) { "{}" } is StyleValidationResult.Invalid)
    }

    @Test
    fun `rejects glyphs and sources tiles pointing to http or osm including template subdomain`() {
        val v = validator()
        val badGlyphs = """{"version":8,"glyphs":"http://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf","sources":{}}"""
        val osmGlyphs = """{"version":8,"glyphs":"https://tile.openstreetmap.org/fonts/{fontstack}/{range}.pbf","sources":{}}"""
        val badTiles = """{"version":8,"sources":{"s":{"type":"raster","tiles":["https://a.tile.openstreetmap.org/{z}/{x}/{y}.png"]}}}"""
        val templatedOsmTiles = """{"version":8,"sources":{"s":{"type":"raster","tiles":["https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"]}}}"""
        val httpTiles = """{"version":8,"sources":{"s":{"type":"raster","tiles":["http://tiles.example.org/{z}/{x}/{y}.png"]}}}"""

        assertTrue(v.validateStyleJson(allowedStyleUrl, badGlyphs) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, osmGlyphs) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, badTiles) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, templatedOsmTiles) { "{}" } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, httpTiles) { "{}" } is StyleValidationResult.Invalid)
    }

    @Test
    fun `rejects recursive depth-1 TileJSON pointing to osm or http and stops at depth 1`() {
        val styleJson = """
            {
              "version": 8,
              "sources": {
                "nested": {
                  "type": "vector",
                  "url": "https://tiles.openfreemap.org/source.json"
                }
              }
            }
        """.trimIndent()
        val badTileJson = """{"tilejson":"3.0.0","tiles":["https://a.tile.openstreetmap.org/{z}/{x}/{y}.png"]}"""
        val v = validator()
        assertTrue(v.validateStyleJson(allowedStyleUrl, styleJson) { badTileJson } is StyleValidationResult.Invalid)

        val httpTileJson = """{"tilejson":"3.0.0","tiles":["http://tiles.example.org/{z}/{x}/{y}.pbf"]}"""
        assertTrue(v.validateStyleJson(allowedStyleUrl, styleJson) { httpTileJson } is StyleValidationResult.Invalid)

        var fetchCount = 0
        val circularTileJson = """
            {
              "tilejson": "3.0.0",
              "url": "https://tiles.openfreemap.org/source.json",
              "tiles": ["https://tiles.openfreemap.org/{z}/{x}/{y}.pbf"]
            }
        """.trimIndent()
        val circularRes = v.validateStyleJson(allowedStyleUrl, styleJson) {
            fetchCount++
            circularTileJson
        }
        assertTrue(circularRes is StyleValidationResult.Valid)
        assertEquals("Must stop strictly at depth 1", 1, fetchCount)
    }

    @Test
    fun `rejects oversized TileJSON above 256 KB and invalid JSON`() {
        val styleJson = """
            {
              "version": 8,
              "sources": {
                "big": {"type": "vector", "url": "https://tiles.openfreemap.org/big.json"}
              }
            }
        """.trimIndent()
        val oversized = "{\"tiles\":[],\"pad\":\"" + "x".repeat(260 * 1024) + "\"}"
        val v = validator()
        assertTrue(v.validateStyleJson(allowedStyleUrl, styleJson) { oversized } is StyleValidationResult.Invalid)
        assertTrue(v.validateStyleJson(allowedStyleUrl, "{not-valid-json") { "{}" } is StyleValidationResult.Invalid)
    }

    @Test
    fun `disabled map tiles refuses validate immediately with zero network call`() = runBlocking {
        MockWebServer().use { server ->
            var called = false
            val http = DriveClient.createMapLibreHttp(
                isMapTilesEnabled = { false },
                appVersion = "0.9.2",
            ) { builder ->
                builder.addInterceptor { chain ->
                    called = true
                    chain.proceed(chain.request())
                }
            }
            val result = validator(enabled = false, httpClient = http).validate(allowedStyleUrl)
            assertTrue(result is StyleValidationResult.Invalid)
            assertFalse("No network interceptor must fire when consent is disabled", called)
            assertEquals(0, server.requestCount)
        }
    }

    @Test
    fun `validate blocks 302 redirect to osm host and http downgrade through mapLibreHttp`() = runBlocking {
        val osmRedirectClient = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { true },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                if (chain.request().url.host == "tiles.openfreemap.org") {
                    Response.Builder()
                        .request(chain.request())
                        .protocol(Protocol.HTTP_1_1)
                        .code(302)
                        .message("Found")
                        .header("Location", "https://a.tile.openstreetmap.org/style.json")
                        .body("".toResponseBody())
                        .build()
                } else {
                    throw IOException("Must never connect to OSM host")
                }
            }
        }
        val osmRes = validator(enabled = true, httpClient = osmRedirectClient).validate(allowedStyleUrl)
        assertTrue("Expected Invalid on 302 to OSM host, got $osmRes", osmRes is StyleValidationResult.Invalid)

        val httpRedirectClient = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { true },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                if (chain.request().url.scheme == "https") {
                    Response.Builder()
                        .request(chain.request())
                        .protocol(Protocol.HTTP_1_1)
                        .code(302)
                        .message("Found")
                        .header("Location", "http://tiles.openfreemap.org/style.json")
                        .body("".toResponseBody())
                        .build()
                } else {
                    throw IOException("Must never connect over HTTP")
                }
            }
        }
        val httpRes = validator(enabled = true, httpClient = httpRedirectClient).validate(allowedStyleUrl)
        assertTrue("Expected Invalid on 302 HTTP downgrade, got $httpRes", httpRes is StyleValidationResult.Invalid)
    }

    @Test
    fun `validate aborts oversized style response from streaming transport`() = runBlocking {
        val hugeBody = "{\"version\":8,\"pad\":\"" + "a".repeat(300 * 1024) + "\"}"
        val client = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { true },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(hugeBody.toResponseBody())
                    .build()
            }
        }
        val result = validator(enabled = true, httpClient = client).validate(allowedStyleUrl)
        assertTrue("Expected Invalid on oversized style response, got $result", result is StyleValidationResult.Invalid)
    }
}
