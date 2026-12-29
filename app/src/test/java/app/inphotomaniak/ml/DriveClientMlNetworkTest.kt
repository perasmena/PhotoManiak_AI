package app.inphotomaniak.ml

import app.inphotomaniak.Account
import app.inphotomaniak.DriveClient
import app.inphotomaniak.DriveHttpException
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.Buffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException
import java.util.concurrent.atomic.AtomicInteger

class DriveClientMlNetworkTest {

    private val account = Account("123", "secret-kdrive-token")

    @Test
    fun `parseRetryAfterSeconds handles valid malformed and negative values`() {
        assertEquals(60L, DriveClient.parseRetryAfterSeconds("60"))
        assertEquals(0L, DriveClient.parseRetryAfterSeconds(" 0 "))
        assertNull(DriveClient.parseRetryAfterSeconds(null))
        assertNull(DriveClient.parseRetryAfterSeconds(""))
        assertNull(DriveClient.parseRetryAfterSeconds("Wed, 21 Oct 2026 07:28:00 GMT"))
        assertNull(DriveClient.parseRetryAfterSeconds("-5"))
        assertNull(DriveClient.parseRetryAfterSeconds("abc"))
    }

    @Test
    fun `checkResponse populates retryAfterSeconds on DriveHttpException`() {
        val response = Response.Builder()
            .request(Request.Builder().url("https://api.kdrive.infomaniak.com/test").build())
            .protocol(Protocol.HTTP_1_1)
            .code(429)
            .message("Too Many Requests")
            .header("Retry-After", "45")
            .body("".toResponseBody("text/plain".toMediaType()))
            .build()
        val client = DriveClient(account)
        try {
            client.checkResponse(response)
            fail("Expected DriveHttpException")
        } catch (e: DriveHttpException) {
            assertEquals(429, e.status)
            assertEquals(45L, e.retryAfterSeconds)
        }
    }

    @Test
    fun `downloadThumbnailBytes returns Ok with jpeg bytes and uses thumbnail endpoint`() {
        MockWebServer().use { server ->
            val expected = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(expected)))

            val client = DriveClient(account, server.url("/"), 0)
            val result = client.downloadThumbnailBytes("42")
            assertTrue(result is ThumbnailFetchResult.Ok)
            assertArrayEquals(expected, (result as ThumbnailFetchResult.Ok).jpegBytes)

            val recorded = server.takeRequest()
            assertEquals("/2/drive/123/files/42/thumbnail?width=384&height=384", recorded.path)
            assertEquals("Bearer secret-kdrive-token", recorded.getHeader("Authorization"))
        }
    }

    @Test
    fun `downloadThumbnailBytes maps 429 401 403 500 and malformed Retry-After`() {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setResponseCode(429).setHeader("Retry-After", "12"))
            server.enqueue(MockResponse().setResponseCode(429).setHeader("Retry-After", "not-a-number"))
            server.enqueue(MockResponse().setResponseCode(401))
            server.enqueue(MockResponse().setResponseCode(403))
            server.enqueue(MockResponse().setResponseCode(500).setBody("boom"))

            val client = DriveClient(account, server.url("/"), 0)
            assertEquals(ThumbnailFetchResult.RateLimited(12L), client.downloadThumbnailBytes("42"))
            assertEquals(ThumbnailFetchResult.RateLimited(null), client.downloadThumbnailBytes("42"))
            assertEquals(ThumbnailFetchResult.AuthError(401), client.downloadThumbnailBytes("42"))
            assertEquals(ThumbnailFetchResult.AuthError(403), client.downloadThumbnailBytes("42"))

            val serverError = client.downloadThumbnailBytes("42")
            assertTrue(serverError is ThumbnailFetchResult.TransientError)
            assertEquals(500, (serverError as ThumbnailFetchResult.TransientError).httpCode)
        }
    }

    @Test
    fun `downloadThumbnailBytes shares 1100ms pace gate with DriveClient requests`() {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setResponseCode(200).setBody("""{"result":"success","data":[],"has_more":false}"""))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(byteArrayOf(1, 2, 3))))

            val client = DriveClient(account, server.url("/"), 200L)
            val startNs = System.nanoTime()
            client.list("/")
            val thumb = client.downloadThumbnailBytes("42")
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

            assertTrue(thumb is ThumbnailFetchResult.Ok)
            assertTrue("Expected shared pace gate delay >= 180ms, got ${elapsedMs}ms", elapsedMs >= 180L)
        }
    }

    @Test
    fun `downloadThumbnailBytes rejects non-numeric fileId before hitting network`() {
        MockWebServer().use { server ->
            val client = DriveClient(account, server.url("/"), 0)
            assertThrows(IllegalArgumentException::class.java) {
                client.downloadThumbnailBytes("../secret")
            }
            assertEquals(0, server.requestCount)
        }
    }

    @Test
    fun `mlDownloadHttp blocks plain http and never connects`() {
        MockWebServer().use { server ->
            val httpClient = DriveClient.createMlDownloadHttp()
            assertThrows(IOException::class.java) {
                httpClient.newCall(Request.Builder().url(server.url("/model.onnx")).build()).execute()
            }
            assertEquals(0, server.requestCount)
        }
    }

    @Test
    fun `mlDownloadHttp strips Authorization header across initial and redirected hops`() {
        val seenAuthHeaders = mutableListOf<String?>()
        val seenUrls = mutableListOf<String>()
        val client = DriveClient.createMlDownloadHttp { builder ->
            builder.addInterceptor { chain ->
                val req = chain.request()
                seenUrls += req.url.toString()
                seenAuthHeaders += req.header("Authorization")
                if (req.url.host == "github.com") {
                    Response.Builder()
                        .request(req)
                        .protocol(Protocol.HTTP_1_1)
                        .code(302)
                        .message("Found")
                        .header("Location", "https://objects.githubusercontent.com/model.onnx")
                        .body("".toResponseBody())
                        .build()
                } else {
                    Response.Builder()
                        .request(req)
                        .protocol(Protocol.HTTP_1_1)
                        .code(200)
                        .message("OK")
                        .body("ok".toResponseBody())
                        .build()
                }
            }
        }

        val req = Request.Builder()
            .url("https://github.com/org/repo/releases/download/v1/model.onnx")
            .header("Authorization", "Bearer leaked-secret")
            .header("Range", "bytes=0-100")
            .build()
        client.newCall(req).execute().use { resp ->
            assertEquals(200, resp.code)
        }

        assertEquals(2, seenUrls.size)
        assertTrue(seenAuthHeaders.all { it == null })
    }

    @Test
    fun `mlDownloadHttp aborts redirect downgrade to http and more than 5 redirects`() {
        val downgradeClient = DriveClient.createMlDownloadHttp { builder ->
            builder.addInterceptor { chain ->
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(302)
                    .message("Found")
                    .header("Location", "http://evil.example/model.onnx")
                    .body("".toResponseBody())
                    .build()
            }
        }
        assertThrows(IOException::class.java) {
            downgradeClient.newCall(Request.Builder().url("https://github.com/model.onnx").build()).execute()
        }

        val hopCounter = AtomicInteger(0)
        val loopClient = DriveClient.createMlDownloadHttp { builder ->
            builder.addInterceptor { chain ->
                val hop = hopCounter.incrementAndGet()
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(302)
                    .message("Found")
                    .header("Location", "https://cdn.example/hop/$hop")
                    .body("".toResponseBody())
                    .build()
            }
        }
        assertThrows(IOException::class.java) {
            loopClient.newCall(Request.Builder().url("https://cdn.example/start").build()).execute()
        }
        assertEquals(6, hopCounter.get()) // initial + 5 hops max
    }

    @Test
    fun `isBlockedOsmHost catches exact subdomain uppercase and trailing dot`() {
        assertTrue(DriveClient.isBlockedOsmHost("tile.openstreetmap.org"))
        assertTrue(DriveClient.isBlockedOsmHost("a.tile.openstreetmap.org"))
        assertTrue(DriveClient.isBlockedOsmHost("B.TILE.OPENSTREETMAP.ORG."))
        assertTrue(DriveClient.isBlockedOsmHost("tile.openstreetmap.org."))
        assertFalse(DriveClient.isBlockedOsmHost("tiles.openfreemap.org"))
        assertFalse(DriveClient.isBlockedOsmHost("notopenstreetmap.org"))
        assertFalse(DriveClient.isBlockedOsmHost("fake-tile.openstreetmap.org.example.com"))
    }

    @Test
    fun `mapLibreHttp blocks all requests when map tiles disabled`() {
        var calledNetwork = false
        val client = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { false },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                calledNetwork = true
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body("{}".toResponseBody())
                    .build()
            }
        }

        val err = assertThrows(IOException::class.java) {
            client.newCall(Request.Builder().url("https://tiles.openfreemap.org/styles/liberty").build()).execute()
        }
        assertTrue(err.message.orEmpty().contains("disabled", ignoreCase = true))
        assertFalse(calledNetwork)
    }

    @Test
    fun `mapLibreHttp attaches User-Agent strips Authorization and has network interceptor`() {
        var seenUa: String? = null
        var seenAuth: String? = null
        val client = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { true },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                val req = chain.request()
                seenUa = req.header("User-Agent")
                seenAuth = req.header("Authorization")
                Response.Builder()
                    .request(req)
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body("{}".toResponseBody())
                    .build()
            }
        }

        assertFalse(client.followRedirects)
        assertFalse(client.followSslRedirects)
        assertTrue("mapLibreHttp must register a networkInterceptor", client.networkInterceptors.isNotEmpty())

        val req = Request.Builder()
            .url("https://tiles.openfreemap.org/styles/liberty")
            .header("Authorization", "Bearer should-not-leak")
            .build()
        client.newCall(req).execute().use { resp -> assertEquals(200, resp.code) }
        assertEquals("PhotoManiak/0.9.2 (https://github.com/cocciasecca/PhotoManiak)", seenUa)
        assertNull(seenAuth)
    }

    @Test
    fun `mapLibreHttp blocks osm tile hosts on initial request and on 302 redirect`() {
        val seenUrls = mutableListOf<String>()
        val client = DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { true },
            appVersion = "0.9.2",
        ) { builder ->
            builder.addInterceptor { chain ->
                val url = chain.request().url.toString()
                seenUrls += url
                if (url.contains("openfreemap")) {
                    Response.Builder()
                        .request(chain.request())
                        .protocol(Protocol.HTTP_1_1)
                        .code(302)
                        .message("Found")
                        .header("Location", "https://A.TILE.OPENSTREETMAP.ORG./1/0/0.png")
                        .body("".toResponseBody())
                        .build()
                } else {
                    fail("Should never connect to blocked OSM host: $url")
                    error("unreachable")
                }
            }
        }

        // Initial OSM request blocked before reaching transport.
        assertThrows(IOException::class.java) {
            client.newCall(Request.Builder().url("https://tile.openstreetmap.org/1/0/0.png").build()).execute()
        }
        assertEquals(0, seenUrls.size)

        // 302 redirect to *.tile.openstreetmap.org (uppercase + trailing dot) blocked before second hop.
        assertThrows(IOException::class.java) {
            client.newCall(Request.Builder().url("https://tiles.openfreemap.org/tile.pbf").build()).execute()
        }
        assertEquals(1, seenUrls.size)
    }

    @Test
    fun `mapLibreHttp blocks plain http initial request and 302 http downgrade`() {
        assertThrows(IOException::class.java) {
            DriveClient.validateMapTileUrl("http://tiles.openfreemap.org/styles/liberty".toHttpUrl()) { true }
        }

        val client = DriveClient.createMapLibreHttp(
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
                        .header("Location", "http://tiles.openfreemap.org/insecure.pbf")
                        .body("".toResponseBody())
                        .build()
                } else {
                    fail("Should never connect over HTTP")
                    error("unreachable")
                }
            }
        }

        assertThrows(IOException::class.java) {
            client.newCall(Request.Builder().url("https://tiles.openfreemap.org/start.pbf").build()).execute()
        }
    }
}
