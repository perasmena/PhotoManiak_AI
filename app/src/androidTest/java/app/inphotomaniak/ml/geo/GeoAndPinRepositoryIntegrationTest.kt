package app.inphotomaniak.ml.geo

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import app.inphotomaniak.ml.vector.SearchQuery
import coil.disk.DiskCache
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class GeoAndPinRepositoryIntegrationTest {

    private lateinit var context: Context
    private lateinit var geoDbFile: File
    private lateinit var geoNamesDb: GeoNamesDb
    private lateinit var mlIndexDb: EncryptedMlIndexDb
    private val testPrefix = "task5_geo_${System.nanoTime()}"

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        geoDbFile = File(context.cacheDir, "${testPrefix}_cities5000.db")
        createCitiesFixtureDb(geoDbFile)
        geoNamesDb = GeoNamesDb { geoDbFile }
        mlIndexDb = EncryptedMlIndexDb(
            context = context,
            keyAlias = "${testPrefix}_key",
            dbName = "${testPrefix}.db",
            prefsName = "${testPrefix}_prefs",
        )
    }

    @After
    fun tearDown() {
        geoNamesDb.close()
        geoDbFile.delete()
        mlIndexDb.closeAndDeleteAllFiles()
        context.deleteSharedPreferences("${testPrefix}_prefs")
    }

    @Test
    fun offlineGeocoderResolvesAntimeridianAndHighLatitudeUnder5ms() {
        val geocoder = DefaultOfflineGeocoder(geoNamesDb)

        // Warm open
        assertNotNull(geocoder.resolve(47.3769, 8.5417))

        val t0 = System.nanoTime()
        val savusavu = geocoder.resolve(-16.80, -179.95)
        val tromso = geocoder.resolve(69.65, 20.50)
        val zurich = geocoder.resolve(47.38, 8.54)
        val sydney = geocoder.resolve(-33.87, 151.21)
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        val avgMs = elapsedMs / 4.0

        assertEquals("Savusavu", savusavu?.cityName)
        assertEquals("FJ", savusavu?.countryCode)
        assertTrue((savusavu?.distanceKm ?: 999.0) in 74.0..79.0)

        assertEquals("Tromsø", tromso?.cityName)
        assertEquals("NO", tromso?.countryCode)
        assertTrue((tromso?.distanceKm ?: 999.0) in 57.0..63.0)

        assertEquals("Zürich", zurich?.cityName)
        assertEquals("Sydney", sydney?.cityName)
        assertNull(geocoder.resolve(0.0, 0.0))
        assertNull(geocoder.resolve(46.02, 8.54)) // > 100 km south of Zurich
        assertNotNull(geoNamesDb.getCityLatLon(2147714))

        assertTrue("Expected avg resolve < 5 ms, got $avgMs ms", avgMs < 5.0)
    }

    @Test
    fun mapPinRepositoryFiltersPinsCountsUnlocatedIncludingUnindexedAndListsPlacesOffline() = runBlocking {
        val eligibleAssets = listOf(
            HostMediaAsset("f1", "e1", 1_700_000_000_000L, 47.3769, 8.5417, "image/jpeg"), // Zurich, indexed, person p1
            HostMediaAsset("f2", "e2", 1_700_100_000_000L, 47.3800, 8.5500, "image/jpeg"), // Zurich, indexed, archived
            HostMediaAsset("f3", "e3", 1_700_200_000_000L, -33.8688, 151.2093, "image/jpeg"), // Sydney, indexed, person p2
            HostMediaAsset("f4", "e4", 1_700_300_000_000L, null, null, "image/jpeg"), // indexed, null GPS
            HostMediaAsset("f5", "e5", 1_700_400_000_000L, 0.0, 0.0, "image/jpeg"), // indexed, null-island GPS
            HostMediaAsset("f6", "e6", 1_700_500_000_000L, 95.0, 8.0, "image/jpeg"), // unindexed, invalid lat
            HostMediaAsset("f7", "e7", 1_700_600_000_000L, null, null, "image/jpeg"), // unindexed, null GPS
        )
        val archived = setOf("f2")

        // Index only f1..f5 into mlIndexDb; leave f6 & f7 unindexed!
        mlIndexDb.reconcileAndUpsertAssets(eligibleAssets.take(5))
        mlIndexDb.withDb { sql ->
            // photo_places
            insertPlace(sql, "f1", 2657896, "Zürich", "CH", "Switzerland", 0.1)
            insertPlace(sql, "f2", 2657896, "Zürich", "CH", "Switzerland", 0.8)
            insertPlace(sql, "f3", 2147714, "Sydney", "AU", "Australia", 0.2)

            // face_embeddings (f1 -> p1 visible, f3 -> p2 visible, f3 -> p1 hidden!)
            insertFace(sql, "face1", "f1", "p1", hidden = 0)
            insertFace(sql, "face2", "f3", "p2", hidden = 0)
            insertFace(sql, "face3", "f3", "p1", hidden = 1)
        }

        val bridge = FakeHostBridge(eligibleAssets, archived)
        val repo = DefaultMapPinRepository(
            mlIndexDb = mlIndexDb,
            hostBridge = bridge,
            semanticSearch = { q ->
                if (q.text == "mountains") listOf("f1", "f4") else emptyList()
            },
        )

        // All valid located pins (f1, f2, f3)
        val allPins = repo.queryPins(SearchQuery(includeArchived = true))
        assertEquals(setOf("f1", "f2", "f3"), allPins.map { it.fileId }.toSet())

        // Exclude archived (drops f2)
        val nonArchived = repo.queryPins(SearchQuery(includeArchived = false))
        assertEquals(setOf("f1", "f3"), nonArchived.map { it.fileId }.toSet())

        // Filter by personClusterIds (ignores hidden face3 on f3)
        val p1Pins = repo.queryPins(SearchQuery(personClusterIds = setOf("p1")))
        assertEquals(listOf("f1"), p1Pins.map { it.fileId })

        // Filter by place geonameId & countryCode
        assertEquals(listOf("f3"), repo.queryPins(SearchQuery(countryCode = "AU")).map { it.fileId })
        assertEquals(setOf("f1", "f2"), repo.queryPins(SearchQuery(geonameId = 2657896)).map { it.fileId }.toSet())

        // Filter by date range
        val dated = repo.queryPins(SearchQuery(dateRangeMs = 1_700_050_000_000L..1_700_250_000_000L))
        assertEquals(setOf("f2", "f3"), dated.map { it.fileId }.toSet())

        // Semantic search delegation when text is non-blank (f4 is unlocated so excluded from pins)
        val mountainPins = repo.queryPins(SearchQuery(text = "mountains"))
        assertEquals(listOf("f1"), mountainPins.map { it.fileId })

        // Unlocated count across ALL eligible assets (incl. unindexed f6 & f7): f4, f5, f6, f7 = 4
        assertEquals(4, repo.countUnlocated(SearchQuery()))
        // Unlocated count with text filter "mountains" -> only f4
        assertEquals(1, repo.countUnlocated(SearchQuery(text = "mountains")))

        // Offline places grouped by geoname_id
        val places = repo.listPlacesOffline()
        assertEquals(2, places.size)
        assertEquals(2657896, places[0].geonameId)
        assertEquals(2, places[0].photoCount)
        assertEquals("f2", places[0].coverFileId) // newest captured_ms
        assertEquals(2147714, places[1].geonameId)
        assertEquals(1, places[1].photoCount)
        assertEquals("f3", places[1].coverFileId)
    }

    private fun insertPlace(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        fileId: String,
        geonameId: Int,
        cityName: String,
        countryCode: String,
        countryName: String,
        distanceKm: Double,
    ) {
        sql.insert(
            "photo_places",
            null,
            ContentValues().apply {
                put("file_id", fileId)
                put("geoname_id", geonameId)
                put("city_name", cityName)
                putNull("admin1_name")
                put("country_code", countryCode)
                put("country_name", countryName)
                put("distance_km", distanceKm)
                put("geo_db_ver", "v1")
            },
        )
    }

    private fun insertFace(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        faceId: String,
        fileId: String,
        clusterId: String,
        hidden: Int,
    ) {
        sql.insert(
            "face_embeddings",
            null,
            ContentValues().apply {
                put("face_id", faceId)
                put("file_id", fileId)
                put("bbox_x", 0.1f)
                put("bbox_y", 0.1f)
                put("bbox_w", 0.2f)
                put("bbox_h", 0.2f)
                put("score", 0.9f)
                put("embedding_int8", ByteArray(128))
                put("scale", 0.01f)
                put("model_ver", "v1")
                put("cluster_id", clusterId)
                put("assigned_by", "ONLINE")
                put("is_hidden", hidden)
                put("cw_checked_epoch", 0)
                put("created_at_ms", 1_700_000_000_000L)
            },
        )
    }

    private fun createCitiesFixtureDb(file: File) {
        if (file.exists()) file.delete()
        val db = SQLiteDatabase.openOrCreateDatabase(file, null)
        try {
            db.execSQL(
                """
                CREATE TABLE cities (
                    geoname_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    ascii_name TEXT NOT NULL,
                    admin1_name TEXT,
                    country_code TEXT NOT NULL,
                    country_name TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    population INTEGER NOT NULL,
                    lat_bucket INTEGER NOT NULL,
                    lon_bucket INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            db.execSQL("CREATE INDEX idx_cities_grid ON cities(lat_bucket, lon_bucket)")
            val rows = listOf(
                Triple(2198148, arrayOf("Savusavu", "Savusavu", "Northern", "FJ", "Fiji"), doubleArrayOf(-16.7789, 179.3331)),
                Triple(3133895, arrayOf("Tromsø", "Tromso", "Troms", "NO", "Norway"), doubleArrayOf(69.6492, 18.9553)),
                Triple(2657896, arrayOf("Zürich", "Zurich", "Zurich", "CH", "Switzerland"), doubleArrayOf(47.3769, 8.5417)),
                Triple(2147714, arrayOf("Sydney", "Sydney", "New South Wales", "AU", "Australia"), doubleArrayOf(-33.8688, 151.2093)),
            )
            for ((id, text, coords) in rows) {
                db.insert(
                    "cities",
                    null,
                    ContentValues().apply {
                        put("geoname_id", id)
                        put("name", text[0])
                        put("ascii_name", text[1])
                        put("admin1_name", text[2])
                        put("country_code", text[3])
                        put("country_name", text[4])
                        put("lat", coords[0])
                        put("lon", coords[1])
                        put("population", 100000)
                        put("lat_bucket", GeoGridMath.latBucket(coords[0]))
                        put("lon_bucket", GeoGridMath.lonBucket(coords[1]))
                    },
                )
            }
        } finally {
            db.close()
        }
    }

    private class FakeHostBridge(
        private val assets: List<HostMediaAsset>,
        private val archived: Set<String>,
    ) : PhotoManiakHostBridge {
        override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = assets
        override suspend fun getArchivedFileIds(): Set<String> = archived
        override fun coilThumbnailCacheKey(fileId: String): String = fileId
        override fun coilDiskCache(): DiskCache? = null
        override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
            error("Zero network expected in offline geo test")
        override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
    }
}
