package app.inphotomaniak.ml.memories

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.geo.GeoGridMath
import app.inphotomaniak.ml.geo.GeoNamesDb
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.prefs.MlPreferences
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.time.LocalDate
import java.time.ZoneOffset

@RunWith(AndroidJUnit4::class)
class MemoryMuteRepositoryIntegrationTest {

    private lateinit var context: Context
    private lateinit var mlIndexDb: EncryptedMlIndexDb
    private lateinit var geoDbFile: File
    private lateinit var geoNamesDb: GeoNamesDb
    private lateinit var mlPrefs: MlPreferences
    private val testPrefix = "task9_mem_${System.nanoTime()}"

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        geoDbFile = File(context.cacheDir, "${testPrefix}_cities5000.db")
        createGeoFixture(geoDbFile)
        geoNamesDb = GeoNamesDb { geoDbFile }
        mlPrefs = MlPreferences(context.getSharedPreferences("${testPrefix}_settings", Context.MODE_PRIVATE))
        mlPrefs.memoriesEnabled = true
        mlIndexDb = newDb()
    }

    @After
    fun tearDown() {
        geoNamesDb.close()
        geoDbFile.delete()
        mlIndexDb.closeAndDeleteAllFiles()
        context.deleteSharedPreferences("${testPrefix}_keys")
        context.deleteSharedPreferences("${testPrefix}_settings")
    }

    private fun newDb(): EncryptedMlIndexDb = EncryptedMlIndexDb(
        context = context,
        keyAlias = "${testPrefix}_key",
        dbName = "${testPrefix}.db",
        prefsName = "${testPrefix}_keys",
    )

    private fun ms(date: LocalDate, hour: Int = 12): Long =
        date.atTime(hour, 0).atZone(ZoneOffset.UTC).toInstant().toEpochMilli()

    @Test
    fun mutesPersistAcrossDbReopenAndClearOnTruncate() = runBlocking {
        val repo = DefaultMemoryMuteRepository(mlIndexDb)
        mlIndexDb.withDb { sql ->
            sql.insert(
                "person_clusters",
                null,
                ContentValues().apply {
                    put("cluster_id", "c1")
                    put("display_name", "Alex")
                    put("sum_fp32", ByteArray(512))
                    put("face_count", 2)
                    put("photo_count", 2)
                    put("is_pinned", 0)
                    put("is_hidden", 0)
                    put("mute_mode", "NONE")
                    put("updated_at_ms", 1000L)
                },
            )
            sql.insert(
                "person_clusters",
                null,
                ContentValues().apply {
                    put("cluster_id", "c2")
                    put("display_name", "Pat")
                    put("sum_fp32", ByteArray(512))
                    put("face_count", 2)
                    put("photo_count", 2)
                    put("is_pinned", 0)
                    put("is_hidden", 0)
                    put("mute_mode", "NONE")
                    put("updated_at_ms", 1000L)
                },
            )
        }

        repo.hideMemory("otd:06-15:2024", "2 years ago today")
        repo.muteDateRange("2024-12-24", "2024-12-26", "Winter break")
        repo.setPersonMuteMode("c1", PersonMuteMode.SHOW_LESS)
        repo.setPersonMuteMode("c2", PersonMuteMode.NEVER_FEATURE)

        // Close and reopen encrypted SQLCipher DB
        mlIndexDb.closeAndKeepFilesForTest()
        mlIndexDb = newDb()
        val reopenedRepo = DefaultMemoryMuteRepository(mlIndexDb)

        val mutes = reopenedRepo.listMutes()
        assertEquals(4, mutes.size)
        val c1Mute = mutes.first { it.id == "c1" }
        assertEquals("PERSON", c1Mute.kind)
        assertEquals(PersonMuteMode.SHOW_LESS, c1Mute.personMuteMode)
        val c2Mute = mutes.first { it.id == "c2" }
        assertEquals(PersonMuteMode.NEVER_FEATURE, c2Mute.personMuteMode)
        val memMute = mutes.first { it.kind == "MEMORY_ID" }
        assertEquals("2 years ago today", memMute.label)
        val dateMute = mutes.first { it.kind == "DATE_RANGE" }
        assertEquals("Winter break", dateMute.label)

        // Unmute individual entries
        reopenedRepo.unmuteMemoryOrDate(memMute.id)
        reopenedRepo.unmutePerson("c1")
        val afterUnmute = reopenedRepo.listMutes()
        assertEquals(2, afterUnmute.size)
        assertEquals(setOf("c2", dateMute.id), afterUnmute.map { it.id }.toSet())

        // clearMlIndex() calls truncateIndexTables() -> clears mutes and clusters cleanly
        mlIndexDb.truncateIndexTables()
        assertTrue(reopenedRepo.listMutes().isEmpty())
    }

    @Test
    fun defaultMemoryGeneratorReadsSqlCipherAndGeoNamesEndToEnd() = runBlocking {
        mlIndexDb.setSchemaMeta("active_semantic_model_ver", "siglip2-v1")
        val assets = listOf(
            HostMediaAsset("p1", "e1", ms(LocalDate.of(2024, 6, 15), 10), 47.3769, 8.5417, "image/jpeg"),
            HostMediaAsset("p2", "e2", ms(LocalDate.of(2024, 6, 15), 11), 47.3769, 8.5417, "image/jpeg"),
            HostMediaAsset("p3", "e3", ms(LocalDate.of(2025, 6, 15), 10), -33.87, 151.21, "image/jpeg"),
            HostMediaAsset("p4", "e4", ms(LocalDate.of(2025, 1, 10), 10), -33.87, 151.21, "image/jpeg"),
            HostMediaAsset("p5", "e5", ms(LocalDate.of(2025, 4, 10), 10), -33.87, 151.21, "image/jpeg"),
            HostMediaAsset("p6", "e6", ms(LocalDate.of(2025, 7, 10), 10), -33.87, 151.21, "image/jpeg"),
        )
        mlIndexDb.reconcileAndUpsertAssets(assets)
        mlIndexDb.withDb { sql ->
            insertPlace(sql, "p1", 2657896, "Zürich", "CH", "Switzerland")
            insertPlace(sql, "p2", 2657896, "Zürich", "CH", "Switzerland")
            insertPlace(sql, "p3", 2147714, "Sydney", "AU", "Australia")
            insertPlace(sql, "p4", 2147714, "Sydney", "AU", "Australia")
            insertPlace(sql, "p5", 2147714, "Sydney", "AU", "Australia")
            insertPlace(sql, "p6", 2147714, "Sydney", "AU", "Australia")
            insertEcho(sql, "p1", "p3", 0.92f, 365, "siglip2-v1")
            insertEcho(sql, "p2", "p4", 0.99f, 200, "siglip2-v2") // wrong model_ver!
        }

        val generator = DefaultMemoryGenerator(
            mlIndexDb = mlIndexDb,
            geoNamesDb = geoNamesDb,
            mlPrefs = mlPrefs,
            zoneIdProvider = { ZoneOffset.UTC },
        )

        val feed = generator.buildDiscoverFeed(LocalDate.of(2026, 6, 15), emptySet())
        assertTrue(feed.any { it is MemoryCard.OnThisDay && it.memoryId == "otd:06-15:2024" })
        assertTrue(feed.any { it is MemoryCard.PhenologyOrFirst && it.memoryId == "pheno:FOUR_SEASONS:2147714" })
        val echoes = feed.filterIsInstance<MemoryCard.VisualEcho>()
        assertEquals(1, echoes.size)
        assertEquals("echo:p1:p3", echoes[0].memoryId)

        // Hiding a memory removes it on next build
        val muteRepo = DefaultMemoryMuteRepository(mlIndexDb)
        muteRepo.hideMemory("otd:06-15:2024", "2 years ago today")
        val afterHide = generator.buildDiscoverFeed(LocalDate.of(2026, 6, 15), emptySet())
        assertTrue(afterHide.none { it.memoryId == "otd:06-15:2024" })
    }

    private fun insertPlace(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        fileId: String,
        geonameId: Int,
        cityName: String,
        countryCode: String,
        countryName: String,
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
                put("distance_km", 0.5)
                put("geo_db_ver", "v1")
            },
        )
    }

    private fun insertEcho(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        fileIdA: String,
        fileIdB: String,
        similarity: Float,
        dayGap: Int,
        modelVer: String,
    ) {
        sql.insert(
            "visual_echoes",
            null,
            ContentValues().apply {
                put("file_id_a", fileIdA)
                put("file_id_b", fileIdB)
                put("similarity", similarity)
                put("day_gap", dayGap)
                put("model_ver", modelVer)
            },
        )
    }

    private fun createGeoFixture(file: File) {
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
}
