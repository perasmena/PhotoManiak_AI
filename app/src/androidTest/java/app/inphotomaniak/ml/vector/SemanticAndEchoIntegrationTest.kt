package app.inphotomaniak.ml.vector

import android.content.ContentValues
import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.MlPreprocessing
import coil.disk.DiskCache
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random

@RunWith(AndroidJUnit4::class)
class SemanticAndEchoIntegrationTest {

    private lateinit var context: Context
    private lateinit var mlIndexDb: EncryptedMlIndexDb
    private val testPrefix = "task7_sem_${System.nanoTime()}"

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        mlIndexDb = EncryptedMlIndexDb(
            context = context,
            keyAlias = "${testPrefix}_key",
            dbName = "${testPrefix}.db",
            prefsName = "${testPrefix}_prefs",
        )
    }

    @After
    fun tearDown() {
        mlIndexDb.closeAndDeleteAllFiles()
        context.deleteSharedPreferences("${testPrefix}_prefs")
    }

    @Test
    fun sqlPreFilteringAndOver1200ArchivedIdsWorkWithoutBindLimitError() = runBlocking {
        val archivedIds = (1..1250).map { "arch_$it" }.toSet()
        val assets = mutableListOf<HostMediaAsset>()
        // Regular photos
        assets.add(HostMediaAsset("p1", "e1", 1_700_000_000_000L, 47.37, 8.54, "image/jpeg")) // CH, Zurich, cA+cB
        assets.add(HostMediaAsset("p2", "e2", 1_700_100_000_000L, 47.38, 8.55, "image/jpeg")) // CH, Zurich, cA+hidden cB
        assets.add(HostMediaAsset("p3", "e3", 1_700_200_000_000L, 48.85, 2.35, "image/jpeg")) // FR, Paris, cA
        assets.add(HostMediaAsset("p4", "e4", 1_700_300_000_000L, null, null, "image/jpeg"))   // unlocated
        assets.add(HostMediaAsset("p5", "e5", 1_700_400_000_000L, 0.0, 0.0, "image/jpeg"))     // null island (unlocated)
        // Archived photo that matches everything else
        assets.add(HostMediaAsset("arch_777", "ea", 1_700_500_000_000L, 47.37, 8.54, "image/jpeg"))
        // Add a handful of other archived IDs into DB too
        for (i in 1..20) {
            assets.add(HostMediaAsset("arch_$i", "ea_$i", 1_699_000_000_000L + i, 47.37, 8.54, "image/jpeg"))
        }

        mlIndexDb.reconcileAndUpsertAssets(assets)
        val unitVec = unitBasisVector(0)
        val qVec = QuantizationMath.quantize768(unitVec)
        mlIndexDb.withDb { sql ->
            insertPlace(sql, "p1", 2657896, "Zürich", "CH", "Switzerland")
            insertPlace(sql, "p2", 2657896, "Zürich", "CH", "Switzerland")
            insertPlace(sql, "p3", 2988507, "Paris", "FR", "France")
            insertPlace(sql, "arch_777", 2657896, "Zürich", "CH", "Switzerland")

            insertFace(sql, "f1", "p1", "cA", hidden = 0)
            insertFace(sql, "f2", "p1", "cB", hidden = 0)
            insertFace(sql, "f3", "p2", "cA", hidden = 0)
            insertFace(sql, "f4", "p2", "cB", hidden = 1) // hidden must be excluded!
            insertFace(sql, "f5", "p3", "cA", hidden = 0)
            insertFace(sql, "f6", "arch_777", "cA", hidden = 0)
            insertFace(sql, "f7", "arch_777", "cB", hidden = 0)

            for (id in listOf("p1", "p2", "p3", "p4", "p5", "arch_777")) {
                insertSemantic(sql, id, "siglip2-v1", qVec)
            }
        }

        val textEncoderCalls = AtomicInteger(0)
        val engine = DefaultSemanticSearchEngine(
            mlIndexDb = mlIndexDb,
            hostBridge = FakeHostBridge(assets, archivedIds),
            coordinator = UnusedCoordinator(),
            activeSemanticModelVerProvider = { "siglip2-v1" },
            textEmbedder = {
                textEncoderCalls.incrementAndGet()
                unitVec
            },
        )

        // Blank text + chips MUST skip text encoder completely
        val andRes = engine.search(
            SearchQuery(
                text = "   ",
                personClusterIds = setOf("cA", "cB"),
                includeArchived = false,
            ),
        )
        assertEquals(0, textEncoderCalls.get())
        assertEquals(listOf("p1"), andRes.fileIds) // p2 has hidden cB; arch_777 excluded via HashSet

        // Country & geoname filter
        val chRes = engine.search(SearchQuery(countryCode = "CH", includeArchived = false))
        assertEquals(listOf("p2", "p1"), chRes.fileIds) // captured_ms DESC

        val parisRes = engine.search(SearchQuery(geonameId = 2988507, includeArchived = false))
        assertEquals(listOf("p3"), parisRes.fileIds)

        // Unlocated filter (NULL + (0,0))
        val unlocatedRes = engine.search(SearchQuery(unlocatedOnly = true, includeArchived = false))
        assertEquals(listOf("p5", "p4"), unlocatedRes.fileIds)

        // Date range filter
        val rangeRes = engine.search(
            SearchQuery(
                dateRangeMs = 1_700_100_000_000L..1_700_300_000_000L,
                includeArchived = false,
            ),
        )
        assertEquals(listOf("p4", "p3", "p2"), rangeRes.fileIds)

        // Non-blank text query triggers text encoder and applies >1,200 HashSet archive filter
        val textRes = engine.search(
            SearchQuery(
                text = "snowy mountains",
                countryCode = "CH",
                includeArchived = false,
            ),
        )
        assertEquals(1, textEncoderCalls.get())
        assertEquals(setOf("p1", "p2"), textRes.fileIds.toSet())
        assertFalse(textRes.fileIds.contains("arch_777"))

        // Including archived returns arch_777 too
        val withArch = engine.search(
            SearchQuery(
                text = "snowy mountains",
                personClusterIds = setOf("cA", "cB"),
                includeArchived = true,
            ),
        )
        assertEquals(setOf("p1", "arch_777"), withArch.fileIds.toSet())
    }

    @Test
    fun mixedModelVerRowsAreStrictlyIsolatedInSearchAndVisualEchoes() = runBlocking {
        val baseDayMs = 1_700_000_000_000L
        val dayMs = 86_400_000L
        val v1Vec = QuantizationMath.quantize768(unitBasisVector(0))
        val v2Vec = QuantizationMath.quantize768(unitBasisVector(0))

        val assets = ArrayList<HostMediaAsset>(120)
        for (i in 1..100) {
            assets.add(HostMediaAsset("v1_$i", "e_v1_$i", baseDayMs + i * 1000L, null, null, "image/jpeg"))
        }
        for (i in 1..20) {
            // Put v2 photos far in time (>= 40 days) with identical vectors so they WOULD echo if not isolated
            assets.add(HostMediaAsset("v2_$i", "e_v2_$i", baseDayMs + (40L + i) * dayMs, null, null, "image/jpeg"))
        }
        mlIndexDb.reconcileAndUpsertAssets(assets)
        mlIndexDb.withDb { sql ->
            for (i in 1..100) {
                insertSemantic(sql, "v1_$i", "siglip2-v1", v1Vec)
            }
            for (i in 1..20) {
                insertSemantic(sql, "v2_$i", "siglip2-v2", v2Vec)
            }
        }

        val engine = DefaultSemanticSearchEngine(
            mlIndexDb = mlIndexDb,
            hostBridge = FakeHostBridge(assets, emptySet()),
            coordinator = UnusedCoordinator(),
            activeSemanticModelVerProvider = { "siglip2-v1" },
            textEmbedder = { unitBasisVector(0) },
        )

        val searchRes = engine.search(SearchQuery(text = "test", limit = 200))
        assertEquals(100, searchRes.totalMatched)
        assertEquals(100, searchRes.indexedCount)
        assertTrue(searchRes.fileIds.all { it.startsWith("v1_") })
        assertTrue(searchRes.fileIds.none { it.startsWith("v2_") })

        // Index echoes for a v1 photo 60 days later -> MUST NOT echo with any v2_* photo
        val targetId = "v1_probe"
        val probeAsset = HostMediaAsset(targetId, "ep", baseDayMs + 60L * dayMs, null, null, "image/jpeg")
        mlIndexDb.reconcileAndUpsertAssets(assets + probeAsset)
        mlIndexDb.withDb { sql -> insertSemantic(sql, targetId, "siglip2-v1", v1Vec) }
        engine.indexVisualEchoesFor(targetId, v1Vec, baseDayMs + 60L * dayMs, "siglip2-v1")

        mlIndexDb.withDb { sql ->
            sql.rawQuery("SELECT file_id_a, file_id_b, model_ver FROM visual_echoes", null).use { c ->
                var count = 0
                while (c.moveToNext()) {
                    val a = c.getString(0)
                    val b = c.getString(1)
                    val ver = c.getString(2)
                    assertEquals("siglip2-v1", ver)
                    assertTrue("Unexpected v2 contamination: ($a, $b)", !a.startsWith("v2_") && !b.startsWith("v2_"))
                    assertTrue("Pair must be ordered lexicographically: ($a, $b)", a < b)
                    count++
                }
                assertEquals("Expected cap at 15 echoes per photo", 15, count)
            }
        }
    }

    @Test
    fun visualEchoesSkipNullTimestampAndRecentGapAndCapAt15() = runBlocking {
        val dayMs = 86_400_000L
        val t0 = 1_700_000_000_000L
        val shared = QuantizationMath.quantize768(unitBasisVector(3))
        val assets = listOf(
            HostMediaAsset("null_ts", "e0", null, null, null, "image/jpeg"),
            HostMediaAsset("recent_10d", "e1", t0 + 10L * dayMs, null, null, "image/jpeg"),
            HostMediaAsset("old_30d", "e2", t0 + 30L * dayMs, null, null, "image/jpeg"),
            HostMediaAsset("probe", "e3", t0, null, null, "image/jpeg"),
        )
        mlIndexDb.reconcileAndUpsertAssets(assets)
        mlIndexDb.withDb { sql ->
            for (a in assets) insertSemantic(sql, a.fileId, "siglip2-v1", shared)
        }

        val engine = DefaultSemanticSearchEngine(
            mlIndexDb = mlIndexDb,
            hostBridge = FakeHostBridge(assets, emptySet()),
            coordinator = UnusedCoordinator(),
            activeSemanticModelVerProvider = { "siglip2-v1" },
        )

        // null capturedMs must skip silently without writing rows
        engine.indexVisualEchoesFor("null_ts", shared, null, "siglip2-v1")
        assertEquals(0, countEchoRows())

        // t0 matches old_30d (day_gap == 30), skips recent_10d (day_gap == 10) and null_ts
        engine.indexVisualEchoesFor("probe", shared, t0, "siglip2-v1")
        mlIndexDb.withDb { sql ->
            sql.rawQuery("SELECT file_id_a, file_id_b, day_gap FROM visual_echoes", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals("old_30d", c.getString(0))
                assertEquals("probe", c.getString(1))
                assertEquals(30, c.getInt(2))
                assertFalse(c.moveToNext())
            }
        }
    }

    @Test
    fun cacheInvalidatesOnDeleteAndEtagChangeAndValidatesBoundsAndPagination() = runBlocking {
        val rng = Random(99L)
        val dim = 768
        val base = MlPreprocessing.l2Normalize(FloatArray(dim) { rng.nextFloat() * 2f - 1f })
        val qVec = QuantizationMath.quantize768(base)

        val assets = (1..350).map { i ->
            HostMediaAsset("img_$i", "etag_$i", 1_700_000_000_000L + i * 1000L, null, null, "image/jpeg")
        }
        mlIndexDb.reconcileAndUpsertAssets(assets)
        mlIndexDb.withDb { sql ->
            sql.beginTransaction()
            try {
                for (i in 1..350) insertSemantic(sql, "img_$i", "siglip2-v1", qVec)
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }

        val engine = DefaultSemanticSearchEngine(
            mlIndexDb = mlIndexDb,
            hostBridge = FakeHostBridge(assets, emptySet()),
            coordinator = UnusedCoordinator(),
            activeSemanticModelVerProvider = { "siglip2-v1" },
            textEmbedder = { base },
        )

        // Pagination beyond default 300 pool works cleanly up to 1000
        val page2 = engine.search(SearchQuery(text = "anything", offset = 300, limit = 50))
        assertEquals(350, page2.totalMatched)
        assertEquals(50, page2.fileIds.size)

        // Delete img_1 -> cache must invalidate immediately
        mlIndexDb.deleteFiles(listOf("img_1"))
        val afterDelete = engine.search(SearchQuery(text = "anything", offset = 0, limit = 350))
        assertEquals(349, afterDelete.totalMatched)
        assertFalse(afterDelete.fileIds.contains("img_1"))

        // ETag change on img_2 -> semantic row purged and cache invalidated
        val updatedAssets = assets.filter { it.fileId != "img_1" }.map {
            if (it.fileId == "img_2") it.copy(etag = "etag_2_NEW") else it
        }
        mlIndexDb.reconcileAndUpsertAssets(updatedAssets)
        val afterEtag = engine.search(SearchQuery(text = "anything", offset = 0, limit = 350))
        assertEquals(348, afterEtag.totalMatched)
        assertFalse(afterEtag.fileIds.contains("img_2"))

        // Validation: > 10 person chips rejected
        val tooManyChips = (1..11).map { "c$it" }.toSet()
        var threwChips = false
        try {
            engine.search(SearchQuery(personClusterIds = tooManyChips))
        } catch (_: IllegalArgumentException) {
            threwChips = true
        }
        assertTrue("Expected IllegalArgumentException for >10 person chips", threwChips)

        // Validation: offset + limit > 1000 rejected
        var threwWindow = false
        try {
            engine.search(SearchQuery(offset = 900, limit = 101))
        } catch (_: IllegalArgumentException) {
            threwWindow = true
        }
        assertTrue("Expected IllegalArgumentException for offset+limit > 1000", threwWindow)

        // Empty index returns empty page safely
        mlIndexDb.truncateIndexTables()
        val emptyPage = engine.search(SearchQuery(text = "anything"))
        assertEquals(0, emptyPage.totalMatched)
        assertEquals(0, emptyPage.indexedCount)
        assertTrue(emptyPage.fileIds.isEmpty())
    }

    private fun countEchoRows(): Int = mlIndexDb.withDb { sql ->
        sql.rawQuery("SELECT COUNT(*) FROM visual_echoes", null).use { c ->
            if (c.moveToFirst()) c.getInt(0) else 0
        }
    }

    private fun insertPlace(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        fileId: String,
        geonameId: Int,
        city: String,
        countryCode: String,
        countryName: String,
    ) {
        sql.insert(
            "photo_places",
            null,
            ContentValues().apply {
                put("file_id", fileId)
                put("geoname_id", geonameId)
                put("city_name", city)
                put("country_code", countryCode)
                put("country_name", countryName)
                put("distance_km", 1.0)
                put("geo_db_ver", "geo-v1")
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
                put("model_ver", "face-v1")
                put("cluster_id", clusterId)
                put("assigned_by", "ONLINE")
                put("is_hidden", hidden)
                put("cw_checked_epoch", 0)
                put("created_at_ms", 1L)
            },
        )
    }

    private fun insertSemantic(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        fileId: String,
        modelVer: String,
        vec: QuantizedVector768,
    ) {
        sql.insert(
            "semantic_embeddings",
            null,
            ContentValues().apply {
                put("file_id", fileId)
                put("model_ver", modelVer)
                put("binary_96b", vec.binary96)
                put("int8_768b", vec.int8)
                put("scale", vec.scale)
                put("updated_at_ms", 1L)
            },
        )
    }

    private fun unitBasisVector(idx: Int): FloatArray = FloatArray(768).apply { this[idx] = 1f }

    private class FakeHostBridge(
        private val assets: List<HostMediaAsset>,
        private val archived: Set<String>,
    ) : PhotoManiakHostBridge {
        override suspend fun listEligibleImageAssets(): List<HostMediaAsset> = assets
        override suspend fun getArchivedFileIds(): Set<String> = archived
        override fun coilThumbnailCacheKey(fileId: String): String = fileId
        override fun coilDiskCache(): DiskCache? = null
        override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
            ThumbnailFetchResult.TransientError(null, "unused")
        override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
    }

    private class UnusedCoordinator : InferenceSessionCoordinator {
        override val activeBackend: StateFlow<ExecutionBackend> =
            MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
        override suspend fun <T> withFaceSessions(block: suspend (ai.onnxruntime.OrtSession, ai.onnxruntime.OrtSession) -> T): T =
            error("unused")
        override suspend fun <T> withSigLipVisionSession(block: suspend (ai.onnxruntime.OrtSession) -> T): T =
            error("unused")
        override suspend fun <T> withSigLipTextSession(block: suspend (ai.onnxruntime.OrtSession, GemmaTokenizer) -> T): T =
            error("unused")
        override suspend fun unloadAll() = Unit
    }
}
