package app.inphotomaniak.ml.db

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteConstraintException
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.PauseReason
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.KeyStore

@RunWith(AndroidJUnit4::class)
class MlIndexDbIntegrationTest {

    private lateinit var context: Context
    private val testDbName = "test_ml_index.db"
    private val testPrefsName = "test_ml_keys"
    private val testKeyAlias = "test_photomaniak_ml_db_key"
    private var db: EncryptedMlIndexDb? = null

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        cleanupArtifacts()
        db = newDb()
    }

    @After
    fun tearDown() {
        runCatching { db?.resetWipeLatch() }
        runCatching { db?.closeAndDeleteAllFiles() }
        db = null
        cleanupArtifacts()
    }

    private fun newDb(): EncryptedMlIndexDb = EncryptedMlIndexDb(
        context = context,
        keyAlias = testKeyAlias,
        dbName = testDbName,
        prefsName = testPrefsName,
    )

    private fun cleanupArtifacts() {
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { suffix ->
            File(dbFile.absolutePath + suffix).delete()
        }
        context.deleteSharedPreferences(testPrefsName)
        runCatching {
            val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            if (ks.containsAlias(testKeyAlias)) {
                ks.deleteEntry(testKeyAlias)
            }
        }
    }

    private fun seedFaceAndCluster(
        targetDb: EncryptedMlIndexDb,
        faceId: String,
        fileId: String,
        clusterId: String,
        val0: Byte,
        scale: Float,
        score: Float,
        isHidden: Int = 0,
    ) {
        val vec = ByteArray(128).apply { this[0] = val0 }
        val sum = EncryptedMlIndexDb.recomputeClusterSumFp32(listOf(vec to scale))
        targetDb.withDb { sql ->
            sql.insertWithOnConflict(
                "person_clusters",
                null,
                ContentValues().apply {
                    put("cluster_id", clusterId)
                    put("display_name", "SecretPerson_$clusterId")
                    put("cover_face_id", faceId)
                    put("sum_fp32", sum)
                    put("face_count", if (isHidden == 0) 1 else 0)
                    put("photo_count", if (isHidden == 0) 1 else 0)
                    put("updated_at_ms", 1000L)
                },
                net.zetetic.database.sqlcipher.SQLiteDatabase.CONFLICT_IGNORE,
            )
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
                    put("score", score)
                    put("embedding_int8", vec)
                    put("scale", scale)
                    put("model_ver", "sface-v1")
                    put("cluster_id", clusterId)
                    put("assigned_by", "ONLINE")
                    put("is_hidden", isHidden)
                    put("cw_checked_epoch", 0)
                    put("created_at_ms", 1000L)
                },
            )
        }
    }

    private fun seedSemanticEchoPlace(
        targetDb: EncryptedMlIndexDb,
        fileId: String,
        echoPartnerId: String?,
        modelVer: String = "siglip-v1",
    ) {
        targetDb.withDb { sql ->
            sql.insert(
                "semantic_embeddings",
                null,
                ContentValues().apply {
                    put("file_id", fileId)
                    put("model_ver", modelVer)
                    put("binary_96b", ByteArray(96) { 0x55 })
                    put("int8_768b", ByteArray(768) { 1 })
                    put("scale", 0.01f)
                    put("updated_at_ms", 1000L)
                },
            )
            sql.insert(
                "photo_places",
                null,
                ContentValues().apply {
                    put("file_id", fileId)
                    put("geoname_id", 2657896)
                    put("city_name", "PlaintextZurich")
                    put("country_code", "CH")
                    put("country_name", "Switzerland")
                    put("distance_km", 1.2)
                    put("geo_db_ver", "geo-v1")
                },
            )
            if (echoPartnerId != null) {
                val a = minOf(fileId, echoPartnerId)
                val b = maxOf(fileId, echoPartnerId)
                sql.insert(
                    "visual_echoes",
                    null,
                    ContentValues().apply {
                        put("file_id_a", a)
                        put("file_id_b", b)
                        put("similarity", 0.91f)
                        put("day_gap", 45)
                        put("model_ver", modelVer)
                    },
                )
            }
        }
    }

    @Test
    fun databaseIsEncryptedAndContainsNoPlaintextOnDisk() {
        val instance = db!!
        assertEquals("1", instance.getSchemaMeta("schema_version"))
        assertFalse(instance.keystoreResetNotice)

        instance.reconcileAndUpsertAssets(
            listOf(HostMediaAsset("secret_file_id_998877", "etag-1", 1000L, 47.37, 8.54, "image/jpeg"))
        )
        seedFaceAndCluster(instance, "face_1", "secret_file_id_998877", "cluster_alpha", 80, 0.01f, 0.95f)
        seedSemanticEchoPlace(instance, "secret_file_id_998877", null)

        // Force WAL checkpoint so data is flushed into main DB file too
        instance.withDb { sql ->
            sql.rawQuery("PRAGMA wal_checkpoint(FULL);", null).use { it.moveToFirst() }
        }

        val dbFile = context.getDatabasePath(testDbName)
        assertTrue(dbFile.exists())
        val rawBytes = dbFile.readBytes()
        val header = String(rawBytes.copyOfRange(0, minOf(16, rawBytes.size)), Charsets.US_ASCII)
        assertNotEquals("SQLite format 3\u0000", header)

        val walFile = File(dbFile.absolutePath + "-wal")
        val combined = String(rawBytes, Charsets.ISO_8859_1) +
            if (walFile.exists()) String(walFile.readBytes(), Charsets.ISO_8859_1) else ""
        assertFalse("Found plaintext file_id on disk", combined.contains("secret_file_id_998877"))
        assertFalse("Found plaintext cluster name on disk", combined.contains("SecretPerson_cluster_alpha"))
        assertFalse("Found plaintext city name on disk", combined.contains("PlaintextZurich"))
    }

    @Test
    fun orphanedDbWithoutKeyAndKeyWithoutDbAndBadKeyBlobTriggerRecovery() {
        val instance = db!!
        instance.reconcileAndUpsertAssets(
            listOf(HostMediaAsset("f1", "e1", 1000L, null, null, "image/jpeg"))
        )
        instance.closeAndKeepFilesForTest()

        // Case 1: DB exists without prefs/key
        context.deleteSharedPreferences(testPrefsName)
        val recovered1 = newDb()
        assertEquals("1", recovered1.getSchemaMeta("schema_version"))
        assertTrue("Expected keystoreResetNotice on DB-without-key", recovered1.keystoreResetNotice)
        recovered1.clearKeystoreResetNotice()
        assertFalse(recovered1.keystoreResetNotice)
        recovered1.closeAndKeepFilesForTest()

        // Case 2: Key/prefs exists without DB file
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { File(dbFile.absolutePath + it).delete() }
        val recovered2 = newDb()
        assertEquals("1", recovered2.getSchemaMeta("schema_version"))
        assertTrue("Expected keystoreResetNotice on key-without-DB", recovered2.keystoreResetNotice)
        recovered2.closeAndKeepFilesForTest()

        // Case 3: Corrupted wrapped key blob in SharedPreferences
        val prefs = context.getSharedPreferences(testPrefsName, Context.MODE_PRIVATE)
        check(prefs.edit().putString(EncryptedMlIndexDb.KEY_PREF_ENTRY, "not-valid-base64-!!!").commit())
        val recovered3 = newDb()
        assertEquals("1", recovered3.getSchemaMeta("schema_version"))
        assertTrue("Expected keystoreResetNotice on invalid key blob", recovered3.keystoreResetNotice)
        db = recovered3
    }

    @Test
    fun reconcileHandlesRemoteDeleteEtagChangeClusterRecomputeAndInvalidation() {
        val instance = db!!
        var invalidations = 0
        instance.onBinaryCacheInvalidated = { invalidations++ }

        instance.reconcileAndUpsertAssets(
            listOf(
                HostMediaAsset("f1", "etag-1", 1000L, 47.0, 8.0, "image/jpeg"),
                HostMediaAsset("f2", "etag-2", 2000L, 48.0, 9.0, "image/jpeg"),
                HostMediaAsset("f3", "etag-3", 3000L, 49.0, 10.0, "image/jpeg"),
            )
        )
        invalidations = 0

        seedFaceAndCluster(instance, "face_a", "f1", "c1", 100, 0.01f, 0.9f)
        seedFaceAndCluster(instance, "face_b", "f2", "c1", 40, 0.02f, 0.8f)
        seedSemanticEchoPlace(instance, "f1", "f2")
        seedSemanticEchoPlace(instance, "f2", "f3")
        seedSemanticEchoPlace(instance, "f3", null)

        instance.markDecodeCorrupt("f1", "DECODE_FAIL")
        instance.markDecodeCorrupt("f1", "DECODE_FAIL")
        instance.markDecodeCorrupt("f1", "DECODE_FAIL") // sets CORRUPT

        // f1 ETag changed, f3 remotely deleted, f2 unchanged
        instance.reconcileAndUpsertAssets(
            listOf(
                HostMediaAsset("f1", "etag-1-new", 1500L, 47.1, 8.1, "image/jpeg"),
                HostMediaAsset("f2", "etag-2", 2000L, null, null, "image/jpeg"),
            )
        )

        assertTrue("Expected cache invalidation callback", invalidations >= 1)

        instance.withDb { sql ->
            // f3 removed everywhere
            assertEquals(0, countRows(sql, "media_index_state", "file_id = 'f3'"))
            assertEquals(0, countRows(sql, "semantic_embeddings", "file_id = 'f3'"))
            assertEquals(0, countRows(sql, "photo_places", "file_id = 'f3'"))
            // f1 ETag reset + vectors purged + visual_echoes involving f1 or f3 purged
            sql.rawQuery("SELECT retry_count, skip_reason, face_model_ver, semantic_model_ver, geo_db_ver FROM media_index_state WHERE file_id = 'f1'", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(0, c.getInt(0))
                assertTrue(c.isNull(1))
                assertTrue(c.isNull(2))
                assertTrue(c.isNull(3))
                assertTrue(c.isNull(4))
            }
            assertEquals(0, countRows(sql, "face_embeddings", "file_id = 'f1'"))
            assertEquals(0, countRows(sql, "semantic_embeddings", "file_id = 'f1'"))
            assertEquals(0, countRows(sql, "photo_places", "file_id = 'f1'"))
            assertEquals(0, countRows(sql, "visual_echoes", "file_id_a = 'f1' OR file_id_b = 'f1' OR file_id_a = 'f3' OR file_id_b = 'f3'"))

            // f2 preserved including previously stored GPS when incoming is null
            sql.rawQuery("SELECT exif_lat, exif_lon FROM media_index_state WHERE file_id = 'f2'", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(48.0, c.getDouble(0), 1e-6)
                assertEquals(9.0, c.getDouble(1), 1e-6)
            }
            assertEquals(1, countRows(sql, "semantic_embeddings", "file_id = 'f2'"))

            // Cluster c1 recomputed to contain only face_b (40 * 0.02 = 0.8)
            sql.rawQuery("SELECT face_count, photo_count, cover_face_id, sum_fp32 FROM person_clusters WHERE cluster_id = 'c1'", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(1, c.getInt(0))
                assertEquals(1, c.getInt(1))
                assertEquals("face_b", c.getString(2))
                val floats = ByteBuffer.wrap(c.getBlob(3)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                assertEquals(0.8f, floats.get(0), 1e-6f)
            }
        }
    }

    @Test
    fun deleteFilesHandlesEmptyOver999IdsAndRecomputesClusters() {
        val instance = db!!
        var invalidations = 0
        instance.onBinaryCacheInvalidated = { invalidations++ }

        // Empty no-op
        instance.deleteFiles(emptyList())
        assertEquals(0, invalidations)

        val ids = (1..1200).map { "id_$it" }
        instance.reconcileAndUpsertAssets(ids.map { HostMediaAsset(it, "e1", 1000L, null, null, "image/jpeg") })
        seedFaceAndCluster(instance, "fa", "id_1", "c_del", 50, 0.01f, 0.9f)
        seedFaceAndCluster(instance, "fb", "id_1200", "c_del", 25, 0.02f, 0.7f)
        seedSemanticEchoPlace(instance, "id_1", "id_1200")
        seedSemanticEchoPlace(instance, "id_1200", null)

        invalidations = 0
        instance.deleteFiles(ids.take(1199)) // delete id_1..id_1199, keep id_1200
        assertEquals(1, invalidations)

        instance.withDb { sql ->
            assertEquals(1, countRows(sql, "media_index_state", "1=1"))
            assertEquals(0, countRows(sql, "face_embeddings", "file_id = 'id_1'"))
            assertEquals(1, countRows(sql, "face_embeddings", "file_id = 'id_1200'"))
            assertEquals(0, countRows(sql, "visual_echoes", "file_id_a = 'id_1' OR file_id_b = 'id_1'"))

            sql.rawQuery("SELECT face_count, photo_count, cover_face_id, sum_fp32 FROM person_clusters WHERE cluster_id = 'c_del'", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(1, c.getInt(0))
                assertEquals(1, c.getInt(1))
                assertEquals("fb", c.getString(2))
                val floats = ByteBuffer.wrap(c.getBlob(3)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                assertEquals(0.5f, floats.get(0), 1e-6f)
            }
        }
    }

    @Test
    fun markDecodeCorruptSetsCorruptStrictlyOnThirdCall() {
        val instance = db!!
        instance.reconcileAndUpsertAssets(listOf(HostMediaAsset("f_corrupt", "e1", 1000L, null, null, "image/jpeg")))

        instance.markDecodeCorrupt("f_corrupt", "ERR_1")
        assertSkipState(instance, "f_corrupt", 1, null, "ERR_1")

        instance.markDecodeCorrupt("f_corrupt", "ERR_2")
        assertSkipState(instance, "f_corrupt", 2, null, "ERR_2")

        instance.markDecodeCorrupt("f_corrupt", "ERR_3")
        assertSkipState(instance, "f_corrupt", 3, "CORRUPT", "ERR_3")
    }

    private fun assertSkipState(instance: EncryptedMlIndexDb, fileId: String, expectedCount: Int, expectedReason: String?, expectedErr: String) {
        instance.withDb { sql ->
            sql.rawQuery("SELECT retry_count, skip_reason, last_error_code FROM media_index_state WHERE file_id = ?", arrayOf(fileId)).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(expectedCount, c.getInt(0))
                assertEquals(expectedReason, if (c.isNull(1)) null else c.getString(1))
                assertEquals(expectedErr, c.getString(2))
            }
        }
    }

    @Test
    fun checkConstraintsRejectInvalidEnumValues() {
        val instance = db!!
        instance.withDb { sql ->
            try {
                sql.insertOrThrow("person_clusters", null, ContentValues().apply {
                    put("cluster_id", "bad_c")
                    put("sum_fp32", ByteArray(512))
                    put("mute_mode", "INVALID_MODE")
                    put("updated_at_ms", 1L)
                })
                fail("Expected CHECK constraint failure for person_clusters.mute_mode")
            } catch (_: SQLiteConstraintException) { }

            try {
                sql.insertOrThrow("cluster_history", null, ContentValues().apply {
                    put("op_id", "bad_op")
                    put("op_type", "INVALID_OP")
                    put("source_cluster_id", "c1")
                    put("snapshot_json", "{}")
                    put("created_at_ms", 1L)
                })
                fail("Expected CHECK constraint failure for cluster_history.op_type")
            } catch (_: SQLiteConstraintException) { }

            try {
                sql.insertOrThrow("memory_mutes", null, ContentValues().apply {
                    put("mute_id", "bad_mute")
                    put("mute_type", "INVALID_MUTE")
                    put("target_key", "k")
                    put("label", "l")
                    put("created_at_ms", 1L)
                })
                fail("Expected CHECK constraint failure for memory_mutes.mute_type")
            } catch (_: SQLiteConstraintException) { }
        }
    }

    @Test
    fun checkpointsOutdatedFlagsAndTruncateIndexTablesWork() {
        val instance = db!!
        var invalidations = 0
        instance.onBinaryCacheInvalidated = { invalidations++ }

        instance.saveCheckpoint(CheckpointRow("FACE", 42, "PAUSED", PauseReason.THERMAL, 12345L))
        val cp = instance.getCheckpoint("FACE")
        assertNotNull(cp)
        assertEquals(42, cp!!.processedCount)
        assertEquals("PAUSED", cp.status)
        assertEquals(PauseReason.THERMAL, cp.pauseReason)

        instance.reconcileAndUpsertAssets(listOf(HostMediaAsset("f1", "e1", 1000L, null, null, "image/jpeg")))
        seedFaceAndCluster(instance, "fa", "f1", "c1", 10, 0.1f, 0.9f)
        seedSemanticEchoPlace(instance, "f1", null, modelVer = "siglip-v1")

        val flags = instance.hasOutdatedModelVectors(faceVer = "sface-v2", semVer = "siglip-v1", geoVer = "geo-v2")
        assertTrue(flags.face)
        assertFalse(flags.semantic)
        assertTrue(flags.geo)

        invalidations = 0
        instance.truncateIndexTables()
        assertEquals(1, invalidations)
        assertNull(instance.getCheckpoint("FACE"))

        instance.withDb { sql ->
            assertEquals(0, countRows(sql, "face_embeddings", "1=1"))
            assertEquals(0, countRows(sql, "person_clusters", "1=1"))
            assertEquals(0, countRows(sql, "cluster_history", "1=1"))
            assertEquals(0, countRows(sql, "semantic_embeddings", "1=1"))
            assertEquals(0, countRows(sql, "visual_echoes", "1=1"))
            assertEquals(0, countRows(sql, "photo_places", "1=1"))
            assertEquals(0, countRows(sql, "memory_mutes", "1=1"))
            assertEquals(0, countRows(sql, "ml_checkpoints", "1=1"))
            assertEquals(1, countRows(sql, "media_index_state", "1=1"))
        }
    }

    @Test
    fun wipeLatchBlocksReopenDeletesAllFilesAndResetAllowsSameProcessRelogin() {
        val instance = db!!
        instance.reconcileAndUpsertAssets(listOf(HostMediaAsset("f1", "e1", 1000L, null, null, "image/jpeg")))
        val dbFile = context.getDatabasePath(testDbName)
        assertTrue(dbFile.exists())

        instance.beginWipeLatch()
        try {
            instance.getCheckpoint("FACE")
            fail("Expected IllegalStateException while wipe latch active")
        } catch (_: IllegalStateException) { }

        instance.closeAndDeleteAllFiles()
        listOf("", "-wal", "-shm", "-journal").forEach { suffix ->
            assertFalse("Leftover DB artifact: $suffix", File(dbFile.absolutePath + suffix).exists())
        }

        // Same-process sign-in calls resetWipeLatch()
        instance.resetWipeLatch()
        assertEquals("1", instance.getSchemaMeta("schema_version"))
        assertTrue(dbFile.exists())
    }

    @Test
    fun batchReconcileOf5000AssetsCompletesUnder2Seconds() {
        val instance = db!!
        val assets = (1..5000).map { i ->
            HostMediaAsset("asset_$i", "etag_$i", 1_700_000_000_000L + i, 47.0 + i * 1e-4, 8.0, "image/jpeg")
        }
        val startMs = System.currentTimeMillis()
        val changed = instance.reconcileAndUpsertAssets(assets)
        val elapsedMs = System.currentTimeMillis() - startMs

        assertEquals(5000, changed)
        assertTrue("Batch reconcile of 5,000 assets took ${elapsedMs}ms (limit 2000ms)", elapsedMs < 2000L)
    }

    private fun countRows(
        sql: net.zetetic.database.sqlcipher.SQLiteDatabase,
        table: String,
        where: String,
    ): Int {
        sql.rawQuery("SELECT COUNT(*) FROM $table WHERE $where", null).use { c ->
            return if (c.moveToFirst()) c.getInt(0) else 0
        }
    }
}
