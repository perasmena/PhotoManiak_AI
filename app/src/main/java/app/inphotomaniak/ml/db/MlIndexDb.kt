package app.inphotomaniak.ml.db

import android.content.ContentValues
import android.content.Context
import android.content.SharedPreferences
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyPermanentlyInvalidatedException
import android.security.keystore.KeyProperties
import android.util.Base64
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.OutdatedModelFlags
import app.inphotomaniak.ml.host.PauseReason
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import net.zetetic.database.DatabaseErrorHandler
import net.zetetic.database.sqlcipher.SQLiteConnection
import net.zetetic.database.sqlcipher.SQLiteDatabase
import net.zetetic.database.sqlcipher.SQLiteDatabaseHook
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.GeneralSecurityException
import java.security.KeyStore
import java.security.SecureRandom
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

interface MlIndexDb {
    fun beginWipeLatch()
    fun resetWipeLatch()
    fun reconcileAndUpsertAssets(assets: List<HostMediaAsset>, allowPruning: Boolean = true): Int
    fun deleteFiles(fileIds: Collection<String>)
    fun markDecodeCorrupt(fileId: String, errorCode: String)
    fun getCheckpoint(pipeline: String): CheckpointRow?
    fun saveCheckpoint(row: CheckpointRow)
    fun hasOutdatedModelVectors(faceVer: String?, semVer: String?, geoVer: String?): OutdatedModelFlags
    fun truncateIndexTables()
    fun closeAndDeleteAllFiles()
}

class EncryptedMlIndexDb(
    context: Context,
    private val keyAlias: String = DEFAULT_KEY_ALIAS,
    private val dbName: String = DEFAULT_DB_NAME,
    private val prefsName: String = DEFAULT_PREFS_NAME,
) : MlIndexDb {

    private val appContext: Context = context.applicationContext
    private val dbLock = Any()

    @Volatile
    private var wipeLatched: Boolean = false

    @Volatile
    private var database: SQLiteDatabase? = null

    private var prefs: SharedPreferences =
        appContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)

    val indexMutationMutex: Mutex = Mutex()

    /**
     * Invoked after committed mutations that invalidate cached binary search vectors
     * (remote deletes, ETag resets, explicit deletes, truncates, full DB deletes).
     * Implementations MUST NOT re-enter [MlIndexDb].
     */
    @Volatile
    var onBinaryCacheInvalidated: () -> Unit = {}

    @Volatile
    var keystoreResetNotice: Boolean = false
        private set

    fun clearKeystoreResetNotice() {
        keystoreResetNotice = false
    }

    override fun beginWipeLatch() {
        synchronized(dbLock) {
            wipeLatched = true
        }
    }

    override fun resetWipeLatch() {
        synchronized(dbLock) {
            wipeLatched = false
        }
    }

    fun getSchemaMeta(key: String): String? = withDb { sql ->
        sql.rawQuery("SELECT value FROM ml_schema_meta WHERE key = ?", arrayOf(key)).use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }

    fun setSchemaMeta(key: String, value: String) = withDb { sql ->
        sql.insertWithOnConflict(
            "ml_schema_meta",
            null,
            ContentValues().apply {
                put("key", key)
                put("value", value)
            },
            SQLiteDatabase.CONFLICT_REPLACE,
        )
    }

    fun deleteSchemaMeta(key: String) = withDb { sql ->
        sql.delete("ml_schema_meta", "key = ?", arrayOf(key))
    }

    /**
     * Serializes [reconcileAndUpsertAssets] with [indexMutationMutex].
     * MUST NOT be called by a coroutine already holding [indexMutationMutex] (non-reentrant).
     */
    suspend fun reconcileAndUpsertAssetsLocked(
        assets: List<HostMediaAsset>,
        allowPruning: Boolean = true,
    ): Int =
        indexMutationMutex.withLock { reconcileAndUpsertAssets(assets, allowPruning) }

    /**
     * Serializes [deleteFiles] with [indexMutationMutex].
     * MUST NOT be called by a coroutine already holding [indexMutationMutex] (non-reentrant).
     */
    suspend fun deleteFilesLocked(fileIds: Collection<String>) =
        indexMutationMutex.withLock { deleteFiles(fileIds) }

    /**
     * Serializes [truncateIndexTables] with [indexMutationMutex].
     * MUST NOT be called by a coroutine already holding [indexMutationMutex] (non-reentrant).
     */
    suspend fun truncateIndexTablesLocked() =
        indexMutationMutex.withLock { truncateIndexTables() }

    /**
     * Low-level synchronous reconcile. Prefer [reconcileAndUpsertAssetsLocked] from suspend callers
     * not already holding [indexMutationMutex].
     */
    override fun reconcileAndUpsertAssets(assets: List<HostMediaAsset>, allowPruning: Boolean): Int {
        if (assets.isEmpty()) return 0
        val deduped = LinkedHashMap<String, HostMediaAsset>(assets.size)
        for (asset in assets) {
            deduped[asset.fileId] = asset
        }
        val nowMs = System.currentTimeMillis()
        var invalidated = false
        val mutatedCount = withDb { sql ->
            var changes = 0
            sql.beginTransaction()
            try {
                val existing = HashMap<String, String>()
                sql.rawQuery("SELECT file_id, etag FROM media_index_state", null).use { c ->
                    while (c.moveToNext()) {
                        existing[c.getString(0)] = c.getString(1)
                    }
                }

                val removedIds = if (allowPruning) {
                    existing.keys.filter { it !in deduped.keys }
                } else {
                    emptyList()
                }
                val etagChangedAssets = ArrayList<HostMediaAsset>()
                val unchangedAssets = ArrayList<HostMediaAsset>()
                val newAssets = ArrayList<HostMediaAsset>()

                for (asset in deduped.values) {
                    val prevEtag = existing[asset.fileId]
                    when {
                        prevEtag == null -> newAssets.add(asset)
                        prevEtag != asset.etag -> etagChangedAssets.add(asset)
                        else -> unchangedAssets.add(asset)
                    }
                }

                val affectedClusters = HashSet<String>()

                if (removedIds.isNotEmpty()) {
                    purgeFileDataLocked(sql, removedIds, deleteMediaState = true, affectedClusters = affectedClusters)
                    changes += removedIds.size
                    invalidated = true
                }

                if (etagChangedAssets.isNotEmpty()) {
                    val changedIds = etagChangedAssets.map { it.fileId }
                    purgeFileDataLocked(sql, changedIds, deleteMediaState = false, affectedClusters = affectedClusters)
                    val updateChanged = sql.compileStatement(
                        """
                        UPDATE media_index_state
                        SET etag = ?,
                            face_model_ver = NULL,
                            semantic_model_ver = NULL,
                            geo_db_ver = NULL,
                            exif_lat = ?,
                            exif_lon = ?,
                            captured_ms = ?,
                            last_error_code = NULL,
                            skip_reason = NULL,
                            retry_count = 0,
                            indexed_at_ms = ?
                        WHERE file_id = ?
                        """.trimIndent(),
                    )
                    updateChanged.use { stmt ->
                        for (asset in etagChangedAssets) {
                            stmt.clearBindings()
                            stmt.bindString(1, asset.etag)
                            if (asset.exifLat != null) stmt.bindDouble(2, asset.exifLat) else stmt.bindNull(2)
                            if (asset.exifLon != null) stmt.bindDouble(3, asset.exifLon) else stmt.bindNull(3)
                            if (asset.capturedMs != null) stmt.bindLong(4, asset.capturedMs) else stmt.bindNull(4)
                            stmt.bindLong(5, nowMs)
                            stmt.bindString(6, asset.fileId)
                            stmt.executeUpdateDelete()
                        }
                    }
                    changes += etagChangedAssets.size
                    invalidated = true
                }

                if (unchangedAssets.isNotEmpty()) {
                    val updateUnchanged = sql.compileStatement(
                        """
                        UPDATE media_index_state
                        SET exif_lat = COALESCE(?, exif_lat),
                            exif_lon = COALESCE(?, exif_lon),
                            captured_ms = COALESCE(?, captured_ms)
                        WHERE file_id = ?
                        """.trimIndent(),
                    )
                    updateUnchanged.use { stmt ->
                        for (asset in unchangedAssets) {
                            if (asset.exifLat == null && asset.exifLon == null && asset.capturedMs == null) continue
                            stmt.clearBindings()
                            if (asset.exifLat != null) stmt.bindDouble(1, asset.exifLat) else stmt.bindNull(1)
                            if (asset.exifLon != null) stmt.bindDouble(2, asset.exifLon) else stmt.bindNull(2)
                            if (asset.capturedMs != null) stmt.bindLong(3, asset.capturedMs) else stmt.bindNull(3)
                            stmt.bindString(4, asset.fileId)
                            stmt.executeUpdateDelete()
                        }
                    }
                }

                if (newAssets.isNotEmpty()) {
                    val insertStmt = sql.compileStatement(
                        """
                        INSERT INTO media_index_state (
                            file_id, etag, face_model_ver, semantic_model_ver, geo_db_ver,
                            exif_lat, exif_lon, captured_ms, last_error_code, skip_reason,
                            retry_count, indexed_at_ms
                        ) VALUES (?, ?, NULL, NULL, NULL, ?, ?, ?, NULL, NULL, 0, ?)
                        """.trimIndent(),
                    )
                    insertStmt.use { stmt ->
                        for (asset in newAssets) {
                            stmt.clearBindings()
                            stmt.bindString(1, asset.fileId)
                            stmt.bindString(2, asset.etag)
                            if (asset.exifLat != null) stmt.bindDouble(3, asset.exifLat) else stmt.bindNull(3)
                            if (asset.exifLon != null) stmt.bindDouble(4, asset.exifLon) else stmt.bindNull(4)
                            if (asset.capturedMs != null) stmt.bindLong(5, asset.capturedMs) else stmt.bindNull(5)
                            stmt.bindLong(6, nowMs)
                            stmt.executeInsert()
                        }
                    }
                    changes += newAssets.size
                }

                recomputeClustersLocked(sql, affectedClusters, nowMs)
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
            changes
        }
        if (invalidated) {
            onBinaryCacheInvalidated()
        }
        return mutatedCount
    }

    /**
     * Low-level synchronous delete. Prefer [deleteFilesLocked] from suspend callers
     * not already holding [indexMutationMutex].
     */
    override fun deleteFiles(fileIds: Collection<String>) {
        if (fileIds.isEmpty()) return
        val uniqueIds = fileIds.distinct()
        val nowMs = System.currentTimeMillis()
        withDb { sql ->
            sql.beginTransaction()
            try {
                val affectedClusters = HashSet<String>()
                purgeFileDataLocked(sql, uniqueIds, deleteMediaState = true, affectedClusters = affectedClusters)
                recomputeClustersLocked(sql, affectedClusters, nowMs)
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
        onBinaryCacheInvalidated()
    }

    override fun markDecodeCorrupt(fileId: String, errorCode: String) {
        val nowMs = System.currentTimeMillis()
        withDb { sql ->
            sql.beginTransaction()
            try {
                var currentRetry: Int? = null
                sql.rawQuery(
                    "SELECT retry_count FROM media_index_state WHERE file_id = ?",
                    arrayOf(fileId),
                ).use { c ->
                    if (c.moveToFirst()) currentRetry = c.getInt(0)
                }
                val (newRetry, skipReason) = nextCorruptState(currentRetry ?: 0)
                if (currentRetry == null) {
                    sql.insert(
                        "media_index_state",
                        null,
                        ContentValues().apply {
                            put("file_id", fileId)
                            put("etag", "")
                            put("last_error_code", errorCode)
                            if (skipReason != null) put("skip_reason", skipReason) else putNull("skip_reason")
                            put("retry_count", newRetry)
                            put("indexed_at_ms", nowMs)
                        },
                    )
                } else {
                    sql.update(
                        "media_index_state",
                        ContentValues().apply {
                            put("last_error_code", errorCode)
                            if (skipReason != null) put("skip_reason", skipReason) else putNull("skip_reason")
                            put("retry_count", newRetry)
                        },
                        "file_id = ?",
                        arrayOf(fileId),
                    )
                }
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
    }

    override fun getCheckpoint(pipeline: String): CheckpointRow? = withDb { sql ->
        sql.rawQuery(
            "SELECT pipeline, processed_count, status, pause_reason, updated_at_ms FROM ml_checkpoints WHERE pipeline = ?",
            arrayOf(pipeline),
        ).use { c ->
            if (!c.moveToFirst()) return@use null
            val reasonRaw = if (c.isNull(3)) null else c.getString(3)
            CheckpointRow(
                pipeline = c.getString(0),
                processedCount = c.getInt(1),
                status = c.getString(2),
                pauseReason = reasonRaw?.let { raw -> PauseReason.entries.firstOrNull { it.name == raw } },
                updatedAtMs = c.getLong(4),
            )
        }
    }

    override fun saveCheckpoint(row: CheckpointRow) {
        withDb { sql ->
            sql.insertWithOnConflict(
                "ml_checkpoints",
                null,
                ContentValues().apply {
                    put("pipeline", row.pipeline)
                    put("processed_count", row.processedCount)
                    put("status", row.status)
                    if (row.pauseReason != null) put("pause_reason", row.pauseReason.name) else putNull("pause_reason")
                    put("updated_at_ms", row.updatedAtMs)
                },
                SQLiteDatabase.CONFLICT_REPLACE,
            )
        }
    }

    override fun hasOutdatedModelVectors(
        faceVer: String?,
        semVer: String?,
        geoVer: String?,
    ): OutdatedModelFlags = withDb { sql ->
        val faceVersions = HashSet<String>()
        val semVersions = HashSet<String>()
        val geoVersions = HashSet<String>()

        if (faceVer != null) {
            collectDistinctStrings(sql, "SELECT DISTINCT face_model_ver FROM media_index_state WHERE face_model_ver IS NOT NULL AND skip_reason IS NULL", faceVersions)
            collectDistinctStrings(sql, "SELECT DISTINCT model_ver FROM face_embeddings", faceVersions)
        }
        if (semVer != null) {
            collectDistinctStrings(sql, "SELECT DISTINCT semantic_model_ver FROM media_index_state WHERE semantic_model_ver IS NOT NULL AND skip_reason IS NULL", semVersions)
            collectDistinctStrings(sql, "SELECT DISTINCT model_ver FROM semantic_embeddings", semVersions)
        }
        if (geoVer != null) {
            collectDistinctStrings(sql, "SELECT DISTINCT geo_db_ver FROM media_index_state WHERE geo_db_ver IS NOT NULL AND skip_reason IS NULL", geoVersions)
            collectDistinctStrings(sql, "SELECT DISTINCT geo_db_ver FROM photo_places", geoVersions)
        }

        computeOutdatedFlags(
            existingFaceVers = faceVersions,
            existingSemVers = semVersions,
            existingGeoVers = geoVersions,
            faceVer = faceVer,
            semVer = semVer,
            geoVer = geoVer,
        )
    }

    /**
     * Low-level synchronous truncate. Prefer [truncateIndexTablesLocked] from suspend callers
     * not already holding [indexMutationMutex].
     */
    override fun truncateIndexTables() {
        withDb { sql ->
            sql.beginTransaction()
            try {
                sql.execSQL("DELETE FROM face_embeddings")
                sql.execSQL("DELETE FROM person_clusters")
                sql.execSQL("DELETE FROM cluster_history")
                sql.execSQL("DELETE FROM semantic_embeddings")
                sql.execSQL("DELETE FROM visual_echoes")
                sql.execSQL("DELETE FROM photo_places")
                sql.execSQL("DELETE FROM memory_mutes")
                sql.execSQL("DELETE FROM ml_checkpoints")
                sql.execSQL(
                    """
                    UPDATE media_index_state
                    SET face_model_ver = NULL,
                        semantic_model_ver = NULL,
                        geo_db_ver = NULL,
                        last_error_code = NULL,
                        skip_reason = NULL,
                        retry_count = 0
                    """.trimIndent(),
                )
                sql.setTransactionSuccessful()
            } finally {
                sql.endTransaction()
            }
        }
        onBinaryCacheInvalidated()
    }

    override fun closeAndDeleteAllFiles() {
        synchronized(dbLock) {
            closeDatabaseLocked()
            deleteDatabaseFilesLocked()
        }
        onBinaryCacheInvalidated()
    }

    internal fun closeAndKeepFilesForTest() {
        synchronized(dbLock) {
            closeDatabaseLocked()
        }
    }

    internal fun <R> withDb(block: (SQLiteDatabase) -> R): R = synchronized(dbLock) {
        if (wipeLatched) {
            throw IllegalStateException("ML DB wiped for sign-out")
        }
        val sql = openOrRecoverLocked()
        block(sql)
    }

    private fun openOrRecoverLocked(): SQLiteDatabase {
        database?.takeIf { it.isOpen }?.let { return it }
        ensureSqlCipherLoaded()
        prefs = appContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)
        val dbFile = appContext.getDatabasePath(dbName)
        dbFile.parentFile?.mkdirs()

        val dbExists = dbFile.exists()
        val hasStoredKey = prefs.contains(KEY_PREF_ENTRY)

        if (dbExists != hasStoredKey) {
            return wipeAndRecreateLocked(dbFile, setResetNotice = true)
        }

        val rawKey = try {
            if (hasStoredKey) {
                unwrapOrThrowKey()
            } else {
                generateAndPersistKey()
            }
        } catch (_: KeyPermanentlyInvalidatedException) {
            return wipeAndRecreateLocked(dbFile, setResetNotice = true)
        } catch (_: GeneralSecurityException) {
            return wipeAndRecreateLocked(dbFile, setResetNotice = true)
        } catch (_: IllegalArgumentException) {
            return wipeAndRecreateLocked(dbFile, setResetNotice = true)
        }

        val opened = try {
            openEncryptedDatabase(dbFile, rawKey)
        } catch (_: Throwable) {
            rawKey.fill(0)
            return wipeAndRecreateLocked(dbFile, setResetNotice = true)
        } finally {
            rawKey.fill(0)
        }

        database = opened
        return opened
    }

    private fun wipeAndRecreateLocked(dbFile: File, setResetNotice: Boolean): SQLiteDatabase {
        closeDatabaseLocked()
        deleteDatabaseFilesLocked()
        appContext.deleteSharedPreferences(prefsName)
        prefs = appContext.getSharedPreferences(prefsName, Context.MODE_PRIVATE)
        deleteKeystoreAliasQuietly()
        dbFile.parentFile?.mkdirs()

        val freshKey = generateAndPersistKey()
        val opened = try {
            openEncryptedDatabase(dbFile, freshKey)
        } finally {
            freshKey.fill(0)
        }
        if (setResetNotice) {
            keystoreResetNotice = true
        }
        database = opened
        return opened
    }

    private fun openEncryptedDatabase(dbFile: File, rawKey: ByteArray): SQLiteDatabase {
        val rawHexBytes = formatRawHexKey(rawKey).toByteArray(Charsets.US_ASCII)
        val noOpErrorHandler = DatabaseErrorHandler { _, _ -> /* handled by openOrRecoverLocked */ }
        val hook = object : SQLiteDatabaseHook {
            override fun preKey(connection: SQLiteConnection) = Unit
            override fun postKey(connection: SQLiteConnection) {
                connection.execute("PRAGMA foreign_keys = ON;", null, null)
            }
        }
        val sql = SQLiteDatabase.openOrCreateDatabase(dbFile, rawHexBytes, null, noOpErrorHandler, hook)
        try {
            // Force decryption verification on header/schema page immediately.
            sql.rawQuery("SELECT COUNT(*) FROM sqlite_master;", null).use { c ->
                c.moveToFirst()
            }
            sql.enableWriteAheadLogging()
            sql.execSQL("PRAGMA foreign_keys = ON;")
            ensureSchema(sql)
            return sql
        } catch (t: Throwable) {
            runCatching { sql.close() }
            throw t
        }
    }

    private fun ensureSchema(sql: SQLiteDatabase) {
        sql.beginTransaction()
        try {
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS ml_schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS ml_checkpoints (
                    pipeline TEXT PRIMARY KEY,
                    processed_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    pause_reason TEXT,
                    updated_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS media_index_state (
                    file_id TEXT PRIMARY KEY,
                    etag TEXT NOT NULL,
                    face_model_ver TEXT,
                    semantic_model_ver TEXT,
                    geo_db_ver TEXT,
                    exif_lat REAL,
                    exif_lon REAL,
                    captured_ms INTEGER,
                    last_error_code TEXT,
                    skip_reason TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_media_order ON media_index_state(captured_ms DESC, file_id ASC)")
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_media_gps ON media_index_state(exif_lat, exif_lon)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS face_embeddings (
                    face_id TEXT PRIMARY KEY,
                    file_id TEXT NOT NULL,
                    bbox_x REAL NOT NULL,
                    bbox_y REAL NOT NULL,
                    bbox_w REAL NOT NULL,
                    bbox_h REAL NOT NULL,
                    score REAL NOT NULL,
                    embedding_int8 BLOB NOT NULL,
                    scale REAL NOT NULL,
                    model_ver TEXT NOT NULL,
                    cluster_id TEXT,
                    assigned_by TEXT NOT NULL,
                    is_hidden INTEGER NOT NULL DEFAULT 0,
                    cw_checked_epoch INTEGER NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_faces_file ON face_embeddings(file_id)")
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_faces_cluster ON face_embeddings(cluster_id, is_hidden)")
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_faces_unassigned ON face_embeddings(cluster_id, is_hidden, cw_checked_epoch)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS person_clusters (
                    cluster_id TEXT PRIMARY KEY,
                    display_name TEXT,
                    cover_face_id TEXT,
                    sum_fp32 BLOB NOT NULL,
                    face_count INTEGER NOT NULL DEFAULT 0,
                    photo_count INTEGER NOT NULL DEFAULT 0,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    is_hidden INTEGER NOT NULL DEFAULT 0,
                    is_merged_into TEXT,
                    mute_mode TEXT NOT NULL DEFAULT 'NONE' CHECK (mute_mode IN ('NONE','SHOW_LESS','NEVER_FEATURE')),
                    updated_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS cluster_history (
                    op_id TEXT PRIMARY KEY,
                    op_type TEXT NOT NULL CHECK (op_type IN ('MERGE','REASSIGN','SPLIT','HIDE_FACE')),
                    source_cluster_id TEXT NOT NULL,
                    target_cluster_id TEXT,
                    snapshot_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    undone INTEGER NOT NULL DEFAULT 0
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_history_active ON cluster_history(undone, created_at_ms DESC)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS semantic_embeddings (
                    file_id TEXT PRIMARY KEY,
                    model_ver TEXT NOT NULL,
                    binary_96b BLOB NOT NULL,
                    int8_768b BLOB NOT NULL,
                    scale REAL NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_sem_model_ver ON semantic_embeddings(model_ver)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS visual_echoes (
                    file_id_a TEXT NOT NULL,
                    file_id_b TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    day_gap INTEGER NOT NULL,
                    model_ver TEXT NOT NULL,
                    PRIMARY KEY (file_id_a, file_id_b)
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_echoes_sim ON visual_echoes(similarity DESC)")
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_echoes_file_b ON visual_echoes(file_id_b)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS photo_places (
                    file_id TEXT PRIMARY KEY,
                    geoname_id INTEGER NOT NULL,
                    city_name TEXT NOT NULL,
                    admin1_name TEXT,
                    country_code TEXT NOT NULL,
                    country_name TEXT NOT NULL,
                    distance_km REAL NOT NULL,
                    geo_db_ver TEXT NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_places_geoname ON photo_places(geoname_id)")
            sql.execSQL("CREATE INDEX IF NOT EXISTS idx_places_country ON photo_places(country_code, geoname_id)")
            sql.execSQL(
                """
                CREATE TABLE IF NOT EXISTS memory_mutes (
                    mute_id TEXT PRIMARY KEY,
                    mute_type TEXT NOT NULL CHECK (mute_type IN ('MEMORY_ID','DATE_RANGE')),
                    target_key TEXT NOT NULL,
                    label TEXT NOT NULL,
                    start_day TEXT,
                    end_day TEXT,
                    created_at_ms INTEGER NOT NULL
                )
                """.trimIndent(),
            )
            sql.execSQL(
                "INSERT OR IGNORE INTO ml_schema_meta(key, value) VALUES ('schema_version', ?)",
                arrayOf(SCHEMA_VERSION),
            )
            sql.setTransactionSuccessful()
        } finally {
            sql.endTransaction()
        }
    }

    private fun purgeFileDataLocked(
        sql: SQLiteDatabase,
        fileIds: List<String>,
        deleteMediaState: Boolean,
        affectedClusters: MutableSet<String>,
    ) {
        for (chunk in chunkedIds(fileIds)) {
            val placeholders = chunk.joinToString(",") { "?" }
            val args = chunk.toTypedArray()

            sql.rawQuery(
                "SELECT DISTINCT cluster_id FROM face_embeddings WHERE file_id IN ($placeholders) AND cluster_id IS NOT NULL",
                args,
            ).use { c ->
                while (c.moveToNext()) {
                    affectedClusters.add(c.getString(0))
                }
            }

            sql.delete("face_embeddings", "file_id IN ($placeholders)", args)
            sql.delete("semantic_embeddings", "file_id IN ($placeholders)", args)
            sql.delete(
                "visual_echoes",
                "file_id_a IN ($placeholders) OR file_id_b IN ($placeholders)",
                args + args,
            )
            sql.delete("photo_places", "file_id IN ($placeholders)", args)
            if (deleteMediaState) {
                sql.delete("media_index_state", "file_id IN ($placeholders)", args)
            }
        }
    }

    private fun recomputeClustersLocked(
        sql: SQLiteDatabase,
        clusterIds: Set<String>,
        nowMs: Long,
    ) {
        for (clusterId in clusterIds) {
            val currentCover: String? = sql.rawQuery(
                "SELECT cover_face_id FROM person_clusters WHERE cluster_id = ?",
                arrayOf(clusterId),
            ).use { c ->
                if (!c.moveToFirst()) return@use null
                if (c.isNull(0)) null else c.getString(0)
            }

            val vectors = ArrayList<Pair<ByteArray, Float>>()
            val distinctFiles = HashSet<String>()
            var bestFaceId: String? = null
            var coverStillValid = false

            sql.rawQuery(
                """
                SELECT face_id, file_id, embedding_int8, scale
                FROM face_embeddings
                WHERE cluster_id = ? AND is_hidden = 0
                ORDER BY score DESC, face_id ASC
                """.trimIndent(),
                arrayOf(clusterId),
            ).use { c ->
                while (c.moveToNext()) {
                    val faceId = c.getString(0)
                    val fileId = c.getString(1)
                    val emb = c.getBlob(2)
                    val scale = c.getFloat(3)
                    if (bestFaceId == null) bestFaceId = faceId
                    if (faceId == currentCover) coverStillValid = true
                    distinctFiles.add(fileId)
                    vectors.add(emb to scale)
                }
            }

            val sumFp32 = recomputeClusterSumFp32(vectors)
            val newCover = if (coverStillValid) currentCover else bestFaceId
            sql.update(
                "person_clusters",
                ContentValues().apply {
                    put("sum_fp32", sumFp32)
                    put("face_count", vectors.size)
                    put("photo_count", distinctFiles.size)
                    if (newCover != null) put("cover_face_id", newCover) else putNull("cover_face_id")
                    put("updated_at_ms", nowMs)
                },
                "cluster_id = ?",
                arrayOf(clusterId),
            )
        }
    }

    private fun collectDistinctStrings(sql: SQLiteDatabase, query: String, out: MutableSet<String>) {
        sql.rawQuery(query, null).use { c ->
            while (c.moveToNext()) {
                if (!c.isNull(0)) out.add(c.getString(0))
            }
        }
    }

    private fun closeDatabaseLocked() {
        val current = database
        database = null
        if (current != null) {
            runCatching { current.close() }
        }
    }

    private fun deleteDatabaseFilesLocked() {
        val dbFile = appContext.getDatabasePath(dbName)
        for (suffix in DB_SIDE_CAR_SUFFIXES) {
            val target = File(dbFile.absolutePath + suffix)
            if (target.exists()) target.delete()
        }
    }

    private fun getOrCreateKeystoreKey(): SecretKey {
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        (ks.getKey(keyAlias, null) as? SecretKey)?.let { return it }
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE).apply {
            init(
                KeyGenParameterSpec.Builder(
                    keyAlias,
                    KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
                )
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                    .setKeySize(256)
                    .build(),
            )
        }.generateKey()
    }

    private fun generateAndPersistKey(): ByteArray {
        val rawKey = ByteArray(RAW_KEY_BYTES)
        SecureRandom().nextBytes(rawKey)
        val wrappingKey = getOrCreateKeystoreKey()
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION).apply {
            init(Cipher.ENCRYPT_MODE, wrappingKey)
        }
        val iv = cipher.iv
        require(iv.size == GCM_IV_BYTES) { "Expected $GCM_IV_BYTES-byte GCM IV, got ${iv.size}" }
        val ciphertext = cipher.doFinal(rawKey)
        val combined = ByteArray(iv.size + ciphertext.size)
        System.arraycopy(iv, 0, combined, 0, iv.size)
        System.arraycopy(ciphertext, 0, combined, iv.size, ciphertext.size)
        val encoded = Base64.encodeToString(combined, Base64.NO_WRAP)
        check(prefs.edit().putString(KEY_PREF_ENTRY, encoded).commit()) {
            "Failed to persist wrapped SQLCipher key"
        }
        return rawKey
    }

    private fun unwrapOrThrowKey(): ByteArray {
        val encoded = prefs.getString(KEY_PREF_ENTRY, null)
            ?: throw IllegalArgumentException("Missing wrapped key entry")
        val combined = Base64.decode(encoded, Base64.NO_WRAP)
        if (combined.size <= GCM_IV_BYTES) {
            throw IllegalArgumentException("Wrapped key blob too short")
        }
        val iv = combined.copyOfRange(0, GCM_IV_BYTES)
        val ciphertext = combined.copyOfRange(GCM_IV_BYTES, combined.size)
        val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        val wrappingKey = ks.getKey(keyAlias, null) as? SecretKey
            ?: throw GeneralSecurityException("Missing Keystore key for alias $keyAlias")
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION).apply {
            init(Cipher.DECRYPT_MODE, wrappingKey, GCMParameterSpec(GCM_TAG_BITS, iv))
        }
        val rawKey = cipher.doFinal(ciphertext)
        if (rawKey.size != RAW_KEY_BYTES) {
            rawKey.fill(0)
            throw GeneralSecurityException("Decrypted SQLCipher key has invalid length ${rawKey.size}")
        }
        return rawKey
    }

    private fun deleteKeystoreAliasQuietly() {
        runCatching {
            val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            if (ks.containsAlias(keyAlias)) {
                ks.deleteEntry(keyAlias)
            }
        }
    }

    companion object {
        const val DEFAULT_KEY_ALIAS = "photomaniak_ml_db_key"
        const val DEFAULT_DB_NAME = "ml_index.db"
        const val DEFAULT_PREFS_NAME = "ml_keys"
        const val KEY_PREF_ENTRY = "ml_db_key_wrapped"
        const val SCHEMA_VERSION = "1"
        const val SQLITE_BIND_CHUNK_SIZE = 900
        const val MAX_CORRUPT_RETRIES = 3
        const val FACE_EMBEDDING_DIM = 128
        const val RAW_KEY_BYTES = 32

        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val AES_GCM_TRANSFORMATION = "AES/GCM/NoPadding"
        private const val GCM_IV_BYTES = 12
        private const val GCM_TAG_BITS = 128
        private val DB_SIDE_CAR_SUFFIXES = listOf("", "-wal", "-shm", "-journal")
        private val RAW_HEX_KEY_REGEX = Regex("^x'[0-9a-f]{64}'$")
        private val HEX_CHARS = "0123456789abcdef".toCharArray()

        @Volatile
        private var sqlCipherLoaded: Boolean = false

        fun ensureSqlCipherLoaded() {
            if (!sqlCipherLoaded) {
                synchronized(this) {
                    if (!sqlCipherLoaded) {
                        System.loadLibrary("sqlcipher")
                        sqlCipherLoaded = true
                    }
                }
            }
        }

        fun formatRawHexKey(bytes: ByteArray): String {
            require(bytes.size == RAW_KEY_BYTES) {
                "SQLCipher raw key must be $RAW_KEY_BYTES bytes, got ${bytes.size}"
            }
            val chars = CharArray(bytes.size * 2 + 3)
            chars[0] = 'x'
            chars[1] = '\''
            var out = 2
            for (b in bytes) {
                val v = b.toInt() and 0xFF
                chars[out++] = HEX_CHARS[v ushr 4]
                chars[out++] = HEX_CHARS[v and 0x0F]
            }
            chars[out] = '\''
            return String(chars)
        }

        fun isValidRawHexKey(value: String): Boolean = RAW_HEX_KEY_REGEX.matches(value)

        fun computeOutdatedFlags(
            existingFaceVers: Collection<String>,
            existingSemVers: Collection<String>,
            existingGeoVers: Collection<String>,
            faceVer: String?,
            semVer: String?,
            geoVer: String?,
        ): OutdatedModelFlags = OutdatedModelFlags(
            face = faceVer != null && existingFaceVers.any { it != faceVer },
            semantic = semVer != null && existingSemVers.any { it != semVer },
            geo = geoVer != null && existingGeoVers.any { it != geoVer },
        )

        fun recomputeClusterSumFp32(vectors: List<Pair<ByteArray, Float>>): ByteArray {
            val sum = FloatArray(FACE_EMBEDDING_DIM)
            for ((int8, scale) in vectors) {
                require(int8.size == FACE_EMBEDDING_DIM) {
                    "Expected $FACE_EMBEDDING_DIM-byte SFace INT8 vector, got ${int8.size}"
                }
                for (i in 0 until FACE_EMBEDDING_DIM) {
                    sum[i] += int8[i].toFloat() * scale
                }
            }
            val buf = ByteBuffer.allocate(FACE_EMBEDDING_DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (v in sum) {
                buf.putFloat(v)
            }
            return buf.array()
        }

        fun chunkedIds(
            ids: Collection<String>,
            chunkSize: Int = SQLITE_BIND_CHUNK_SIZE,
        ): List<List<String>> {
            require(chunkSize in 1..SQLITE_BIND_CHUNK_SIZE) {
                "chunkSize must be in 1..$SQLITE_BIND_CHUNK_SIZE, got $chunkSize"
            }
            if (ids.isEmpty()) return emptyList()
            return ids.chunked(chunkSize)
        }

        fun nextCorruptState(currentRetryCount: Int): Pair<Int, String?> {
            val nextCount = currentRetryCount + 1
            val reason = if (nextCount >= MAX_CORRUPT_RETRIES) "CORRUPT" else null
            return nextCount to reason
        }
    }
}
