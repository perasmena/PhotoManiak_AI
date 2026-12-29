package app.inphotomaniak.ml.memories

import android.content.ContentValues
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.MutedItem
import app.inphotomaniak.ml.host.PersonMuteMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import net.zetetic.database.sqlcipher.SQLiteDatabase
import java.time.LocalDate

interface MemoryMuteRepository {
    suspend fun hideMemory(memoryId: String, label: String)
    suspend fun muteDateRange(startDayIso: String, endDayIso: String, label: String)
    suspend fun setPersonMuteMode(clusterId: String, mode: PersonMuteMode)
    suspend fun listMutes(): List<MutedItem>
    suspend fun unmuteMemoryOrDate(muteId: String)
    suspend fun unmutePerson(clusterId: String)
}

class DefaultMemoryMuteRepository(
    private val mlIndexDb: EncryptedMlIndexDb,
) : MemoryMuteRepository {

    override suspend fun hideMemory(memoryId: String, label: String) {
        require(memoryId.isNotBlank()) { "memoryId must not be blank" }
        val normalizedLabel = label.ifBlank { memoryId }
        val nowMs = System.currentTimeMillis()
        val muteId = "mem:$memoryId"
        withContext(Dispatchers.IO) {
            mlIndexDb.withDb { sql ->
                sql.insertWithOnConflict(
                    "memory_mutes",
                    null,
                    ContentValues().apply {
                        put("mute_id", muteId)
                        put("mute_type", MUTE_TYPE_MEMORY_ID)
                        put("target_key", memoryId)
                        put("label", normalizedLabel)
                        putNull("start_day")
                        putNull("end_day")
                        put("created_at_ms", nowMs)
                    },
                    SQLiteDatabase.CONFLICT_REPLACE,
                )
            }
        }
    }

    override suspend fun muteDateRange(startDayIso: String, endDayIso: String, label: String) {
        val start = LocalDate.parse(startDayIso)
        val end = LocalDate.parse(endDayIso)
        require(!end.isBefore(start)) { "endDayIso ($endDayIso) must not be before startDayIso ($startDayIso)" }
        val normalizedStart = start.toString()
        val normalizedEnd = end.toString()
        val normalizedLabel = label.ifBlank { "$normalizedStart – $normalizedEnd" }
        val nowMs = System.currentTimeMillis()
        val muteId = "date:$normalizedStart:$normalizedEnd"
        withContext(Dispatchers.IO) {
            mlIndexDb.withDb { sql ->
                sql.insertWithOnConflict(
                    "memory_mutes",
                    null,
                    ContentValues().apply {
                        put("mute_id", muteId)
                        put("mute_type", MUTE_TYPE_DATE_RANGE)
                        put("target_key", "$normalizedStart..$normalizedEnd")
                        put("label", normalizedLabel)
                        put("start_day", normalizedStart)
                        put("end_day", normalizedEnd)
                        put("created_at_ms", nowMs)
                    },
                    SQLiteDatabase.CONFLICT_REPLACE,
                )
            }
        }
    }

    override suspend fun setPersonMuteMode(clusterId: String, mode: PersonMuteMode) {
        require(clusterId.isNotBlank()) { "clusterId must not be blank" }
        val nowMs = System.currentTimeMillis()
        withContext(Dispatchers.IO) {
            mlIndexDb.withDb { sql ->
                sql.update(
                    "person_clusters",
                    ContentValues().apply {
                        put("mute_mode", mode.name)
                        put("updated_at_ms", nowMs)
                    },
                    "cluster_id = ?",
                    arrayOf(clusterId),
                )
            }
        }
    }

    override suspend fun listMutes(): List<MutedItem> = withContext(Dispatchers.IO) {
        mlIndexDb.withDb { sql ->
            val items = ArrayList<MutedItem>()
            sql.rawQuery(
                """
                SELECT cluster_id, display_name, mute_mode
                FROM person_clusters
                WHERE mute_mode != 'NONE' AND is_merged_into IS NULL
                ORDER BY updated_at_ms DESC, cluster_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val clusterId = c.getString(0)
                    val displayName = if (c.isNull(1)) null else c.getString(1)
                    val modeRaw = c.getString(2)
                    val mode = PersonMuteMode.entries.firstOrNull { it.name == modeRaw } ?: continue
                    items.add(
                        MutedItem(
                            id = clusterId,
                            kind = MUTE_KIND_PERSON,
                            label = displayName?.takeIf { it.isNotBlank() } ?: "Person",
                            personMuteMode = mode,
                        ),
                    )
                }
            }
            sql.rawQuery(
                """
                SELECT mute_id, mute_type, label
                FROM memory_mutes
                ORDER BY created_at_ms DESC, mute_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    items.add(
                        MutedItem(
                            id = c.getString(0),
                            kind = c.getString(1),
                            label = c.getString(2),
                            personMuteMode = null,
                        ),
                    )
                }
            }
            items
        }
    }

    override suspend fun unmuteMemoryOrDate(muteId: String) {
        if (muteId.isBlank()) return
        withContext(Dispatchers.IO) {
            mlIndexDb.withDb { sql ->
                sql.delete("memory_mutes", "mute_id = ?", arrayOf(muteId))
            }
        }
    }

    override suspend fun unmutePerson(clusterId: String) {
        if (clusterId.isBlank()) return
        val nowMs = System.currentTimeMillis()
        withContext(Dispatchers.IO) {
            mlIndexDb.withDb { sql ->
                sql.update(
                    "person_clusters",
                    ContentValues().apply {
                        put("mute_mode", PersonMuteMode.NONE.name)
                        put("updated_at_ms", nowMs)
                    },
                    "cluster_id = ?",
                    arrayOf(clusterId),
                )
            }
        }
    }

    companion object {
        const val MUTE_TYPE_MEMORY_ID = "MEMORY_ID"
        const val MUTE_TYPE_DATE_RANGE = "DATE_RANGE"
        const val MUTE_KIND_PERSON = "PERSON"
    }
}
