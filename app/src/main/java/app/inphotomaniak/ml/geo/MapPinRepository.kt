package app.inphotomaniak.ml.geo

import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.vector.SearchQuery
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import net.zetetic.database.sqlcipher.SQLiteDatabase

data class MapPhotoPin(
    val fileId: String,
    val lat: Double,
    val lon: Double,
)

data class PlaceSummary(
    val geonameId: Int,
    val cityName: String,
    val countryCode: String,
    val countryName: String,
    val photoCount: Int,
    val coverFileId: String,
)

interface MapPinRepository {
    suspend fun queryPins(filter: SearchQuery): List<MapPhotoPin>
    suspend fun countUnlocated(filter: SearchQuery): Int
    suspend fun listPlacesOffline(): List<PlaceSummary>
}

class DefaultMapPinRepository(
    private val mlIndexDb: EncryptedMlIndexDb,
    private val hostBridge: PhotoManiakHostBridge,
    private val semanticSearch: (suspend (SearchQuery) -> List<String>)? = null,
) : MapPinRepository {

    override suspend fun queryPins(filter: SearchQuery): List<MapPhotoPin> = withContext(Dispatchers.IO) {
        require(filter.personClusterIds.size <= MAX_PERSON_FILTERS) {
            "At most $MAX_PERSON_FILTERS person cluster filters supported"
        }
        if (filter.unlocatedOnly) return@withContext emptyList()

        val textMatchIds: Set<String>? = if (!filter.text.isNullOrBlank()) {
            val matched = semanticSearch?.invoke(filter) ?: return@withContext emptyList()
            if (matched.isEmpty()) return@withContext emptyList()
            HashSet(matched)
        } else {
            null
        }

        val archivedIds: Set<String>? = if (!filter.includeArchived) {
            HashSet(hostBridge.getArchivedFileIds())
        } else {
            null
        }

        mlIndexDb.withDb { sql ->
            val personIds = queryMatchingPersonFileIds(sql, filter.personClusterIds)
            if (personIds != null && personIds.isEmpty()) return@withDb emptyList()

            val placeIds = queryMatchingPlaceFileIds(sql, filter.countryCode, filter.geonameId)
            if (placeIds != null && placeIds.isEmpty()) return@withDb emptyList()

            val dateRange = filter.dateRangeMs
            val querySql = buildString {
                append(
                    """
                    SELECT file_id, exif_lat, exif_lon
                    FROM media_index_state
                    WHERE exif_lat IS NOT NULL AND exif_lon IS NOT NULL
                    """.trimIndent(),
                )
                if (dateRange != null) {
                    append(" AND captured_ms IS NOT NULL AND captured_ms >= ? AND captured_ms <= ?")
                }
                append(" ORDER BY (captured_ms IS NULL) ASC, captured_ms DESC, file_id ASC")
            }
            val args = if (dateRange != null) {
                arrayOf(dateRange.start.toString(), dateRange.endInclusive.toString())
            } else {
                null
            }

            val pins = ArrayList<MapPhotoPin>()
            sql.rawQuery(querySql, args).use { c ->
                while (c.moveToNext()) {
                    val fileId = c.getString(0)
                    if (archivedIds != null && fileId in archivedIds) continue
                    if (textMatchIds != null && fileId !in textMatchIds) continue
                    if (personIds != null && fileId !in personIds) continue
                    if (placeIds != null && fileId !in placeIds) continue
                    val lat = c.getDouble(1)
                    val lon = c.getDouble(2)
                    if (!GeoGridMath.isValidCoordinate(lat, lon)) continue
                    pins.add(MapPhotoPin(fileId = fileId, lat = lat, lon = lon))
                }
            }
            pins
        }
    }

    override suspend fun countUnlocated(filter: SearchQuery): Int = withContext(Dispatchers.IO) {
        require(filter.personClusterIds.size <= MAX_PERSON_FILTERS) {
            "At most $MAX_PERSON_FILTERS person cluster filters supported"
        }

        val textMatchIds: Set<String>? = if (!filter.text.isNullOrBlank()) {
            val matched = semanticSearch?.invoke(filter) ?: return@withContext 0
            if (matched.isEmpty()) return@withContext 0
            HashSet(matched)
        } else {
            null
        }

        val eligibleAssets = hostBridge.listEligibleImageAssets()
        if (eligibleAssets.isEmpty()) return@withContext 0

        val archivedIds: Set<String>? = if (!filter.includeArchived) {
            HashSet(hostBridge.getArchivedFileIds())
        } else {
            null
        }

        val (stateByFileId, personIds, placeIds) = mlIndexDb.withDb { sql ->
            val pIds = queryMatchingPersonFileIds(sql, filter.personClusterIds)
            val plIds = queryMatchingPlaceFileIds(sql, filter.countryCode, filter.geonameId)
            val states = HashMap<String, MediaCoordRow>()
            sql.rawQuery(
                "SELECT file_id, exif_lat, exif_lon, captured_ms FROM media_index_state",
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    states[c.getString(0)] = MediaCoordRow(
                        lat = if (c.isNull(1)) null else c.getDouble(1),
                        lon = if (c.isNull(2)) null else c.getDouble(2),
                        capturedMs = if (c.isNull(3)) null else c.getLong(3),
                    )
                }
            }
            Triple(states, pIds, plIds)
        }

        if (personIds != null && personIds.isEmpty()) return@withContext 0
        if (placeIds != null && placeIds.isEmpty()) return@withContext 0

        val dateRange = filter.dateRangeMs
        var unlocated = 0
        for (asset in eligibleAssets) {
            val fileId = asset.fileId
            if (archivedIds != null && fileId in archivedIds) continue
            if (textMatchIds != null && fileId !in textMatchIds) continue
            if (personIds != null && fileId !in personIds) continue
            if (placeIds != null && fileId !in placeIds) continue

            val state = stateByFileId[fileId]
            val capturedMs = state?.capturedMs ?: asset.capturedMs
            if (dateRange != null && (capturedMs == null || capturedMs !in dateRange)) continue

            val lat: Double?
            val lon: Double?
            if (state != null && (state.lat != null || state.lon != null)) {
                lat = state.lat
                lon = state.lon
            } else {
                lat = asset.exifLat
                lon = asset.exifLon
            }

            if (lat == null || lon == null || !GeoGridMath.isValidCoordinate(lat, lon)) {
                unlocated++
            }
        }
        unlocated
    }

    override suspend fun listPlacesOffline(): List<PlaceSummary> = withContext(Dispatchers.IO) {
        mlIndexDb.withDb { sql ->
            data class MutablePlaceAgg(
                val geonameId: Int,
                val cityName: String,
                val countryCode: String,
                val countryName: String,
                val coverFileId: String,
                var count: Int,
            )

            val grouped = LinkedHashMap<Int, MutablePlaceAgg>()
            sql.rawQuery(
                """
                SELECT p.geoname_id, p.city_name, p.country_code, p.country_name, p.file_id
                FROM photo_places p
                LEFT JOIN media_index_state m ON m.file_id = p.file_id
                ORDER BY p.geoname_id ASC, (m.captured_ms IS NULL) ASC, m.captured_ms DESC, p.file_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val geonameId = c.getInt(0)
                    val existing = grouped[geonameId]
                    if (existing != null) {
                        existing.count++
                    } else {
                        grouped[geonameId] = MutablePlaceAgg(
                            geonameId = geonameId,
                            cityName = c.getString(1),
                            countryCode = c.getString(2),
                            countryName = c.getString(3),
                            coverFileId = c.getString(4),
                            count = 1,
                        )
                    }
                }
            }
            grouped.values
                .map {
                    PlaceSummary(
                        geonameId = it.geonameId,
                        cityName = it.cityName,
                        countryCode = it.countryCode,
                        countryName = it.countryName,
                        photoCount = it.count,
                        coverFileId = it.coverFileId,
                    )
                }
                .sortedWith(
                    compareByDescending<PlaceSummary> { it.photoCount }
                        .thenBy { it.cityName }
                        .thenBy { it.geonameId },
                )
        }
    }

    private fun queryMatchingPersonFileIds(
        sql: SQLiteDatabase,
        personClusterIds: Set<String>,
    ): Set<String>? {
        if (personClusterIds.isEmpty()) return null
        val ids = personClusterIds.toList()
        val placeholders = ids.joinToString(",") { "?" }
        val result = HashSet<String>()
        sql.rawQuery(
            """
            SELECT file_id
            FROM face_embeddings
            WHERE is_hidden = 0 AND cluster_id IN ($placeholders)
            GROUP BY file_id
            HAVING COUNT(DISTINCT cluster_id) = ${ids.size}
            """.trimIndent(),
            ids.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) {
                result.add(c.getString(0))
            }
        }
        return result
    }

    private fun queryMatchingPlaceFileIds(
        sql: SQLiteDatabase,
        countryCode: String?,
        geonameId: Int?,
    ): Set<String>? {
        if (countryCode == null && geonameId == null) return null
        val clauses = ArrayList<String>(2)
        val args = ArrayList<String>(2)
        if (countryCode != null) {
            clauses.add("country_code = ?")
            args.add(countryCode)
        }
        if (geonameId != null) {
            clauses.add("geoname_id = ?")
            args.add(geonameId.toString())
        }
        val result = HashSet<String>()
        sql.rawQuery(
            "SELECT file_id FROM photo_places WHERE ${clauses.joinToString(" AND ")}",
            args.toTypedArray(),
        ).use { c ->
            while (c.moveToNext()) {
                result.add(c.getString(0))
            }
        }
        return result
    }

    private data class MediaCoordRow(
        val lat: Double?,
        val lon: Double?,
        val capturedMs: Long?,
    )

    companion object {
        private const val MAX_PERSON_FILTERS = 10
    }
}
