package app.inphotomaniak.ml.geo

import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteException
import java.io.Closeable
import java.io.File
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

data class GeoCityCandidate(
    val geonameId: Int,
    val cityName: String,
    val admin1Name: String?,
    val countryCode: String,
    val countryName: String,
    val lat: Double,
    val lon: Double,
)

object GeoGridMath {
    const val DEFAULT_MAX_KM: Double = 100.0
    private const val EARTH_RADIUS_KM: Double = 6371.0088
    private const val KM_PER_DEGREE_LAT: Double = 111.32
    private const val KM_PER_HALF_DEGREE_EQUATOR: Double = 55.66
    private const val NULL_ISLAND_EPS: Double = 1e-5

    fun isValidCoordinate(lat: Double, lon: Double): Boolean {
        if (!lat.isFinite() || !lon.isFinite()) return false
        if (lat !in -90.0..90.0 || lon !in -180.0..180.0) return false
        if (abs(lat) < NULL_ISLAND_EPS && abs(lon) < NULL_ISLAND_EPS) return false
        return true
    }

    fun latBucket(lat: Double): Int = floor(lat * 2.0).toInt().coerceIn(-180, 179)

    fun lonBucket(lon: Double): Int = floor(lon * 2.0).toInt().coerceIn(-360, 359)

    fun wrapLonBucket(raw: Int): Int = ((raw + 360) % 720 + 720) % 720 - 360

    fun latBucketRange(lat: Double): IntRange {
        val bLat = latBucket(lat)
        return (bLat - 2).coerceAtLeast(-180)..(bLat + 2).coerceAtMost(179)
    }

    /**
     * Returns 1 or 2 wrapped longitude bucket ranges in `-360..359`, or an empty list
     * when the query spans all longitudes (e.g. near the poles), meaning omit the SQL predicate.
     */
    fun lonRangesForQuery(lat: Double, lon: Double, maxKm: Double = DEFAULT_MAX_KM): List<IntRange> {
        if (abs(lat) + maxKm / KM_PER_DEGREE_LAT >= 90.0) return emptyList()
        val cosLat = max(cos(Math.toRadians(lat)), 0.01)
        val lonSpan = ceil(maxKm / (KM_PER_HALF_DEGREE_EQUATOR * cosLat)).toInt().coerceAtMost(360)
        if (lonSpan >= 360) return emptyList()

        val bLon = lonBucket(lon)
        val rawMin = bLon - lonSpan
        val rawMax = bLon + lonSpan
        if (rawMax - rawMin >= 719) return emptyList()

        val wrappedMin = wrapLonBucket(rawMin)
        val wrappedMax = wrapLonBucket(rawMax)
        return if (wrappedMin <= wrappedMax) {
            listOf(wrappedMin..wrappedMax)
        } else {
            listOf(wrappedMin..359, -360..wrappedMax)
        }
    }

    fun haversineKm(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val dLat = Math.toRadians(lat2 - lat1)
        val dLon = Math.toRadians(lon2 - lon1)
        val rLat1 = Math.toRadians(lat1)
        val rLat2 = Math.toRadians(lat2)
        val sinDLat = sin(dLat / 2.0)
        val sinDLon = sin(dLon / 2.0)
        val a = sinDLat * sinDLat + cos(rLat1) * cos(rLat2) * sinDLon * sinDLon
        val c = 2.0 * asin(sqrt(a.coerceIn(0.0, 1.0)))
        return EARTH_RADIUS_KM * c
    }

    fun nearestMatch(
        lat: Double,
        lon: Double,
        candidates: Iterable<GeoCityCandidate>,
        maxKm: Double = DEFAULT_MAX_KM,
    ): PlaceMatch? {
        var best: PlaceMatch? = null
        for (city in candidates) {
            val dist = haversineKm(lat, lon, city.lat, city.lon)
            if (dist > maxKm) continue
            val currentBest = best
            if (currentBest == null ||
                dist < currentBest.distanceKm ||
                (dist == currentBest.distanceKm && city.geonameId < currentBest.geonameId)
            ) {
                best = PlaceMatch(
                    geonameId = city.geonameId,
                    cityName = city.cityName,
                    admin1Name = city.admin1Name,
                    countryCode = city.countryCode,
                    countryName = city.countryName,
                    distanceKm = dist,
                )
            }
        }
        return best
    }
}

class GeoNamesDb(
    private val dbFileProvider: () -> File?,
) : Closeable {

    private val lock = Any()
    private var database: SQLiteDatabase? = null
    private var openedPath: String? = null
    private var openedLastModified: Long = -1L

    fun resolveNearest(
        lat: Double,
        lon: Double,
        maxKm: Double = GeoGridMath.DEFAULT_MAX_KM,
    ): PlaceMatch? {
        if (!GeoGridMath.isValidCoordinate(lat, lon)) return null
        val latRange = GeoGridMath.latBucketRange(lat)
        val lonRanges = GeoGridMath.lonRangesForQuery(lat, lon, maxKm)

        val sql = buildString {
            append(
                """
                SELECT geoname_id, name, admin1_name, country_code, country_name, lat, lon
                FROM cities
                WHERE lat_bucket BETWEEN ? AND ?
                """.trimIndent(),
            )
            when (lonRanges.size) {
                1 -> append(" AND lon_bucket BETWEEN ? AND ?")
                2 -> append(" AND (lon_bucket BETWEEN ? AND ? OR lon_bucket BETWEEN ? AND ?)")
            }
        }
        val args = ArrayList<String>(2 + lonRanges.size * 2)
        args.add(latRange.first.toString())
        args.add(latRange.last.toString())
        for (range in lonRanges) {
            args.add(range.first.toString())
            args.add(range.last.toString())
        }

        val candidates = synchronized(lock) {
            val db = openReadOnlyOrNullLocked() ?: return null
            val list = ArrayList<GeoCityCandidate>()
            try {
                db.rawQuery(sql, args.toTypedArray()).use { c ->
                    while (c.moveToNext()) {
                        list.add(
                            GeoCityCandidate(
                                geonameId = c.getInt(0),
                                cityName = c.getString(1),
                                admin1Name = if (c.isNull(2)) null else c.getString(2),
                                countryCode = c.getString(3),
                                countryName = c.getString(4),
                                lat = c.getDouble(5),
                                lon = c.getDouble(6),
                            ),
                        )
                    }
                }
            } catch (_: SQLiteException) {
                return null
            }
            list
        }
        return GeoGridMath.nearestMatch(lat, lon, candidates, maxKm)
    }

    fun getCityLatLon(geonameId: Int): Pair<Double, Double>? = synchronized(lock) {
        val db = openReadOnlyOrNullLocked() ?: return null
        try {
            db.rawQuery(
                "SELECT lat, lon FROM cities WHERE geoname_id = ?",
                arrayOf(geonameId.toString()),
            ).use { c ->
                if (!c.moveToFirst()) return null
                c.getDouble(0) to c.getDouble(1)
            }
        } catch (_: SQLiteException) {
            null
        }
    }

    override fun close() {
        synchronized(lock) {
            closeLocked()
        }
    }

    private fun openReadOnlyOrNullLocked(): SQLiteDatabase? {
        val file = dbFileProvider()
        if (file == null || !file.isFile) {
            closeLocked()
            return null
        }
        val path = file.absolutePath
        val lastMod = file.lastModified()
        val current = database
        if (current != null && current.isOpen && openedPath == path && openedLastModified == lastMod) {
            return current
        }
        closeLocked()
        return try {
            SQLiteDatabase.openDatabase(path, null, SQLiteDatabase.OPEN_READONLY).also { opened ->
                database = opened
                openedPath = path
                openedLastModified = lastMod
            }
        } catch (_: SQLiteException) {
            null
        }
    }

    private fun closeLocked() {
        val current = database
        database = null
        openedPath = null
        openedLastModified = -1L
        if (current != null) {
            runCatching { current.close() }
        }
    }
}
