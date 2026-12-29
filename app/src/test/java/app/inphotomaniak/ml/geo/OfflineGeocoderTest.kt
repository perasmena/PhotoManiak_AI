package app.inphotomaniak.ml.geo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class OfflineGeocoderTest {

    private val fixtureCities = listOf(
        GeoCityCandidate(
            geonameId = 2198148,
            cityName = "Savusavu",
            admin1Name = "Northern",
            countryCode = "FJ",
            countryName = "Fiji",
            lat = -16.7789,
            lon = 179.3331,
        ),
        GeoCityCandidate(
            geonameId = 3133895,
            cityName = "Tromsø",
            admin1Name = "Troms",
            countryCode = "NO",
            countryName = "Norway",
            lat = 69.6492,
            lon = 18.9553,
        ),
        GeoCityCandidate(
            geonameId = 2657896,
            cityName = "Zürich",
            admin1Name = "Zurich",
            countryCode = "CH",
            countryName = "Switzerland",
            lat = 47.3769,
            lon = 8.5417,
        ),
        GeoCityCandidate(
            geonameId = 2147714,
            cityName = "Sydney",
            admin1Name = "New South Wales",
            countryCode = "AU",
            countryName = "Australia",
            lat = -33.8688,
            lon = 151.2093,
        ),
    )

    private fun resolveFromFixture(lat: Double, lon: Double, maxKm: Double = 100.0): PlaceMatch? {
        if (!GeoGridMath.isValidCoordinate(lat, lon)) return null
        val latRange = GeoGridMath.latBucketRange(lat)
        val lonRanges = GeoGridMath.lonRangesForQuery(lat, lon, maxKm)
        val candidates = fixtureCities.filter { city ->
            val bLat = GeoGridMath.latBucket(city.lat)
            val bLon = GeoGridMath.lonBucket(city.lon)
            bLat in latRange && (lonRanges.isEmpty() || lonRanges.any { bLon in it })
        }
        return GeoGridMath.nearestMatch(lat, lon, candidates, maxKm)
    }

    @Test
    fun `isValidCoordinate rejects NaN infinity out of range and null island`() {
        assertFalse(GeoGridMath.isValidCoordinate(Double.NaN, 8.5))
        assertFalse(GeoGridMath.isValidCoordinate(47.3, Double.NaN))
        assertFalse(GeoGridMath.isValidCoordinate(Double.POSITIVE_INFINITY, 8.5))
        assertFalse(GeoGridMath.isValidCoordinate(47.3, Double.NEGATIVE_INFINITY))
        assertFalse(GeoGridMath.isValidCoordinate(90.0001, 0.0))
        assertFalse(GeoGridMath.isValidCoordinate(-90.0001, 0.0))
        assertFalse(GeoGridMath.isValidCoordinate(0.0, 180.0001))
        assertFalse(GeoGridMath.isValidCoordinate(0.0, -180.0001))
        assertFalse(GeoGridMath.isValidCoordinate(0.0, 0.0))
        assertFalse(GeoGridMath.isValidCoordinate(9e-6, -9e-6))

        assertTrue(GeoGridMath.isValidCoordinate(90.0, 180.0))
        assertTrue(GeoGridMath.isValidCoordinate(-90.0, -180.0))
        assertTrue(GeoGridMath.isValidCoordinate(-16.80, -179.95))
        assertTrue(GeoGridMath.isValidCoordinate(0.001, 0.0))
    }

    @Test
    fun `lat and lon buckets clamp properly at poles and antimeridian`() {
        assertEquals(179, GeoGridMath.latBucket(90.0))
        assertEquals(-180, GeoGridMath.latBucket(-90.0))
        assertEquals(359, GeoGridMath.lonBucket(180.0))
        assertEquals(-360, GeoGridMath.lonBucket(-180.0))

        assertEquals(359, GeoGridMath.wrapLonBucket(-361))
        assertEquals(358, GeoGridMath.wrapLonBucket(-362))
        assertEquals(-360, GeoGridMath.wrapLonBucket(360))
        assertEquals(-359, GeoGridMath.wrapLonBucket(361))
    }

    @Test
    fun `antimeridian query wraps lon ranges and resolves Savusavu near 76_3 km`() {
        val ranges = GeoGridMath.lonRangesForQuery(-16.80, -179.95, 100.0)
        assertEquals("Expected 2 wrapped ranges crossing antimeridian", 2, ranges.size)
        val savusavuLonBucket = GeoGridMath.lonBucket(179.3331)
        assertTrue("Savusavu bucket $savusavuLonBucket should be in $ranges", ranges.any { savusavuLonBucket in it })

        val match = resolveFromFixture(-16.80, -179.95)
        assertNotNull(match)
        assertEquals("Savusavu", match!!.cityName)
        assertEquals("FJ", match.countryCode)
        assertEquals("Fiji", match.countryName)
        assertTrue("Expected Savusavu distance ~76.3 km, got ${match.distanceKm}", match.distanceKm in 74.0..79.0)
    }

    @Test
    fun `high latitude dynamic cos(lat) query resolves Tromso near 60 km`() {
        val ranges = GeoGridMath.lonRangesForQuery(69.65, 20.50, 100.0)
        assertEquals(1, ranges.size)
        val match = resolveFromFixture(69.65, 20.50)
        assertNotNull(match)
        assertEquals("Tromsø", match!!.cityName)
        assertEquals("NO", match.countryCode)
        assertTrue("Expected Tromsø distance ~60 km, got ${match.distanceKm}", match.distanceKm in 57.0..63.0)
    }

    @Test
    fun `pole coordinate lat 90 lon 180 omits lon predicate and handles safely`() {
        val lonRanges = GeoGridMath.lonRangesForQuery(90.0, 180.0, 100.0)
        assertTrue("Near pole should omit lon predicate (emptyList)", lonRanges.isEmpty())
        val latRange = GeoGridMath.latBucketRange(90.0)
        assertEquals(177..179, latRange)
        assertNull(resolveFromFixture(90.0, 180.0))
    }

    @Test
    fun `distance strictly greater than 100 km returns null`() {
        // ~150 km south of Zurich
        assertNull(resolveFromFixture(46.02, 8.54))
    }

    @Test
    fun `uninstalled db returns null without throwing`() {
        val db = GeoNamesDb { File("does-not-exist-${System.nanoTime()}.db") }
        val geocoder = DefaultOfflineGeocoder(db)
        assertNull(geocoder.resolve(47.3769, 8.5417))
        assertNull(db.getCityLatLon(2657896))
        db.close()

        val nullDb = GeoNamesDb { null }
        assertNull(DefaultOfflineGeocoder(nullDb).resolve(47.3769, 8.5417))
        nullDb.close()
    }
}
