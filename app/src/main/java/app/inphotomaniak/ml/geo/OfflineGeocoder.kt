package app.inphotomaniak.ml.geo

data class PlaceMatch(
    val geonameId: Int,
    val cityName: String,
    val admin1Name: String?,
    val countryCode: String,
    val countryName: String,
    val distanceKm: Double,
)

interface OfflineGeocoder {
    fun resolve(lat: Double, lon: Double): PlaceMatch?
}

class DefaultOfflineGeocoder(
    private val geoNamesDb: GeoNamesDb,
    private val maxKm: Double = GeoGridMath.DEFAULT_MAX_KM,
) : OfflineGeocoder {
    override fun resolve(lat: Double, lon: Double): PlaceMatch? {
        if (!GeoGridMath.isValidCoordinate(lat, lon)) return null
        return geoNamesDb.resolveNearest(lat, lon, maxKm)
    }
}
