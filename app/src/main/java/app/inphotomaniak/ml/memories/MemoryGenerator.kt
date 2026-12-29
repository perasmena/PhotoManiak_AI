package app.inphotomaniak.ml.memories

import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.geo.GeoGridMath
import app.inphotomaniak.ml.geo.GeoNamesDb
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.prefs.MlPreferences
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

sealed interface MemoryCard {
    val memoryId: String
    val title: String
    val subtitle: String
    val coverFileId: String
    val fileIds: List<String>

    data class OnThisDay(
        override val memoryId: String,
        override val title: String,
        override val subtitle: String,
        override val coverFileId: String,
        override val fileIds: List<String>,
        val yearsAgo: Int,
    ) : MemoryCard

    data class Trip(
        override val memoryId: String,
        override val title: String,
        override val subtitle: String,
        override val coverFileId: String,
        override val fileIds: List<String>,
        val geonameId: Int,
        val cityName: String,
        val countryCode: String,
    ) : MemoryCard

    data class CoPresenceArc(
        override val memoryId: String,
        override val title: String,
        override val subtitle: String,
        override val coverFileId: String,
        override val fileIds: List<String>,
        val clusterIds: List<String>,
    ) : MemoryCard

    data class VisualEcho(
        override val memoryId: String,
        override val title: String,
        override val subtitle: String,
        override val coverFileId: String,
        override val fileIds: List<String>,
        val similarity: Float,
        val dayGap: Int,
    ) : MemoryCard

    data class PhenologyOrFirst(
        override val memoryId: String,
        override val title: String,
        override val subtitle: String,
        override val coverFileId: String,
        override val fileIds: List<String>,
        val kind: String,
    ) : MemoryCard
}

interface MemoryGenerator {
    suspend fun buildDiscoverFeed(
        todayLocalDate: LocalDate,
        archivedFileIds: Set<String>,
    ): List<MemoryCard>
}

enum class MemorySeason {
    WINTER,
    SPRING,
    SUMMER,
    AUTUMN,
}

data class MemoryPhotoRow(
    val fileId: String,
    val capturedMs: Long?,
    val exifLat: Double?,
    val exifLon: Double?,
    val geonameId: Int?,
    val cityName: String?,
    val countryCode: String?,
    val countryName: String?,
    val clusterIds: List<String>,
)

data class MemoryClusterRow(
    val clusterId: String,
    val displayName: String?,
    val isHidden: Boolean,
    val isMerged: Boolean,
    val muteMode: PersonMuteMode,
    val photoCount: Int,
)

data class MemoryEchoRow(
    val fileIdA: String,
    val fileIdB: String,
    val similarity: Float,
    val dayGap: Int,
    val modelVer: String,
)

data class MemoryDateRangeMute(
    val startDay: LocalDate,
    val endDay: LocalDate,
)

data class MemoryMuteSnapshot(
    val hiddenMemoryIds: Set<String> = emptySet(),
    val mutedDateRanges: List<MemoryDateRangeMute> = emptyList(),
)

object MemoryRulesEngine {
    const val MAX_TOTAL_CARDS = 12
    const val MAX_PER_SUBTYPE = 3
    const val MIN_ON_THIS_DAY_PHOTOS = 2
    const val MIN_TRIP_PHOTOS = 5
    const val MAX_TRIP_GAP_DAYS = 2L
    const val HOME_RADIUS_KM = 50.0
    const val HOME_MIN_SHARE_PERCENT = 30
    const val HOME_FALLBACK_MIN_PHOTOS = 10
    const val MIN_COPRESENCE_PHOTOS = 5
    const val MIN_COPRESENCE_SPAN_DAYS = 180L
    const val MAX_COPRESENCE_CLUSTERS_PER_PHOTO = 4
    const val MIN_ECHO_SIMILARITY = 0.86f
    const val MIN_ECHO_DAY_GAP = 30
    const val MIN_FOUR_SEASONS = 3
    const val MIN_FIRST_COUNTRY_PHOTOS = 3
    const val MAX_COUNTRY_VISIT_GAP_DAYS = 7L
    const val KIND_FOUR_SEASONS = "FOUR_SEASONS"
    const val KIND_FIRST_COUNTRY_VISIT = "FIRST_COUNTRY_VISIT"

    private val MONTH_YEAR_FORMATTER: DateTimeFormatter =
        DateTimeFormatter.ofPattern("MMM yyyy", Locale.ENGLISH)

    private val GEO_PHOTO_COMPARATOR = Comparator<IndexedPhoto> { a, b ->
        var c = a.epochDay.compareTo(b.epochDay)
        if (c == 0) {
            c = a.capturedMs.compareTo(b.capturedMs)
            if (c == 0) c = a.row.fileId.compareTo(b.row.fileId)
        }
        c
    }

    private val NEWEST_FIRST_COMPARATOR = Comparator<IndexedPhoto> { a, b ->
        val c = b.capturedMs.compareTo(a.capturedMs)
        if (c != 0) c else a.row.fileId.compareTo(b.row.fileId)
    }

    private const val DAY_CACHE_MASK = 4095

    private class IndexedPhoto(
        val row: MemoryPhotoRow,
        val capturedMs: Long,
        val epochDay: Long,
        val year: Int,
        val month: Int,
        val day: Int,
        val namedTop4Idx: Long, // packed up to 4 sorted 1-based cluster indices (16 bits each), 0L if < 2
        val namedTop4Count: Int,
    )

    private class RankedCard(
        val card: MemoryCard,
        val coverCapturedMs: Long,
    )

    private class ArcAcc(
        val packedKey: Long,
        val count: Int,
        val photoIndices: ArrayList<Int> = ArrayList(),
        var minEpochDay: Long = Long.MAX_VALUE,
        var maxEpochDay: Long = Long.MIN_VALUE,
        var coverCapturedMs: Long = Long.MIN_VALUE,
        var coverFileId: String = "",
    )

    fun seasonFor(month: Int, lat: Double): MemorySeason {
        val base = when (month) {
            12, 1, 2 -> MemorySeason.WINTER
            3, 4, 5 -> MemorySeason.SPRING
            6, 7, 8 -> MemorySeason.SUMMER
            else -> MemorySeason.AUTUMN
        }
        return if (lat < 0.0) {
            when (base) {
                MemorySeason.WINTER -> MemorySeason.SUMMER
                MemorySeason.SPRING -> MemorySeason.AUTUMN
                MemorySeason.SUMMER -> MemorySeason.WINTER
                MemorySeason.AUTUMN -> MemorySeason.SPRING
            }
        } else {
            base
        }
    }

    fun buildDiscoverFeed(
        photos: List<MemoryPhotoRow>,
        clusters: Map<String, MemoryClusterRow>,
        echoes: List<MemoryEchoRow>,
        activeSemanticModelVer: String?,
        mutes: MemoryMuteSnapshot,
        todayLocalDate: LocalDate,
        archivedFileIds: Set<String>,
        zoneId: ZoneId,
        cityLatLonProvider: (Int) -> Pair<Double, Double>?,
        memoriesEnabled: Boolean = true,
    ): List<MemoryCard> {
        if (!memoriesEnabled || photos.isEmpty()) return emptyList()

        val neverFeatureIds = HashSet<String>()
        val showLessIds = HashSet<String>()
        val namedClusterIdList = ArrayList<String>()
        for (cluster in clusters.values) {
            if (cluster.muteMode == PersonMuteMode.NEVER_FEATURE) {
                neverFeatureIds.add(cluster.clusterId)
            } else if (!cluster.isHidden && !cluster.isMerged) {
                if (cluster.muteMode == PersonMuteMode.SHOW_LESS) {
                    showLessIds.add(cluster.clusterId)
                }
                if (!cluster.displayName.isNullOrBlank()) {
                    namedClusterIdList.add(cluster.clusterId)
                }
            }
        }
        namedClusterIdList.sort()
        val namedIdxById = HashMap<String, Int>(namedClusterIdList.size * 2)
        val namedCount = namedClusterIdList.size
        val namedIdByIdx = Array<String>(namedCount + 1) { "" }
        val namedPhotoCountByIdx = IntArray(namedCount + 1)
        for (i in 0 until namedCount) {
            val id = namedClusterIdList[i]
            val idx = i + 1
            namedIdxById[id] = idx
            namedIdByIdx[idx] = id
            namedPhotoCountByIdx[idx] = clusters[id]?.photoCount ?: 0
        }

        val mutedStarts = LongArray(mutes.mutedDateRanges.size)
        val mutedEnds = LongArray(mutes.mutedDateRanges.size)
        for (i in mutes.mutedDateRanges.indices) {
            mutedStarts[i] = mutes.mutedDateRanges[i].startDay.toEpochDay()
            mutedEnds[i] = mutes.mutedDateRanges[i].endDay.toEpochDay()
        }

        // Fast-path: only track echo-eligible photos that actually appear in candidate echoes
        val neededEchoIds = if (activeSemanticModelVer != null && echoes.isNotEmpty()) {
            val set = HashSet<String>(echoes.size * 2)
            for (e in echoes) {
                if (e.modelVer == activeSemanticModelVer &&
                    e.similarity >= MIN_ECHO_SIMILARITY &&
                    e.dayGap >= MIN_ECHO_DAY_GAP &&
                    e.fileIdA != e.fileIdB
                ) {
                    set.add(e.fileIdA)
                    set.add(e.fileIdB)
                }
            }
            set
        } else {
            emptySet()
        }
        val soloShowLessByFileId = if (showLessIds.isNotEmpty()) HashMap<String, String>() else emptyMap<String, String>()
        val eligibleEchoPhotoMs = if (neededEchoIds.isNotEmpty()) HashMap<String, Long>(neededEchoIds.size * 2) else emptyMap<String, Long>()
        val datedPhotos = ArrayList<IndexedPhoto>(photos.size)
        val countryCodeByGeoname = HashMap<Int, String>()
        val cityNameByGeoname = HashMap<Int, String>()

        // Direct-mapped primitive epochDay -> packed (year, month, day) cache
        val dayCacheKeys = LongArray(DAY_CACHE_MASK + 1) { Long.MIN_VALUE }
        val dayCacheVals = IntArray(DAY_CACHE_MASK + 1)
        val fixedOffset = if (zoneId.rules.isFixedOffset) zoneId.rules.getOffset(Instant.EPOCH) else null
        val fixedOffsetSec = fixedOffset?.totalSeconds?.toLong() ?: 0L
        val hasMutedRanges = mutedStarts.isNotEmpty()
        val hasNeverFeature = neverFeatureIds.isNotEmpty()
        val hasShowLess = showLessIds.isNotEmpty()
        val hasArchived = archivedFileIds.isNotEmpty()
        val usePackedCoPresence = namedCount <= 65_535
        val tmpNamed = IntArray(32)

        for (photo in photos) {
            if (hasArchived && photo.fileId in archivedFileIds) continue

            val rawClusters = photo.clusterIds
            if (hasNeverFeature && rawClusters.isNotEmpty()) {
                var droppedByNever = false
                for (i in rawClusters.indices) {
                    if (rawClusters[i] in neverFeatureIds) {
                        droppedByNever = true
                        break
                    }
                }
                if (droppedByNever) continue
            }

            val capturedMs = photo.capturedMs
            var year = 0
            var month = 0
            var day = 0
            var epochDay = 0L
            if (capturedMs != null) {
                if (fixedOffset != null) {
                    val localSec = Math.floorDiv(capturedMs, 1000L) + fixedOffsetSec
                    epochDay = Math.floorDiv(localSec, 86_400L)
                    val slot = ((epochDay * 2654435761L) ushr 20).toInt() and DAY_CACHE_MASK
                    if (dayCacheKeys[slot] == epochDay) {
                        val packed = dayCacheVals[slot]
                        year = packed ushr 9
                        month = (packed ushr 5) and 0xF
                        day = packed and 0x1F
                    } else {
                        val d = LocalDate.ofEpochDay(epochDay)
                        year = d.year
                        month = d.monthValue
                        day = d.dayOfMonth
                        dayCacheKeys[slot] = epochDay
                        dayCacheVals[slot] = (year shl 9) or (month shl 5) or day
                    }
                } else {
                    val d = Instant.ofEpochMilli(capturedMs).atZone(zoneId).toLocalDate()
                    epochDay = d.toEpochDay()
                    year = d.year
                    month = d.monthValue
                    day = d.dayOfMonth
                }

                if (hasMutedRanges) {
                    var dateMuted = false
                    for (i in mutedStarts.indices) {
                        if (epochDay >= mutedStarts[i] && epochDay <= mutedEnds[i]) {
                            dateMuted = true
                            break
                        }
                    }
                    if (dateMuted) continue
                }
            }

            // Compute solo SHOW_LESS and top-4 named visible clusters without allocating per-photo lists
            var packedTop4 = 0L
            var top4Count = 0
            if (rawClusters.isNotEmpty()) {
                val rcSize = rawClusters.size
                if (rcSize == 1) {
                    if (hasShowLess) {
                        val id = rawClusters[0]
                        if (id in showLessIds) {
                            (soloShowLessByFileId as HashMap<String, String>)[photo.fileId] = id
                        }
                    }
                } else {
                    var visibleCount = 0
                    var singleVisibleId: String? = null
                    var nNamed = 0
                    var namedBuf = tmpNamed
                    for (i in 0 until rcSize) {
                        val id = rawClusters[i]
                        val c = clusters[id] ?: continue
                        if (c.isHidden || c.isMerged) continue
                        var dup = false
                        val nIdx = namedIdxById[id] ?: 0
                        if (nIdx != 0) {
                            for (j in 0 until nNamed) {
                                if (namedBuf[j] == nIdx) {
                                    dup = true
                                    break
                                }
                            }
                            if (!dup) {
                                if (nNamed == namedBuf.size) namedBuf = namedBuf.copyOf(namedBuf.size * 2)
                                namedBuf[nNamed++] = nIdx
                            }
                        } else if (visibleCount == 0 || singleVisibleId != id) {
                            // unnamed visible cluster
                            if (singleVisibleId != id) visibleCount++
                            singleVisibleId = id
                        }
                    }
                    val totalVisible = visibleCount + nNamed
                    if (totalVisible == 1 && hasShowLess) {
                        val soloId = if (nNamed == 1) namedIdByIdx[namedBuf[0]] else singleVisibleId
                        if (soloId != null && soloId in showLessIds) {
                            (soloShowLessByFileId as HashMap<String, String>)[photo.fileId] = soloId
                        }
                    }
                    if (capturedMs != null && nNamed >= 2 && usePackedCoPresence) {
                        if (nNamed > MAX_COPRESENCE_CLUSTERS_PER_PHOTO) {
                            // Partial selection sort for top 4 by (photoCount DESC, idx ASC)
                            for (i in 0 until MAX_COPRESENCE_CLUSTERS_PER_PHOTO) {
                                var best = i
                                var bestCount = namedPhotoCountByIdx[namedBuf[i]]
                                for (j in i + 1 until nNamed) {
                                    val idxJ = namedBuf[j]
                                    val cntJ = namedPhotoCountByIdx[idxJ]
                                    if (cntJ > bestCount || (cntJ == bestCount && idxJ < namedBuf[best])) {
                                        best = j
                                        bestCount = cntJ
                                    }
                                }
                                if (best != i) {
                                    val tmp = namedBuf[i]
                                    namedBuf[i] = namedBuf[best]
                                    namedBuf[best] = tmp
                                }
                            }
                            nNamed = MAX_COPRESENCE_CLUSTERS_PER_PHOTO
                        }
                        // Insertion sort the 2..4 selected indices ascending (canonical clusterId order)
                        for (i in 1 until nNamed) {
                            val key = namedBuf[i]
                            var j = i - 1
                            while (j >= 0 && namedBuf[j] > key) {
                                namedBuf[j + 1] = namedBuf[j]
                                j--
                            }
                            namedBuf[j + 1] = key
                        }
                        top4Count = nNamed
                        packedTop4 = (namedBuf[0].toLong() shl 48) or (namedBuf[1].toLong() shl 32)
                        if (nNamed >= 3) packedTop4 = packedTop4 or (namedBuf[2].toLong() shl 16)
                        if (nNamed == 4) packedTop4 = packedTop4 or namedBuf[3].toLong()
                    }
                }
            }

            if (neededEchoIds.isNotEmpty() && photo.fileId in neededEchoIds) {
                (eligibleEchoPhotoMs as HashMap<String, Long>)[photo.fileId] = capturedMs ?: Long.MIN_VALUE
            }

            if (capturedMs != null) {
                val geoId = photo.geonameId
                if (geoId != null && !photo.countryCode.isNullOrBlank() && !countryCodeByGeoname.containsKey(geoId)) {
                    countryCodeByGeoname[geoId] = photo.countryCode
                }
                if (geoId != null && !photo.cityName.isNullOrBlank() && !cityNameByGeoname.containsKey(geoId)) {
                    cityNameByGeoname[geoId] = photo.cityName
                }
                datedPhotos.add(
                    IndexedPhoto(
                        row = photo,
                        capturedMs = capturedMs,
                        epochDay = epochDay,
                        year = year,
                        month = month,
                        day = day,
                        namedTop4Idx = packedTop4,
                        namedTop4Count = top4Count,
                    ),
                )
            }
        }

        // Home City detection across eligible dated geocoded photos
        val cityCounts = HashMap<Int, Int>()
        var totalGeoPhotos = 0
        for (p in datedPhotos) {
            val geoId = p.row.geonameId ?: continue
            if (p.row.cityName.isNullOrBlank() || p.row.countryCode.isNullOrBlank()) continue
            cityCounts[geoId] = (cityCounts[geoId] ?: 0) + 1
            totalGeoPhotos++
        }
        var modalGeoId: Int? = null
        var modalCount = 0
        for ((geoId, count) in cityCounts) {
            if (count > modalCount || (count == modalCount && (modalGeoId == null || geoId < modalGeoId))) {
                modalGeoId = geoId
                modalCount = count
            }
        }
        val homeGeonameId: Int? = when {
            modalGeoId == null || totalGeoPhotos == 0 -> null
            modalCount * 100 >= totalGeoPhotos * HOME_MIN_SHARE_PERCENT -> modalGeoId
            modalCount >= HOME_FALLBACK_MIN_PHOTOS -> modalGeoId
            else -> null
        }
        val cityLatLonCache = HashMap<Int, Pair<Double, Double>?>()
        fun getCityLatLonCached(geoId: Int): Pair<Double, Double>? {
            if (cityLatLonCache.containsKey(geoId)) return cityLatLonCache[geoId]
            return cityLatLonProvider(geoId).also { cityLatLonCache[geoId] = it }
        }
        val homeLatLon = homeGeonameId?.let(::getCityLatLonCached)
        val homeCountryCode = homeGeonameId?.let { countryCodeByGeoname[it] }

        fun isSuppressedByShowLess(fileIds: List<String>): Boolean {
            if (showLessIds.isEmpty() || soloShowLessByFileId.isEmpty() || fileIds.isEmpty()) return false
            val total = fileIds.size
            val counts = HashMap<String, Int>()
            for (fileId in fileIds) {
                val soloCluster = soloShowLessByFileId[fileId] ?: continue
                val next = (counts[soloCluster] ?: 0) + 1
                if (next * 5 >= total * 4) return true
                counts[soloCluster] = next
            }
            return false
        }

        // 1. OnThisDay
        val otdCards = buildOnThisDayCards(
            datedPhotos = datedPhotos,
            today = todayLocalDate,
            hiddenMemoryIds = mutes.hiddenMemoryIds,
            isSuppressedByShowLess = ::isSuppressedByShowLess,
        )

        // 2. Trip
        val geoPhotos = ArrayList<IndexedPhoto>(datedPhotos.size)
        for (p in datedPhotos) {
            if (p.row.geonameId != null && !p.row.cityName.isNullOrBlank() && !p.row.countryCode.isNullOrBlank()) {
                geoPhotos.add(p)
            }
        }
        geoPhotos.sortWith(GEO_PHOTO_COMPARATOR)

        val tripCards = buildTripCards(
            geoPhotos = geoPhotos,
            homeGeonameId = homeGeonameId,
            homeLatLon = homeLatLon,
            hiddenMemoryIds = mutes.hiddenMemoryIds,
            isSuppressedByShowLess = ::isSuppressedByShowLess,
        )

        // 3. CoPresenceArc (strictly O(P))
        val coPresenceCards = buildCoPresenceCards(
            datedPhotos = datedPhotos,
            clusters = clusters,
            namedIdByIdx = namedIdByIdx,
            hiddenMemoryIds = mutes.hiddenMemoryIds,
        )

        // 4. VisualEcho
        val echoCards = buildVisualEchoCards(
            echoes = echoes,
            activeSemanticModelVer = activeSemanticModelVer,
            eligibleEchoPhotoMs = eligibleEchoPhotoMs,
            hiddenMemoryIds = mutes.hiddenMemoryIds,
            isSuppressedByShowLess = ::isSuppressedByShowLess,
        )

        // 5. PhenologyOrFirst
        val phenologyCards = buildPhenologyAndFirstCards(
            geoPhotos = geoPhotos,
            cityNameByGeoname = cityNameByGeoname,
            homeCountryCode = homeCountryCode,
            getCityLatLon = ::getCityLatLonCached,
            hiddenMemoryIds = mutes.hiddenMemoryIds,
            showLessIds = showLessIds,
            soloShowLessByFileId = soloShowLessByFileId,
            isSuppressedByShowLess = ::isSuppressedByShowLess,
        )

        return interleaveAndCap(
            listOf(otdCards, tripCards, coPresenceCards, echoCards, phenologyCards),
        )
    }

    private fun buildOnThisDayCards(
        datedPhotos: List<IndexedPhoto>,
        today: LocalDate,
        hiddenMemoryIds: Set<String>,
        isSuppressedByShowLess: (List<String>) -> Boolean,
    ): List<RankedCard> {
        val includeLeapDayOnFeb28 = !today.isLeapYear && today.monthValue == 2 && today.dayOfMonth == 28
        val todayMmDd = String.format(Locale.ROOT, "%02d-%02d", today.monthValue, today.dayOfMonth)
        val byYear = HashMap<Int, ArrayList<IndexedPhoto>>()

        for (p in datedPhotos) {
            if (p.year >= today.year) continue
            val matches = if (includeLeapDayOnFeb28) {
                p.month == 2 && (p.day == 28 || p.day == 29)
            } else {
                p.month == today.monthValue && p.day == today.dayOfMonth
            }
            if (!matches) continue
            byYear.getOrPut(p.year) { ArrayList() }.add(p)
        }

        val out = ArrayList<RankedCard>()
        for ((year, group) in byYear) {
            if (group.size < MIN_ON_THIS_DAY_PHOTOS) continue
            val memoryId = "otd:$todayMmDd:$year"
            if (memoryId in hiddenMemoryIds) continue
            val (cover, fileIds) = sortNewestFirst(group)
            if (isSuppressedByShowLess(fileIds)) continue
            val yearsAgo = today.year - year
            out.add(
                RankedCard(
                    card = MemoryCard.OnThisDay(
                        memoryId = memoryId,
                        title = "$yearsAgo years ago today",
                        subtitle = "${fileIds.size} photos",
                        coverFileId = cover.row.fileId,
                        fileIds = fileIds,
                        yearsAgo = yearsAgo,
                    ),
                    coverCapturedMs = cover.capturedMs,
                ),
            )
        }
        return out
    }

    private fun buildTripCards(
        geoPhotos: List<IndexedPhoto>,
        homeGeonameId: Int?,
        homeLatLon: Pair<Double, Double>?,
        hiddenMemoryIds: Set<String>,
        isSuppressedByShowLess: (List<String>) -> Boolean,
    ): List<RankedCard> {
        if (geoPhotos.isEmpty()) return emptyList()
        val out = ArrayList<RankedCard>()

        var run = ArrayList<IndexedPhoto>()
        var runGeoId = -1

        fun flushRun() {
            if (run.size < MIN_TRIP_PHOTOS) {
                run.clear()
                return
            }
            val startEpochDay = run.first().epochDay
            val endEpochDay = run.last().epochDay
            if (endEpochDay - startEpochDay < 1L) {
                run.clear()
                return
            }
            val first = run.first()
            val memoryId = "trip:$runGeoId:$startEpochDay"
            if (memoryId !in hiddenMemoryIds) {
                val (cover, fileIds) = sortNewestFirst(run)
                if (!isSuppressedByShowLess(fileIds)) {
                    val monthYear = LocalDate.ofEpochDay(startEpochDay).format(MONTH_YEAR_FORMATTER)
                    val cityName = first.row.cityName!!
                    val countryCode = first.row.countryCode!!
                    out.add(
                        RankedCard(
                            card = MemoryCard.Trip(
                                memoryId = memoryId,
                                title = "Trip to $cityName",
                                subtitle = "$monthYear • ${fileIds.size} photos",
                                coverFileId = cover.row.fileId,
                                fileIds = fileIds,
                                geonameId = runGeoId,
                                cityName = cityName,
                                countryCode = countryCode,
                            ),
                            coverCapturedMs = cover.capturedMs,
                        ),
                    )
                }
            }
            run.clear()
        }

        for (p in geoPhotos) {
            val geoId = p.row.geonameId!!
            val isHome = if (homeGeonameId != null) {
                if (geoId == homeGeonameId) {
                    true
                } else if (homeLatLon != null &&
                    p.row.exifLat != null &&
                    p.row.exifLon != null &&
                    GeoGridMath.isValidCoordinate(p.row.exifLat, p.row.exifLon)
                ) {
                    GeoGridMath.haversineKm(
                        p.row.exifLat,
                        p.row.exifLon,
                        homeLatLon.first,
                        homeLatLon.second,
                    ) <= HOME_RADIUS_KM
                } else {
                    false
                }
            } else {
                false
            }
            if (isHome) {
                flushRun()
                runGeoId = -1
                continue
            }

            if (run.isNotEmpty() && (geoId != runGeoId || p.epochDay - run.last().epochDay > MAX_TRIP_GAP_DAYS)) {
                flushRun()
            }
            runGeoId = geoId
            run.add(p)
        }
        flushRun()
        return out
    }

    private fun buildCoPresenceCards(
        datedPhotos: List<IndexedPhoto>,
        clusters: Map<String, MemoryClusterRow>,
        namedIdByIdx: Array<String>,
        hiddenMemoryIds: Set<String>,
    ): List<RankedCard> {
        val arcs = HashMap<Long, ArcAcc>()
        for (photoIdx in datedPhotos.indices) {
            val p = datedPhotos[photoIdx]
            val n = p.namedTop4Count
            if (n < 2) continue
            val packed = p.namedTop4Idx
            val c0 = (packed ushr 48).toLong()
            val c1 = (packed ushr 32) and 0xFFFFL
            val c2 = (packed ushr 16) and 0xFFFFL
            val c3 = packed and 0xFFFFL

            // Emit all sorted subsets of size 2..4 from at most 4 clusters (at most 11 keys per photo = O(P))
            val k01 = (c0 shl 48) or (c1 shl 32)
            recordArcPacked(arcs, k01, 2, photoIdx, p)
            if (n >= 3) {
                val k02 = (c0 shl 48) or (c2 shl 32)
                val k12 = (c1 shl 48) or (c2 shl 32)
                val k012 = k01 or (c2 shl 16)
                recordArcPacked(arcs, k02, 2, photoIdx, p)
                recordArcPacked(arcs, k12, 2, photoIdx, p)
                recordArcPacked(arcs, k012, 3, photoIdx, p)
                if (n == 4) {
                    val k03 = (c0 shl 48) or (c3 shl 32)
                    val k13 = (c1 shl 48) or (c3 shl 32)
                    val k23 = (c2 shl 48) or (c3 shl 32)
                    val k013 = k01 or (c3 shl 16)
                    val k023 = k02 or (c3 shl 16)
                    val k123 = k12 or (c3 shl 16)
                    recordArcPacked(arcs, k03, 2, photoIdx, p)
                    recordArcPacked(arcs, k13, 2, photoIdx, p)
                    recordArcPacked(arcs, k23, 2, photoIdx, p)
                    recordArcPacked(arcs, k013, 3, photoIdx, p)
                    recordArcPacked(arcs, k023, 3, photoIdx, p)
                    recordArcPacked(arcs, k123, 3, photoIdx, p)
                    recordArcPacked(arcs, packed, 4, photoIdx, p)
                }
            }
        }

        val candidates = ArrayList<ArcAcc>()
        val candClusterIds = HashMap<Long, List<String>>()
        val candMemoryIds = HashMap<Long, String>()
        for ((packedKey, acc) in arcs) {
            if (acc.photoIndices.size < MIN_COPRESENCE_PHOTOS) continue
            if (acc.maxEpochDay - acc.minEpochDay < MIN_COPRESENCE_SPAN_DAYS) continue
            val ids = unpackClusterIds(packedKey, acc.count, namedIdByIdx)
            val memId = "copres:${ids.joinToString("-")}"
            if (memId in hiddenMemoryIds) continue
            candClusterIds[packedKey] = ids
            candMemoryIds[packedKey] = memId
            candidates.add(acc)
        }
        if (candidates.isEmpty()) return emptyList()

        // Largest cluster-set first for subset deduplication (>= 80% overlap dropped)
        candidates.sortWith(
            compareByDescending<ArcAcc> { it.count }
                .thenByDescending { it.photoIndices.size }
                .thenBy { candMemoryIds[it.packedKey]!! },
        )

        val kept = ArrayList<ArcAcc>()
        val keptClusterSets = ArrayList<Set<String>>()
        val keptPhotoSets = ArrayList<HashSet<Int>>()
        for (cand in candidates) {
            val candIds = candClusterIds[cand.packedKey]!!
            val smallSize = cand.photoIndices.size
            var isRedundantSubset = false
            for (idx in kept.indices) {
                val large = kept[idx]
                if (large.count <= cand.count) continue
                if (!keptClusterSets[idx].containsAll(candIds)) continue
                val largePhotos = keptPhotoSets[idx]
                var shared = 0
                for (pIdx in cand.photoIndices) {
                    if (pIdx in largePhotos) shared++
                }
                if (shared * 5 >= smallSize * 4) {
                    isRedundantSubset = true
                    break
                }
            }
            if (!isRedundantSubset) {
                kept.add(cand)
                keptClusterSets.add(candIds.toHashSet())
                keptPhotoSets.add(cand.photoIndices.toHashSet())
            }
        }

        kept.sortWith(
            compareByDescending<ArcAcc> { it.coverCapturedMs }
                .thenBy { candMemoryIds[it.packedKey]!! },
        )
        val limit = minOf(kept.size, MAX_PER_SUBTYPE)
        val out = ArrayList<RankedCard>(limit)
        for (i in 0 until limit) {
            val acc = kept[i]
            val ids = candClusterIds[acc.packedKey]!!
            val memoryId = candMemoryIds[acc.packedKey]!!
            val names = ids.mapNotNull { clusters[it]?.displayName }.joinToString(", ")
            val startYear = LocalDate.ofEpochDay(acc.minEpochDay).year
            val endYear = LocalDate.ofEpochDay(acc.maxEpochDay).year
            val fileIds = acc.photoIndices
                .map { datedPhotos[it] }
                .sortedWith(NEWEST_FIRST_COMPARATOR)
                .map { it.row.fileId }
            out.add(
                RankedCard(
                    card = MemoryCard.CoPresenceArc(
                        memoryId = memoryId,
                        title = names,
                        subtitle = "$startYear–$endYear • ${fileIds.size} photos",
                        coverFileId = acc.coverFileId,
                        fileIds = fileIds,
                        clusterIds = ids,
                    ),
                    coverCapturedMs = acc.coverCapturedMs,
                ),
            )
        }
        return out
    }

    private fun unpackClusterIds(packedKey: Long, count: Int, namedIdByIdx: Array<String>): List<String> {
        val out = ArrayList<String>(count)
        out.add(namedIdByIdx[(packedKey ushr 48).toInt()])
        out.add(namedIdByIdx[((packedKey ushr 32) and 0xFFFFL).toInt()])
        if (count >= 3) out.add(namedIdByIdx[((packedKey ushr 16) and 0xFFFFL).toInt()])
        if (count == 4) out.add(namedIdByIdx[(packedKey and 0xFFFFL).toInt()])
        return out
    }

    private fun recordArcPacked(
        arcs: HashMap<Long, ArcAcc>,
        packedKey: Long,
        count: Int,
        photoIdx: Int,
        photo: IndexedPhoto,
    ) {
        val acc = arcs[packedKey] ?: ArcAcc(packedKey, count).also { arcs[packedKey] = it }
        acc.photoIndices.add(photoIdx)
        if (photo.epochDay < acc.minEpochDay) acc.minEpochDay = photo.epochDay
        if (photo.epochDay > acc.maxEpochDay) acc.maxEpochDay = photo.epochDay
        if (photo.capturedMs > acc.coverCapturedMs ||
            (photo.capturedMs == acc.coverCapturedMs && photo.row.fileId < acc.coverFileId)
        ) {
            acc.coverCapturedMs = photo.capturedMs
            acc.coverFileId = photo.row.fileId
        }
    }

    private fun buildVisualEchoCards(
        echoes: List<MemoryEchoRow>,
        activeSemanticModelVer: String?,
        eligibleEchoPhotoMs: Map<String, Long>,
        hiddenMemoryIds: Set<String>,
        isSuppressedByShowLess: (List<String>) -> Boolean,
    ): List<RankedCard> {
        if (activeSemanticModelVer == null || echoes.isEmpty()) return emptyList()
        val eligible = echoes.filter { e ->
            e.modelVer == activeSemanticModelVer &&
                e.similarity >= MIN_ECHO_SIMILARITY &&
                e.dayGap >= MIN_ECHO_DAY_GAP &&
                e.fileIdA != e.fileIdB &&
                eligibleEchoPhotoMs.containsKey(e.fileIdA) &&
                eligibleEchoPhotoMs.containsKey(e.fileIdB)
        }.sortedWith(
            compareByDescending<MemoryEchoRow> { it.similarity }
                .thenByDescending { it.dayGap }
                .thenBy { minOf(it.fileIdA, it.fileIdB) }
                .thenBy { maxOf(it.fileIdA, it.fileIdB) },
        )

        val usedPhotos = HashSet<String>()
        val out = ArrayList<RankedCard>()
        for (echo in eligible) {
            val a = minOf(echo.fileIdA, echo.fileIdB)
            val b = maxOf(echo.fileIdA, echo.fileIdB)
            if (a in usedPhotos || b in usedPhotos) continue
            val memoryId = "echo:$a:$b"
            if (memoryId in hiddenMemoryIds) continue
            val msA = eligibleEchoPhotoMs[a] ?: Long.MIN_VALUE
            val msB = eligibleEchoPhotoMs[b] ?: Long.MIN_VALUE
            val coverId: String
            val coverMs: Long
            val orderedIds: List<String>
            if (msB > msA || (msB == msA && b < a)) {
                coverId = b
                coverMs = msB
                orderedIds = listOf(b, a)
            } else {
                coverId = a
                coverMs = msA
                orderedIds = listOf(a, b)
            }
            if (isSuppressedByShowLess(orderedIds)) continue
            usedPhotos.add(a)
            usedPhotos.add(b)
            val subtitle = if (echo.dayGap >= 365) {
                val years = echo.dayGap / 365
                if (years == 1) "1 year apart" else "$years years apart"
            } else {
                val months = (echo.dayGap / 30).coerceAtLeast(1)
                if (months == 1) "1 month apart" else "$months months apart"
            }
            out.add(
                RankedCard(
                    card = MemoryCard.VisualEcho(
                        memoryId = memoryId,
                        title = "Visual Echo",
                        subtitle = subtitle,
                        coverFileId = coverId,
                        fileIds = orderedIds,
                        similarity = echo.similarity,
                        dayGap = echo.dayGap,
                    ),
                    coverCapturedMs = coverMs,
                ),
            )
        }
        return out
    }

    private fun buildPhenologyAndFirstCards(
        geoPhotos: List<IndexedPhoto>,
        cityNameByGeoname: Map<Int, String>,
        homeCountryCode: String?,
        getCityLatLon: (Int) -> Pair<Double, Double>?,
        hiddenMemoryIds: Set<String>,
        showLessIds: Set<String>,
        soloShowLessByFileId: Map<String, String>,
        isSuppressedByShowLess: (List<String>) -> Boolean,
    ): List<RankedCard> {
        if (geoPhotos.isEmpty()) return emptyList()
        val out = ArrayList<RankedCard>()

        // FOUR_SEASONS per geonameId
        val byCity = HashMap<Int, ArrayList<IndexedPhoto>>()
        val byCountry = HashMap<String, ArrayList<IndexedPhoto>>()
        for (p in geoPhotos) {
            val geoId = p.row.geonameId!!
            byCity.getOrPut(geoId) { ArrayList() }.add(p)
            val cc = p.row.countryCode!!
            if (cc != homeCountryCode) {
                byCountry.getOrPut(cc) { ArrayList() }.add(p)
            }
        }

        val rankedFourSeasons = ArrayList<RankedCard>()
        for ((geoId, group) in byCity) {
            if (group.size < MIN_FOUR_SEASONS) continue
            val seasons = HashSet<MemorySeason>(4)
            for (p in group) {
                val lat = p.row.exifLat?.takeIf { it.isFinite() } ?: getCityLatLon(geoId)?.first ?: 0.0
                seasons.add(seasonFor(p.month, lat))
                if (seasons.size >= MIN_FOUR_SEASONS) break
            }
            if (seasons.size < MIN_FOUR_SEASONS) continue
            val memoryId = "pheno:$KIND_FOUR_SEASONS:$geoId"
            if (memoryId in hiddenMemoryIds) continue
            var cover = group[0]
            for (i in 1 until group.size) {
                val candidate = group[i]
                if (candidate.capturedMs > cover.capturedMs ||
                    (candidate.capturedMs == cover.capturedMs && candidate.row.fileId < cover.row.fileId)
                ) {
                    cover = candidate
                }
            }
            rankedFourSeasons.add(RankedCard(MemoryCard.PhenologyOrFirst(memoryId, "", "", cover.row.fileId, emptyList(), KIND_FOUR_SEASONS), cover.capturedMs))
        }
        // Only materialize & sort fileIds for the top MAX_PER_SUBTYPE non-suppressed cities (avoids sorting 46k home photos!)
        rankedFourSeasons.sortWith(compareByDescending<RankedCard> { it.coverCapturedMs }.thenBy { it.card.memoryId })
        var addedFourSeasons = 0
        for (stub in rankedFourSeasons) {
            if (addedFourSeasons >= MAX_PER_SUBTYPE) break
            val geoId = stub.card.memoryId.substringAfterLast(':').toInt()
            val group = byCity[geoId]!!
            if (showLessIds.isNotEmpty() && soloShowLessByFileId.isNotEmpty()) {
                val counts = HashMap<String, Int>()
                var suppressed = false
                val total = group.size
                for (p in group) {
                    val soloCluster = soloShowLessByFileId[p.row.fileId] ?: continue
                    val next = (counts[soloCluster] ?: 0) + 1
                    if (next * 5 >= total * 4) {
                        suppressed = true
                        break
                    }
                    counts[soloCluster] = next
                }
                if (suppressed) continue
            }
            val (cover, fileIds) = newestFirstFromChronological(group)
            val cityName = cityNameByGeoname[geoId] ?: group.first().row.cityName!!
            out.add(
                RankedCard(
                    card = MemoryCard.PhenologyOrFirst(
                        memoryId = stub.card.memoryId,
                        title = "Seasons in $cityName",
                        subtitle = "${fileIds.size} photos",
                        coverFileId = cover.row.fileId,
                        fileIds = fileIds,
                        kind = KIND_FOUR_SEASONS,
                    ),
                    coverCapturedMs = cover.capturedMs,
                ),
            )
            addedFourSeasons++
        }

        // FIRST_COUNTRY_VISIT per non-home country (geoPhotos is already sorted epochDay ASC, capturedMs ASC, fileId ASC)
        for ((_, countryGroup) in byCountry) {
            if (countryGroup.size < MIN_FIRST_COUNTRY_PHOTOS) continue
            val visit = ArrayList<IndexedPhoto>()
            visit.add(countryGroup[0])
            for (i in 1 until countryGroup.size) {
                val next = countryGroup[i]
                if (next.epochDay - visit.last().epochDay <= MAX_COUNTRY_VISIT_GAP_DAYS) {
                    visit.add(next)
                } else {
                    break
                }
            }
            if (visit.size < MIN_FIRST_COUNTRY_PHOTOS) continue
            val earliest = visit.first()
            val earliestGeoId = earliest.row.geonameId!!
            val memoryId = "pheno:$KIND_FIRST_COUNTRY_VISIT:$earliestGeoId"
            if (memoryId in hiddenMemoryIds) continue
            val (cover, fileIds) = sortNewestFirst(visit)
            if (isSuppressedByShowLess(fileIds)) continue
            val countryName = earliest.row.countryName?.takeIf { it.isNotBlank() } ?: earliest.row.countryCode!!
            out.add(
                RankedCard(
                    card = MemoryCard.PhenologyOrFirst(
                        memoryId = memoryId,
                        title = "First time in $countryName",
                        subtitle = "${fileIds.size} photos",
                        coverFileId = cover.row.fileId,
                        fileIds = fileIds,
                        kind = KIND_FIRST_COUNTRY_VISIT,
                    ),
                    coverCapturedMs = cover.capturedMs,
                ),
            )
        }

        return out
    }

    private fun newestFirstFromChronological(group: List<IndexedPhoto>): Pair<IndexedPhoto, List<String>> {
        val size = group.size
        val ids = ArrayList<String>(size)
        for (i in size - 1 downTo 0) {
            ids.add(group[i].row.fileId)
        }
        return group[size - 1] to ids
    }

    private fun sortNewestFirst(group: List<IndexedPhoto>): Pair<IndexedPhoto, List<String>> {
        var cover = group[0]
        for (i in 1 until group.size) {
            val candidate = group[i]
            if (candidate.capturedMs > cover.capturedMs ||
                (candidate.capturedMs == cover.capturedMs && candidate.row.fileId < cover.row.fileId)
            ) {
                cover = candidate
            }
        }
        val orderedIds = group
            .sortedWith(NEWEST_FIRST_COMPARATOR)
            .map { it.row.fileId }
        return cover to orderedIds
    }

    private fun interleaveAndCap(buckets: List<List<RankedCard>>): List<MemoryCard> {
        val sortedCapped = buckets.map { bucket ->
            bucket.sortedWith(
                compareByDescending<RankedCard> { it.coverCapturedMs }
                    .thenBy { it.card.memoryId },
            ).take(MAX_PER_SUBTYPE)
        }
        val result = ArrayList<MemoryCard>(MAX_TOTAL_CARDS)
        for (round in 0 until MAX_PER_SUBTYPE) {
            val roundSlice = ArrayList<RankedCard>(sortedCapped.size)
            for (bucket in sortedCapped) {
                if (round < bucket.size) {
                    roundSlice.add(bucket[round])
                }
            }
            roundSlice.sortWith(
                compareByDescending<RankedCard> { it.coverCapturedMs }
                    .thenBy { it.card.memoryId },
            )
            for (item in roundSlice) {
                if (result.size >= MAX_TOTAL_CARDS) return result
                result.add(item.card)
            }
        }
        return result
    }
}

class DefaultMemoryGenerator(
    private val mlIndexDb: EncryptedMlIndexDb,
    private val geoNamesDb: GeoNamesDb,
    private val mlPrefs: MlPreferences,
    private val zoneIdProvider: () -> ZoneId = { ZoneId.systemDefault() },
) : MemoryGenerator {

    override suspend fun buildDiscoverFeed(
        todayLocalDate: LocalDate,
        archivedFileIds: Set<String>,
    ): List<MemoryCard> {
        if (!mlPrefs.memoriesEnabled) return emptyList()
        val zoneId = zoneIdProvider()

        return withContext(Dispatchers.IO) {
            data class LoadedSnapshot(
                val photos: List<MemoryPhotoRow>,
                val clusters: Map<String, MemoryClusterRow>,
                val echoes: List<MemoryEchoRow>,
                val activeSemanticModelVer: String?,
                val mutes: MemoryMuteSnapshot,
            )

            val snapshot = mlIndexDb.withDb { sql ->
                val activeSemVer = sql.rawQuery(
                    "SELECT value FROM ml_schema_meta WHERE key = 'active_semantic_model_ver'",
                    null,
                ).use { c -> if (c.moveToFirst()) c.getString(0) else null }

                val clusters = HashMap<String, MemoryClusterRow>()
                sql.rawQuery(
                    """
                    SELECT cluster_id, display_name, is_hidden, is_merged_into, mute_mode, photo_count
                    FROM person_clusters
                    """.trimIndent(),
                    null,
                ).use { c ->
                    while (c.moveToNext()) {
                        val id = c.getString(0)
                        val modeRaw = c.getString(4)
                        clusters[id] = MemoryClusterRow(
                            clusterId = id,
                            displayName = if (c.isNull(1)) null else c.getString(1),
                            isHidden = c.getInt(2) != 0,
                            isMerged = !c.isNull(3),
                            muteMode = PersonMuteMode.entries.firstOrNull { it.name == modeRaw } ?: PersonMuteMode.NONE,
                            photoCount = c.getInt(5),
                        )
                    }
                }

                val facesByFile = HashMap<String, ArrayList<String>>()
                sql.rawQuery(
                    """
                    SELECT file_id, cluster_id
                    FROM face_embeddings
                    WHERE cluster_id IS NOT NULL AND is_hidden = 0
                    """.trimIndent(),
                    null,
                ).use { c ->
                    while (c.moveToNext()) {
                        facesByFile.getOrPut(c.getString(0)) { ArrayList() }.add(c.getString(1))
                    }
                }

                val placesByFile = HashMap<String, PlaceRow>()
                sql.rawQuery(
                    """
                    SELECT file_id, geoname_id, city_name, country_code, country_name
                    FROM photo_places
                    """.trimIndent(),
                    null,
                ).use { c ->
                    while (c.moveToNext()) {
                        placesByFile[c.getString(0)] = PlaceRow(
                            geonameId = c.getInt(1),
                            cityName = c.getString(2),
                            countryCode = c.getString(3),
                            countryName = c.getString(4),
                        )
                    }
                }

                val photos = ArrayList<MemoryPhotoRow>()
                sql.rawQuery(
                    """
                    SELECT file_id, captured_ms, exif_lat, exif_lon
                    FROM media_index_state
                    WHERE skip_reason IS NULL
                    """.trimIndent(),
                    null,
                ).use { c ->
                    while (c.moveToNext()) {
                        val fileId = c.getString(0)
                        val place = placesByFile[fileId]
                        photos.add(
                            MemoryPhotoRow(
                                fileId = fileId,
                                capturedMs = if (c.isNull(1)) null else c.getLong(1),
                                exifLat = if (c.isNull(2)) null else c.getDouble(2),
                                exifLon = if (c.isNull(3)) null else c.getDouble(3),
                                geonameId = place?.geonameId,
                                cityName = place?.cityName,
                                countryCode = place?.countryCode,
                                countryName = place?.countryName,
                                clusterIds = facesByFile[fileId] ?: emptyList(),
                            ),
                        )
                    }
                }

                val echoes = if (activeSemVer != null) {
                    val list = ArrayList<MemoryEchoRow>()
                    sql.rawQuery(
                        """
                        SELECT file_id_a, file_id_b, similarity, day_gap, model_ver
                        FROM visual_echoes
                        WHERE model_ver = ? AND similarity >= 0.86 AND day_gap >= 30
                        """.trimIndent(),
                        arrayOf(activeSemVer),
                    ).use { c ->
                        while (c.moveToNext()) {
                            list.add(
                                MemoryEchoRow(
                                    fileIdA = c.getString(0),
                                    fileIdB = c.getString(1),
                                    similarity = c.getFloat(2),
                                    dayGap = c.getInt(3),
                                    modelVer = c.getString(4),
                                ),
                            )
                        }
                    }
                    list
                } else {
                    emptyList()
                }

                val hiddenMemoryIds = HashSet<String>()
                val mutedDateRanges = ArrayList<MemoryDateRangeMute>()
                sql.rawQuery(
                    """
                    SELECT mute_type, target_key, start_day, end_day
                    FROM memory_mutes
                    """.trimIndent(),
                    null,
                ).use { c ->
                    while (c.moveToNext()) {
                        val type = c.getString(0)
                        if (type == DefaultMemoryMuteRepository.MUTE_TYPE_MEMORY_ID) {
                            hiddenMemoryIds.add(c.getString(1))
                        } else if (type == DefaultMemoryMuteRepository.MUTE_TYPE_DATE_RANGE &&
                            !c.isNull(2) && !c.isNull(3)
                        ) {
                            runCatching {
                                MemoryDateRangeMute(
                                    startDay = LocalDate.parse(c.getString(2)),
                                    endDay = LocalDate.parse(c.getString(3)),
                                )
                            }.getOrNull()?.let(mutedDateRanges::add)
                        }
                    }
                }

                LoadedSnapshot(
                    photos = photos,
                    clusters = clusters,
                    echoes = echoes,
                    activeSemanticModelVer = activeSemVer,
                    mutes = MemoryMuteSnapshot(
                        hiddenMemoryIds = hiddenMemoryIds,
                        mutedDateRanges = mutedDateRanges,
                    ),
                )
            }

            MemoryRulesEngine.buildDiscoverFeed(
                photos = snapshot.photos,
                clusters = snapshot.clusters,
                echoes = snapshot.echoes,
                activeSemanticModelVer = snapshot.activeSemanticModelVer,
                mutes = snapshot.mutes,
                todayLocalDate = todayLocalDate,
                archivedFileIds = archivedFileIds,
                zoneId = zoneId,
                cityLatLonProvider = { id -> geoNamesDb.getCityLatLon(id) },
                memoriesEnabled = true,
            )
        }
    }

    private data class PlaceRow(
        val geonameId: Int,
        val cityName: String,
        val countryCode: String,
        val countryName: String,
    )
}
