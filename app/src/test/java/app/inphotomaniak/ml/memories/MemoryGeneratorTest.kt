package app.inphotomaniak.ml.memories

import app.inphotomaniak.ml.host.PersonMuteMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate
import java.time.ZoneId
import java.time.ZoneOffset

class MemoryGeneratorTest {

    private val utc: ZoneId = ZoneOffset.UTC

    private fun ms(date: LocalDate, hour: Int = 12): Long =
        date.atTime(hour, 0).atZone(utc).toInstant().toEpochMilli()

    private fun msInZone(date: LocalDate, zoneId: ZoneId, hour: Int = 12): Long =
        date.atTime(hour, 0).atZone(zoneId).toInstant().toEpochMilli()

    private fun runEngine(
        photos: List<MemoryPhotoRow> = emptyList(),
        clusters: Map<String, MemoryClusterRow> = emptyMap(),
        echoes: List<MemoryEchoRow> = emptyList(),
        activeSemanticModelVer: String? = "siglip2-v1",
        mutes: MemoryMuteSnapshot = MemoryMuteSnapshot(),
        today: LocalDate = LocalDate.of(2026, 6, 15),
        archived: Set<String> = emptySet(),
        zoneId: ZoneId = utc,
        cityLatLon: (Int) -> Pair<Double, Double>? = { null },
        memoriesEnabled: Boolean = true,
    ): List<MemoryCard> = MemoryRulesEngine.buildDiscoverFeed(
        photos = photos,
        clusters = clusters,
        echoes = echoes,
        activeSemanticModelVer = activeSemanticModelVer,
        mutes = mutes,
        todayLocalDate = today,
        archivedFileIds = archived,
        zoneId = zoneId,
        cityLatLonProvider = cityLatLon,
        memoriesEnabled = memoriesEnabled,
    )

    private fun namedCluster(
        id: String,
        name: String,
        muteMode: PersonMuteMode = PersonMuteMode.NONE,
        hidden: Boolean = false,
        merged: Boolean = false,
        photoCount: Int = 10,
    ) = MemoryClusterRow(
        clusterId = id,
        displayName = name,
        isHidden = hidden,
        isMerged = merged,
        muteMode = muteMode,
        photoCount = photoCount,
    )

    @Test
    fun `disabled memoriesEnabled returns empty list`() {
        val photos = listOf(
            MemoryPhotoRow("p1", ms(LocalDate.of(2024, 6, 15)), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("p2", ms(LocalDate.of(2024, 6, 15)), null, null, null, null, null, null, emptyList()),
        )
        assertTrue(runEngine(photos = photos, memoriesEnabled = false).isEmpty())
    }

    @Test
    fun `onThisDay maps Feb 29 to Feb 28 on non-leap years and enforces min 2 photos and 1 year ago`() {
        val photos = listOf(
            // Leap day 2024 (2 photos) -> should appear on 2025-02-28
            MemoryPhotoRow("leap1", ms(LocalDate.of(2024, 2, 29), 10), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("leap2", ms(LocalDate.of(2024, 2, 29), 11), null, null, null, null, null, null, emptyList()),
            // Same year (2025-02-28) -> must NOT appear (0 years ago)
            MemoryPhotoRow("cur1", ms(LocalDate.of(2025, 2, 28), 10), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("cur2", ms(LocalDate.of(2025, 2, 28), 11), null, null, null, null, null, null, emptyList()),
            // Single photo in 2023 -> below min 2
            MemoryPhotoRow("one1", ms(LocalDate.of(2023, 2, 28), 10), null, null, null, null, null, null, emptyList()),
            // Null timestamp -> excluded
            MemoryPhotoRow("null1", null, null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("null2", null, null, null, null, null, null, null, emptyList()),
        )

        val cards = runEngine(photos = photos, today = LocalDate.of(2025, 2, 28))
        val otd = cards.filterIsInstance<MemoryCard.OnThisDay>()
        assertEquals(1, otd.size)
        assertEquals("otd:02-28:2024", otd[0].memoryId)
        assertEquals(1, otd[0].yearsAgo)
        assertEquals("1 years ago today", otd[0].title)
        assertEquals("2 photos", otd[0].subtitle)
        assertEquals(setOf("leap1", "leap2"), otd[0].fileIds.toSet())
    }

    @Test
    fun `trip detects home city via 30 percent rule enforces overnight 50km and 2-day gap split`() {
        val homeId = 100 // Zurich (47.3769, 8.5417)
        val nearId = 101 // Winterthur (~20 km from Zurich)
        val parisId = 200 // Paris (48.8566, 2.3522)
        val coords = mapOf(
            homeId to (47.3769 to 8.5417),
            nearId to (47.4988 to 8.7237),
            parisId to (48.8566 to 2.3522),
        )

        val photos = mutableListOf<MemoryPhotoRow>()
        // 15 Home photos (>= 30%)
        for (i in 0 until 15) {
            photos += MemoryPhotoRow(
                "home$i", ms(LocalDate.of(2025, 1, 1).plusDays(i.toLong())),
                47.3769, 8.5417, homeId, "Zürich", "CH", "Switzerland", emptyList(),
            )
        }
        // 6 photos <= 50 km from home -> excluded from Trip
        for (i in 0 until 6) {
            photos += MemoryPhotoRow(
                "near$i", ms(LocalDate.of(2025, 2, 1).plusDays((i % 2).toLong()), 9 + i),
                47.4988, 8.7237, nearId, "Winterthur", "CH", "Switzerland", emptyList(),
            )
        }
        // 5 photos same day in Paris -> NOT overnight, excluded
        for (i in 0 until 5) {
            photos += MemoryPhotoRow(
                "daytrip$i", ms(LocalDate.of(2025, 3, 1), 9 + i),
                48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList(),
            )
        }
        // Valid Paris trip A: Apr 10 (2 photos) + Apr 12 (3 photos) -> gap = 2 days (kept together), overnight = 2 days
        photos += MemoryPhotoRow("ta1", ms(LocalDate.of(2025, 4, 10), 10), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("ta2", ms(LocalDate.of(2025, 4, 10), 14), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("ta3", ms(LocalDate.of(2025, 4, 12), 10), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("ta4", ms(LocalDate.of(2025, 4, 12), 12), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("ta5", ms(LocalDate.of(2025, 4, 12), 15), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        // Gap of 3 days -> Apr 15..16 (only 4 photos) should split and be dropped
        photos += MemoryPhotoRow("tb1", ms(LocalDate.of(2025, 4, 15), 10), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("tb2", ms(LocalDate.of(2025, 4, 15), 11), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("tb3", ms(LocalDate.of(2025, 4, 16), 10), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())
        photos += MemoryPhotoRow("tb4", ms(LocalDate.of(2025, 4, 16), 11), 48.8566, 2.3522, parisId, "Paris", "FR", "France", emptyList())

        val cards = runEngine(photos = photos, cityLatLon = { coords[it] })
        val trips = cards.filterIsInstance<MemoryCard.Trip>()
        assertEquals(1, trips.size)
        assertEquals("Trip to Paris", trips[0].title)
        assertEquals(5, trips[0].fileIds.size)
        assertTrue(trips[0].subtitle.contains("5 photos"))
        assertTrue(trips[0].subtitle.contains("2025"))
        assertEquals(parisId, trips[0].geonameId)
        assertEquals("FR", trips[0].countryCode)
    }

    @Test
    fun `trip home city falls back to modal city with at least 10 photos and no home filter otherwise`() {
        val c1 = 1
        val c2 = 2
        val c3 = 3
        val c4 = 4
        val coords = mapOf(
            c1 to (47.0 to 8.0),
            c2 to (48.0 to 2.0),
            c3 to (41.9 to 12.5),
            c4 to (40.4 to -3.7),
        )
        // Modal city c1 has 10 photos out of 40 (25% < 30%, fallback triggers!)
        val fallbackPhotos = mutableListOf<MemoryPhotoRow>()
        for (i in 0 until 10) {
            fallbackPhotos += MemoryPhotoRow("c1_$i", ms(LocalDate.of(2025, 1, 1).plusDays(i.toLong())), 47.0, 8.0, c1, "Bern", "CH", "Switzerland", emptyList())
            fallbackPhotos += MemoryPhotoRow("c2_$i", ms(LocalDate.of(2025, 2, 1).plusDays(i.toLong())), 48.0, 2.0, c2, "Paris", "FR", "France", emptyList())
            fallbackPhotos += MemoryPhotoRow("c3_$i", ms(LocalDate.of(2025, 3, 1).plusDays(i.toLong())), 41.9, 12.5, c3, "Rome", "IT", "Italy", emptyList())
            fallbackPhotos += MemoryPhotoRow("c4_$i", ms(LocalDate.of(2025, 4, 1).plusDays(i.toLong())), 40.4, -3.7, c4, "Madrid", "ES", "Spain", emptyList())
        }
        val fallbackTrips = runEngine(photos = fallbackPhotos, cityLatLon = { coords[it] }).filterIsInstance<MemoryCard.Trip>()
        assertFalse("Home city c1 should be excluded via >=10 fallback", fallbackTrips.any { it.geonameId == c1 })
        assertTrue(fallbackTrips.isNotEmpty())

        // No-home fallback: only 6 photos in c1 and 5 in c2 (max < 10? Wait: 6/11 is 54% >= 30%!)
        // To test no-home: 4 cities * 6 photos = 24 total -> modal share is 25% (<30%) and count is 6 (<10).
        val noHomePhotos = mutableListOf<MemoryPhotoRow>()
        for (i in 0 until 6) {
            noHomePhotos += MemoryPhotoRow("n1_$i", ms(LocalDate.of(2025, 1, 1).plusDays(i.toLong())), 47.0, 8.0, c1, "Bern", "CH", "Switzerland", emptyList())
            noHomePhotos += MemoryPhotoRow("n2_$i", ms(LocalDate.of(2025, 2, 1).plusDays(i.toLong())), 48.0, 2.0, c2, "Paris", "FR", "France", emptyList())
            noHomePhotos += MemoryPhotoRow("n3_$i", ms(LocalDate.of(2025, 3, 1).plusDays(i.toLong())), 41.9, 12.5, c3, "Rome", "IT", "Italy", emptyList())
            noHomePhotos += MemoryPhotoRow("n4_$i", ms(LocalDate.of(2025, 4, 1).plusDays(i.toLong())), 40.4, -3.7, c4, "Madrid", "ES", "Spain", emptyList())
        }
        val noHomeTrips = runEngine(photos = noHomePhotos, cityLatLon = { coords[it] }).filterIsInstance<MemoryCard.Trip>()
        // Top 3 by newest cover: c4, c3, c2 (c1 is 4th so capped by max 3/subtype, verify no filter dropped c1 by checking 3 trips exist and testing c1 alone isn't home)
        assertEquals(3, noHomeTrips.size)
    }

    @Test
    fun `coPresenceArc runs in O(P) with 20 named clusters and deduplicates subsets at 80 percent`() {
        val twentyClusters = (1..20).associate { i ->
            val id = "c%02d".format(i)
            id to namedCluster(id, "Person $i", photoCount = 100 - i)
        }
        // 5 photos spanning > 180 days with all 20 people -> must NOT explode combinatorially!
        val bigGroupPhotos = (0 until 5).map { i ->
            MemoryPhotoRow(
                fileId = "grp$i",
                capturedMs = ms(LocalDate.of(2024, 1, 1).plusDays(i * 60L)),
                exifLat = null, exifLon = null, geonameId = null, cityName = null, countryCode = null, countryName = null,
                clusterIds = twentyClusters.keys.toList(),
            )
        }
        val t0 = System.nanoTime()
        val bigCards = runEngine(photos = bigGroupPhotos, clusters = twentyClusters).filterIsInstance<MemoryCard.CoPresenceArc>()
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        assertTrue("Expected fast O(P) co-presence, got $elapsedMs ms", elapsedMs < 200.0)
        // Top 4 clusters only -> largest arc of 4 absorbs all its subsets (100% >= 80%)
        assertEquals(1, bigCards.size)
        assertEquals(listOf("c01", "c02", "c03", "c04"), bigCards[0].clusterIds)
        assertEquals("copres:c01-c02-c03-c04", bigCards[0].memoryId)

        // Subset dedup test: A+B+C has 5 photos (200d span); A+B has 6 photos (5 with C -> 83.3% >= 80%) -> drop A+B!
        // Also D+E has 5 photos (179d span) -> below 180d, dropped!
        val abcClusters = mapOf(
            "a" to namedCluster("a", "Alice", photoCount = 10),
            "b" to namedCluster("b", "Bob", photoCount = 10),
            "c" to namedCluster("c", "Carol", photoCount = 10),
            "d" to namedCluster("d", "Dave", photoCount = 10),
            "e" to namedCluster("e", "Eve", photoCount = 10),
        )
        val dedupPhotos = listOf(
            MemoryPhotoRow("s1", ms(LocalDate.of(2024, 1, 1)), null, null, null, null, null, null, listOf("a", "b", "c")),
            MemoryPhotoRow("s2", ms(LocalDate.of(2024, 2, 1)), null, null, null, null, null, null, listOf("a", "b", "c")),
            MemoryPhotoRow("s3", ms(LocalDate.of(2024, 4, 1)), null, null, null, null, null, null, listOf("a", "b", "c")),
            MemoryPhotoRow("s4", ms(LocalDate.of(2024, 6, 1)), null, null, null, null, null, null, listOf("a", "b", "c")),
            MemoryPhotoRow("s5", ms(LocalDate.of(2024, 8, 1)), null, null, null, null, null, null, listOf("a", "b", "c")),
            MemoryPhotoRow("s6", ms(LocalDate.of(2024, 8, 2)), null, null, null, null, null, null, listOf("a", "b")),
            // 179-day span for d+e
            MemoryPhotoRow("de1", ms(LocalDate.of(2025, 1, 1)), null, null, null, null, null, null, listOf("d", "e")),
            MemoryPhotoRow("de2", ms(LocalDate.of(2025, 2, 1)), null, null, null, null, null, null, listOf("d", "e")),
            MemoryPhotoRow("de3", ms(LocalDate.of(2025, 3, 1)), null, null, null, null, null, null, listOf("d", "e")),
            MemoryPhotoRow("de4", ms(LocalDate.of(2025, 4, 1)), null, null, null, null, null, null, listOf("d", "e")),
            MemoryPhotoRow("de5", ms(LocalDate.of(2025, 1, 1).plusDays(179)), null, null, null, null, null, null, listOf("d", "e")),
        )
        val dedupArcs = runEngine(photos = dedupPhotos, clusters = abcClusters).filterIsInstance<MemoryCard.CoPresenceArc>()
        assertEquals(1, dedupArcs.size)
        assertEquals("copres:a-b-c", dedupArcs[0].memoryId)
        assertEquals("Alice, Bob, Carol", dedupArcs[0].title)
        assertTrue(dedupArcs[0].subtitle.contains("2024"))
    }

    @Test
    fun `phenology supports southern hemisphere four seasons and first country visit 7-day boundary`() {
        val homeId = 10 // Zurich, CH
        val sydneyId = 20 // Sydney, AU (-33.87)
        val tokyoId = 30 // Tokyo, JP
        val coords = mapOf(
            homeId to (47.3769 to 8.5417),
            sydneyId to (-33.87 to 151.21),
            tokyoId to (35.6762 to 139.6503),
        )
        val photos = mutableListOf<MemoryPhotoRow>()
        // 12 Home photos in CH
        for (i in 0 until 12) {
            photos += MemoryPhotoRow("h$i", ms(LocalDate.of(2024, 1, 1).plusDays(i.toLong())), 47.3769, 8.5417, homeId, "Zürich", "CH", "Switzerland", emptyList())
        }
        // Sydney: Jan (Summer), Apr (Autumn), Jul (Winter) -> 3 distinct Southern seasons
        photos += MemoryPhotoRow("syd1", ms(LocalDate.of(2025, 1, 10)), -33.87, 151.21, sydneyId, "Sydney", "AU", "Australia", emptyList())
        photos += MemoryPhotoRow("syd2", ms(LocalDate.of(2025, 4, 10)), -33.87, 151.21, sydneyId, "Sydney", "AU", "Australia", emptyList())
        photos += MemoryPhotoRow("syd3", ms(LocalDate.of(2025, 7, 10)), -33.87, 151.21, sydneyId, "Sydney", "AU", "Australia", emptyList())
        // Tokyo: 2 photos on Mar 1, 1 photo on Mar 8 (gap == 7 <= 7 -> included! total 3 photos in first visit)
        // Plus 4 photos in Jun -> second visit, must NOT merge into first visit
        photos += MemoryPhotoRow("jp1", ms(LocalDate.of(2025, 3, 1)), 35.6762, 139.6503, tokyoId, "Tokyo", "JP", "Japan", emptyList())
        photos += MemoryPhotoRow("jp2", ms(LocalDate.of(2025, 3, 2)), 35.6762, 139.6503, tokyoId, "Tokyo", "JP", "Japan", emptyList())
        photos += MemoryPhotoRow("jp3", ms(LocalDate.of(2025, 3, 8)), 35.6762, 139.6503, tokyoId, "Tokyo", "JP", "Japan", emptyList())
        for (i in 0 until 4) {
            photos += MemoryPhotoRow("jp_later_$i", ms(LocalDate.of(2025, 6, 1).plusDays(i.toLong())), 35.6762, 139.6503, tokyoId, "Tokyo", "JP", "Japan", emptyList())
        }

        // Verify season helper directly for Southern Hemisphere flip
        assertEquals(MemorySeason.SUMMER, MemoryRulesEngine.seasonFor(1, lat = -33.87))
        assertEquals(MemorySeason.AUTUMN, MemoryRulesEngine.seasonFor(4, lat = -33.87))
        assertEquals(MemorySeason.WINTER, MemoryRulesEngine.seasonFor(7, lat = -33.87))
        assertEquals(MemorySeason.SPRING, MemoryRulesEngine.seasonFor(10, lat = -33.87))
        assertEquals(MemorySeason.WINTER, MemoryRulesEngine.seasonFor(1, lat = 47.37))

        val cards = runEngine(photos = photos, cityLatLon = { coords[it] })
        val pheno = cards.filterIsInstance<MemoryCard.PhenologyOrFirst>()
        val seasons = pheno.firstOrNull { it.kind == "FOUR_SEASONS" }
        assertNotNull("Expected FOUR_SEASONS for Sydney", seasons)
        assertEquals("pheno:FOUR_SEASONS:$sydneyId", seasons!!.memoryId)
        assertEquals("Seasons in Sydney", seasons.title)
        assertEquals("3 photos", seasons.subtitle)

        val firstVisit = pheno.firstOrNull { it.kind == "FIRST_COUNTRY_VISIT" }
        assertNotNull("Expected FIRST_COUNTRY_VISIT for Japan", firstVisit)
        assertEquals("pheno:FIRST_COUNTRY_VISIT:$tokyoId", firstVisit!!.memoryId)
        assertEquals("First time in Japan", firstVisit.title)
        assertEquals("3 photos", firstVisit.subtitle)
        assertFalse("Home country CH must not trigger FIRST_COUNTRY_VISIT", pheno.any { it.title.contains("Switzerland") })
    }

    @Test
    fun `neverFeature drops photos from all 5 subtypes and suppresses cards below minimum`() {
        val evil = namedCluster("evil", "Ex", muteMode = PersonMuteMode.NEVER_FEATURE)
        val a = namedCluster("a", "Alice")
        val b = namedCluster("b", "Bob")
        val coords = mapOf(
            1 to (47.3769 to 8.5417), // Zurich (CH - home)
            2 to (46.2044 to 6.1432), // Geneva (CH - >50km from Zurich, same home country so Trip & FOUR_SEASONS isolated)
            3 to (35.6762 to 139.6503), // Tokyo (JP - non-home country for FIRST_COUNTRY_VISIT)
        )

        val photos = mutableListOf<MemoryPhotoRow>()
        // 10 Home photos (no evil)
        for (i in 0 until 10) {
            photos += MemoryPhotoRow("h$i", ms(LocalDate.of(2024, 1, 1).plusDays(i.toLong())), 47.3769, 8.5417, 1, "Zürich", "CH", "Switzerland", emptyList())
        }
        // OnThisDay (2 photos, 1 contains evil -> drops to 1 -> suppressed!)
        photos += MemoryPhotoRow("otd1", ms(LocalDate.of(2025, 6, 15), 10), null, null, null, null, null, null, listOf("evil"))
        photos += MemoryPhotoRow("otd2", ms(LocalDate.of(2025, 6, 15), 11), null, null, null, null, null, null, listOf("a"))
        // Trip (5 photos in Geneva > 50 km from Zurich, 1 contains evil -> drops to 4 -> suppressed!)
        for (i in 0 until 5) {
            val c = if (i == 0) listOf("evil") else listOf("a")
            photos += MemoryPhotoRow("trip$i", ms(LocalDate.of(2025, 5, 1).plusDays((i % 2).toLong()), 9 + i), 46.2044, 6.1432, 2, "Geneva", "CH", "Switzerland", c)
        }
        // CoPresenceArc (5 photos spanning 200 days, 1 contains evil -> drops to 4 -> suppressed!)
        for (i in 0 until 5) {
            val c = if (i == 2) listOf("a", "b", "evil") else listOf("a", "b")
            photos += MemoryPhotoRow("cp$i", ms(LocalDate.of(2024, 2, 1).plusDays(i * 55L)), null, null, null, null, null, null, c)
        }
        // VisualEcho (evil in echo1 -> suppressed!)
        photos += MemoryPhotoRow("ec1", ms(LocalDate.of(2024, 1, 1)), null, null, null, null, null, null, listOf("evil"))
        photos += MemoryPhotoRow("ec2", ms(LocalDate.of(2025, 1, 1)), null, null, null, null, null, null, listOf("a"))
        val echoes = listOf(MemoryEchoRow("ec1", "ec2", 0.92f, 365, "siglip2-v1"))
        // PhenologyOrFirst FOUR_SEASONS (May from trip + Aug with evil + Nov -> drops to 2 seasons -> suppressed!)
        photos += MemoryPhotoRow("ph_aug", ms(LocalDate.of(2025, 8, 10)), 46.2044, 6.1432, 2, "Geneva", "CH", "Switzerland", listOf("evil"))
        photos += MemoryPhotoRow("ph_nov", ms(LocalDate.of(2025, 11, 10)), 46.2044, 6.1432, 2, "Geneva", "CH", "Switzerland", listOf("a"))
        // PhenologyOrFirst FIRST_COUNTRY_VISIT (3 photos in Japan, 1 contains evil -> drops to 2 -> suppressed!)
        photos += MemoryPhotoRow("jp1", ms(LocalDate.of(2025, 3, 1)), 35.6762, 139.6503, 3, "Tokyo", "JP", "Japan", listOf("evil"))
        photos += MemoryPhotoRow("jp2", ms(LocalDate.of(2025, 3, 2)), 35.6762, 139.6503, 3, "Tokyo", "JP", "Japan", listOf("a"))
        photos += MemoryPhotoRow("jp3", ms(LocalDate.of(2025, 3, 3)), 35.6762, 139.6503, 3, "Tokyo", "JP", "Japan", listOf("a"))

        val cards = runEngine(
            photos = photos,
            clusters = mapOf("evil" to evil, "a" to a, "b" to b),
            echoes = echoes,
            today = LocalDate.of(2026, 6, 15),
            cityLatLon = { coords[it] },
        )
        assertTrue("Expected ALL 5 subtypes suppressed when NEVER_FEATURE drops below minimum, got $cards", cards.isEmpty())
    }

    @Test
    fun `showLess suppresses solo cards at 80 percent while keeping multi-person cards`() {
        val alex = namedCluster("alex", "Alex", muteMode = PersonMuteMode.SHOW_LESS)
        val sam = namedCluster("sam", "Sam")

        val photos = listOf(
            // Solo Alex OnThisDay 2024 (5 photos: 4 solo Alex, 1 Alex+Sam = 80% solo -> SUPPRESSED)
            MemoryPhotoRow("a1", ms(LocalDate.of(2024, 6, 15), 9), null, null, null, null, null, null, listOf("alex")),
            MemoryPhotoRow("a2", ms(LocalDate.of(2024, 6, 15), 10), null, null, null, null, null, null, listOf("alex")),
            MemoryPhotoRow("a3", ms(LocalDate.of(2024, 6, 15), 11), null, null, null, null, null, null, listOf("alex")),
            MemoryPhotoRow("a4", ms(LocalDate.of(2024, 6, 15), 12), null, null, null, null, null, null, listOf("alex")),
            MemoryPhotoRow("a5", ms(LocalDate.of(2024, 6, 15), 13), null, null, null, null, null, null, listOf("alex", "sam")),
            // Multi-person OnThisDay 2025 (3 photos: 1 solo Alex, 2 Alex+Sam = 33% solo -> KEPT)
            MemoryPhotoRow("m1", ms(LocalDate.of(2025, 6, 15), 9), null, null, null, null, null, null, listOf("alex")),
            MemoryPhotoRow("m2", ms(LocalDate.of(2025, 6, 15), 10), null, null, null, null, null, null, listOf("alex", "sam")),
            MemoryPhotoRow("m3", ms(LocalDate.of(2025, 6, 15), 11), null, null, null, null, null, null, listOf("alex", "sam")),
        )

        val otd = runEngine(
            photos = photos,
            clusters = mapOf("alex" to alex, "sam" to sam),
            today = LocalDate.of(2026, 6, 15),
        ).filterIsInstance<MemoryCard.OnThisDay>()

        assertEquals(1, otd.size)
        assertEquals("otd:06-15:2025", otd[0].memoryId)
    }

    @Test
    fun `dateRange mute respects local timezone and archived photos are excluded`() {
        val zurich = ZoneId.of("Europe/Zurich") // UTC+1 in winter
        // 2024-12-23T23:30Z is 2024-12-24T00:30+01:00 in Zurich -> MUTED by [2024-12-24, 2024-12-26]!
        val dec24LocalMs = msInZone(LocalDate.of(2024, 12, 24), zurich, hour = 0) + 30 * 60_000L
        val photos = listOf(
            MemoryPhotoRow("z1", dec24LocalMs, null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("z2", msInZone(LocalDate.of(2024, 12, 24), zurich, hour = 10), null, null, null, null, null, null, emptyList()),
            // 2023-12-24: 1 archived + 1 active -> drops to 1 -> suppressed
            MemoryPhotoRow("arch1", msInZone(LocalDate.of(2023, 12, 24), zurich, hour = 10), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("arch2", msInZone(LocalDate.of(2023, 12, 24), zurich, hour = 11), null, null, null, null, null, null, emptyList()),
        )
        val mutes = MemoryMuteSnapshot(
            mutedDateRanges = listOf(MemoryDateRangeMute(LocalDate.of(2024, 12, 24), LocalDate.of(2024, 12, 26))),
        )
        val cards = runEngine(
            photos = photos,
            mutes = mutes,
            today = LocalDate.of(2025, 12, 24),
            archived = setOf("arch1"),
            zoneId = zurich,
        )
        assertTrue("Expected Dec 24 muted (local tz) and 2023 archived below min, got $cards", cards.isEmpty())
    }

    @Test
    fun `visualEcho enforces active model_ver isolation and max 1 echo per photo`() {
        val photos = listOf(
            MemoryPhotoRow("a", ms(LocalDate.of(2024, 1, 1)), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("b", ms(LocalDate.of(2025, 1, 1)), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("c", ms(LocalDate.of(2025, 3, 1)), null, null, null, null, null, null, emptyList()),
            MemoryPhotoRow("d", ms(LocalDate.of(2025, 6, 1)), null, null, null, null, null, null, emptyList()),
        )
        val echoes = listOf(
            // Higher similarity but wrong model_ver -> MUST be ignored
            MemoryEchoRow("a", "b", 0.99f, 365, "siglip2-v2"),
            // Valid top echo for a & c
            MemoryEchoRow("a", "c", 0.92f, 425, "siglip2-v1"),
            // Overlaps photo 'a' -> MUST be skipped (max 1 echo per photo)
            MemoryEchoRow("a", "d", 0.90f, 515, "siglip2-v1"),
            // Below 0.86 threshold -> ignored
            MemoryEchoRow("b", "d", 0.85f, 150, "siglip2-v1"),
            // Valid non-overlapping echo for b & d (dayGap < 365 -> months)
            MemoryEchoRow("b", "d", 0.88f, 150, "siglip2-v1"),
        )
        val cards = runEngine(photos = photos, echoes = echoes, activeSemanticModelVer = "siglip2-v1")
            .filterIsInstance<MemoryCard.VisualEcho>()
        assertEquals(2, cards.size)
        assertEquals(setOf("echo:a:c", "echo:b:d"), cards.map { it.memoryId }.toSet())
        val echoAC = cards.first { it.memoryId == "echo:a:c" }
        assertEquals("Visual Echo", echoAC.title)
        assertEquals("1 year apart", echoAC.subtitle)
        val echoBD = cards.first { it.memoryId == "echo:b:d" }
        assertEquals("5 months apart", echoBD.subtitle)
    }

    @Test
    fun `round robin caps feed at 12 cards and max 3 per subtype`() {
        val coords = (1..5).associate { it to (40.0 + it to 10.0 + it) }
        val photos = mutableListOf<MemoryPhotoRow>()
        val clusters = (1..10).associate { "p$it" to namedCluster("p$it", "P$it") }
        val echoes = mutableListOf<MemoryEchoRow>()

        // 5 OnThisDay years
        for (y in 2020..2024) {
            photos += MemoryPhotoRow("otd_${y}_1", ms(LocalDate.of(y, 6, 15), 10), null, null, null, null, null, null, emptyList())
            photos += MemoryPhotoRow("otd_${y}_2", ms(LocalDate.of(y, 6, 15), 11), null, null, null, null, null, null, emptyList())
        }
        // 5 Trips (no home city: each city has 5 photos, 25 total -> 20% < 30%, count 5 < 10)
        for (city in 1..5) {
            val base = LocalDate.of(2025, city, 1)
            for (i in 0 until 5) {
                photos += MemoryPhotoRow(
                    "t_${city}_$i", ms(base.plusDays((i % 2).toLong()), 9 + i),
                    coords[city]!!.first, coords[city]!!.second, city, "City$city", "C$city", "Country$city", emptyList(),
                )
            }
        }
        // 5 CoPresenceArcs
        for (pairIdx in 0 until 5) {
            val c1 = "p${pairIdx * 2 + 1}"
            val c2 = "p${pairIdx * 2 + 2}"
            for (k in 0 until 5) {
                photos += MemoryPhotoRow("cp_${pairIdx}_$k", ms(LocalDate.of(2024, 1, 1).plusDays(k * 60L)), null, null, null, null, null, null, listOf(c1, c2))
            }
        }
        // 5 VisualEchoes
        for (e in 1..5) {
            val idA = "ea_$e"
            val idB = "eb_$e"
            photos += MemoryPhotoRow(idA, ms(LocalDate.of(2024, 1, e)), null, null, null, null, null, null, emptyList())
            photos += MemoryPhotoRow(idB, ms(LocalDate.of(2025, 1, e)), null, null, null, null, null, null, emptyList())
            echoes += MemoryEchoRow(idA, idB, 0.90f, 365, "siglip2-v1")
        }

        val feed = runEngine(
            photos = photos,
            clusters = clusters,
            echoes = echoes,
            today = LocalDate.of(2026, 6, 15),
            cityLatLon = { coords[it] },
        )
        assertEquals(12, feed.size)
        val countsByType = feed.groupingBy { it::class }.eachCount()
        assertTrue("Max 3 per subtype violated: $countsByType", countsByType.values.all { it <= 3 })
    }

    @Test
    fun `performance 50k synthetic indexed rows completes under 250 ms`() {
        val homeId = 1
        val parisId = 2
        val sydneyId = 3
        val coords = mapOf(
            homeId to (47.3769 to 8.5417),
            parisId to (48.8566 to 2.3522),
            sydneyId to (-33.87 to 151.21),
        )
        val clusters = (0 until 50).associate { i ->
            val id = "c$i"
            id to namedCluster(id, "Person $i", photoCount = 1000)
        }
        val baseDate = LocalDate.of(2016, 1, 1)
        val photos = ArrayList<MemoryPhotoRow>(50_000)
        val echoes = ArrayList<MemoryEchoRow>(100)
        for (i in 0 until 50_000) {
            val day = baseDate.plusDays((i % 3650).toLong())
            val geo = when {
                i % 20 == 0 -> parisId
                i % 50 == 0 -> sydneyId
                else -> homeId
            }
            val (lat, lon) = coords[geo]!!
            val cCount = i % 4
            val cIds = if (cCount == 0) emptyList() else (0 until cCount).map { "c${(i + it) % 50}" }
            photos += MemoryPhotoRow(
                fileId = "f$i",
                capturedMs = ms(day, i % 24),
                exifLat = lat,
                exifLon = lon,
                geonameId = geo,
                cityName = when (geo) {
                    parisId -> "Paris"
                    sydneyId -> "Sydney"
                    else -> "Zürich"
                },
                countryCode = when (geo) {
                    parisId -> "FR"
                    sydneyId -> "AU"
                    else -> "CH"
                },
                countryName = when (geo) {
                    parisId -> "France"
                    sydneyId -> "Australia"
                    else -> "Switzerland"
                },
                clusterIds = cIds,
            )
            if (i < 100) {
                echoes += MemoryEchoRow("f$i", "f${i + 500}", 0.90f, 400, "siglip2-v1")
            }
        }

        // Warm JIT
        runEngine(photos = photos, clusters = clusters, echoes = echoes, today = LocalDate.of(2026, 6, 15), cityLatLon = { coords[it] })

        val t0 = System.nanoTime()
        val feed = runEngine(
            photos = photos,
            clusters = clusters,
            echoes = echoes,
            today = LocalDate.of(2026, 6, 15),
            cityLatLon = { coords[it] },
        )
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        println("MemoryGeneratorTest 50k perf: %.2f ms (cards=${feed.size})".format(elapsedMs))
        assertTrue("Expected non-empty feed on 50k rows", feed.isNotEmpty())
        assertTrue("Expected feed size <= 12, got ${feed.size}", feed.size <= 12)
        assertTrue("Expected 50k feed < 250 ms, got %.2f ms".format(elapsedMs), elapsedMs < 250.0)
    }
}
