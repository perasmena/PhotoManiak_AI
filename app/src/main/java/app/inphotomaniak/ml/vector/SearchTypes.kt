package app.inphotomaniak.ml.vector

data class SearchQuery(
    val text: String? = null,
    val personClusterIds: Set<String> = emptySet(),
    val countryCode: String? = null,
    val geonameId: Int? = null,
    val unlocatedOnly: Boolean = false,
    val dateRangeMs: ClosedRange<Long>? = null,
    val includeArchived: Boolean = true,
    val minSimilarity: Float = 0.16f,
    val offset: Int = 0,
    val limit: Int = 200,
)

data class SearchResultPage(
    val fileIds: List<String>,
    val totalMatched: Int,
    val indexedCount: Int,
    val totalCount: Int,
    val isIndexing: Boolean,
    val requiresReindexBanner: Boolean,
)
