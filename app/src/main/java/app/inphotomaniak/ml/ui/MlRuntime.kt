package app.inphotomaniak.ml.ui

import android.app.ActivityManager
import android.content.Context
import android.graphics.RectF
import android.os.Build
import app.inphotomaniak.AssetDb
import app.inphotomaniak.BuildConfig
import app.inphotomaniak.CollectionDb
import app.inphotomaniak.DriveClient
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.Settings
import app.inphotomaniak.collectionId
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.face.DefaultFaceClusterEngine
import app.inphotomaniak.ml.face.DefaultFacePipeline
import app.inphotomaniak.ml.geo.DefaultMapPinRepository
import app.inphotomaniak.ml.geo.DefaultOfflineGeocoder
import app.inphotomaniak.ml.geo.GeoGridMath
import app.inphotomaniak.ml.geo.GeoNamesDb
import app.inphotomaniak.ml.geo.MapPhotoPin
import app.inphotomaniak.ml.geo.MapStyleValidator
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.OutdatedModelFlags
import app.inphotomaniak.ml.host.PackDownloadStatus
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.host.PhotoFaceChip
import app.inphotomaniak.ml.host.PhotoManiakHostBridge
import app.inphotomaniak.ml.host.PhotoMlInfo
import app.inphotomaniak.ml.host.ThumbnailFetchResult
import app.inphotomaniak.ml.host.buildCoilThumbnailCacheKey
import app.inphotomaniak.ml.host.toEligibleHostMediaAsset
import app.inphotomaniak.ml.indexing.DefaultMlIndexingOrchestrator
import app.inphotomaniak.ml.indexing.DefaultThermalAndMemoryGuard
import app.inphotomaniak.ml.indexing.DefaultThumbnailProvider
import app.inphotomaniak.ml.indexing.MlDbIndexingStore
import app.inphotomaniak.ml.indexing.MlIndexingNotifications
import app.inphotomaniak.ml.indexing.MlIndexingRunner
import app.inphotomaniak.ml.indexing.MlIndexingRuntimeRegistry
import app.inphotomaniak.ml.memories.DefaultMemoryGenerator
import app.inphotomaniak.ml.memories.DefaultMemoryMuteRepository
import app.inphotomaniak.ml.models.DefaultGoldenSelfTest
import app.inphotomaniak.ml.models.DefaultInferenceSessionCoordinator
import app.inphotomaniak.ml.models.DefaultModelManager
import app.inphotomaniak.ml.prefs.MlPreferences
import app.inphotomaniak.ml.vector.DefaultGemmaTokenizer
import app.inphotomaniak.ml.vector.DefaultSemanticSearchEngine
import app.inphotomaniak.ml.vector.SearchQuery
import app.inphotomaniak.ml.vector.SentencePieceNative
import coil.disk.DiskCache
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.OkHttpClient
import java.io.File

/**
 * Lazy runtime container wiring all ML subsystems without opening SQLCipher,
 * loading ONNX Runtime, loading SentencePiece, or initializing MapLibre until needed.
 * Cold start with `ml_enabled = false` performs zero ML work.
 */
class MlRuntime(
    private val appContext: Context,
    val mlPrefs: MlPreferences,
    hostBridge: PhotoManiakHostBridge,
    totalEligibleCountProvider: () -> Int,
    driveClientProvider: () -> DriveClient? = { null },
    entryProvider: (fileId: String) -> RemoteEntry? = { null },
) {
    @Volatile
    private var activeHostBridge: PhotoManiakHostBridge = hostBridge

    @Volatile
    private var activeTotalEligibleCountProvider: () -> Int = totalEligibleCountProvider

    @Volatile
    private var activeDriveClientProvider: () -> DriveClient? = driveClientProvider

    @Volatile
    private var activeEntryProvider: (fileId: String) -> RemoteEntry? = entryProvider

    private val delegatingHostBridge: PhotoManiakHostBridge = object : PhotoManiakHostBridge {
        override suspend fun listEligibleImageAssets(): List<HostMediaAsset> =
            activeHostBridge.listEligibleImageAssets()

        override fun isInitialScanComplete(): Boolean =
            activeHostBridge.isInitialScanComplete()

        override suspend fun getArchivedFileIds(): Set<String> =
            activeHostBridge.getArchivedFileIds()

        override fun coilThumbnailCacheKey(fileId: String): String =
            activeHostBridge.coilThumbnailCacheKey(fileId)

        override fun coilDiskCache(): DiskCache? =
            activeHostBridge.coilDiskCache()

        override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
            activeHostBridge.downloadThumbnailBytes(fileId)

        override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) {
            activeHostBridge.openPhotoViewer(fileIds, startIndex)
        }
    }

    internal fun attachHostProviders(
        hostBridge: PhotoManiakHostBridge,
        totalEligibleCountProvider: () -> Int,
        driveClientProvider: () -> DriveClient?,
        entryProvider: (fileId: String) -> RemoteEntry?,
    ) {
        activeHostBridge = hostBridge
        activeTotalEligibleCountProvider = totalEligibleCountProvider
        activeDriveClientProvider = driveClientProvider
        activeEntryProvider = entryProvider
    }

    @Volatile
    private var mapViewUnmountCallback: (() -> Unit)? = null

    @Volatile
    private var dbInitialized = false

    @Volatile
    private var modelManagerInitialized = false

    @Volatile
    private var orchestratorInitialized = false

    @Volatile
    private var coordinatorInitialized = false

    private val _uiTick = kotlinx.coroutines.flow.MutableStateFlow(0L)
    val uiTick: kotlinx.coroutines.flow.StateFlow<Long> = _uiTick

    private fun notifyUiChanged() {
        _uiTick.value = _uiTick.value + 1L
    }

    internal fun shouldOpenDb(): Boolean =
        dbInitialized || mlPrefs.mlEnabled || appContext.getDatabasePath(EncryptedMlIndexDb.DEFAULT_DB_NAME).exists()

    val mlIndexDb: EncryptedMlIndexDb by lazy {
        dbInitialized = true
        EncryptedMlIndexDb(appContext)
    }

    val modelManager: DefaultModelManager by lazy {
        modelManagerInitialized = true
        DefaultModelManager(
            context = appContext,
            mlIndexDb = null,
            activeVersionProvider = { metaKey ->
                if (shouldOpenDb()) mlIndexDb.getSchemaMeta(metaKey) else null
            },
            activeVersionSetter = { metaKey, version ->
                if (shouldOpenDb()) mlIndexDb.setSchemaMeta(metaKey, version)
            },
            activeVersionClearer = { metaKey ->
                if (shouldOpenDb()) mlIndexDb.deleteSchemaMeta(metaKey)
            },
            onCancelAndAwaitIndexing = {
                if (orchestratorInitialized) {
                    orchestrator.cancelAndAwaitForPackDeletion()
                }
            },
            onUnloadAll = {
                if (coordinatorInitialized) {
                    coordinator.unloadAll()
                }
            },
        )
    }

    private val goldenSelfTest: DefaultGoldenSelfTest by lazy {
        DefaultGoldenSelfTest(appContext)
    }

    val coordinator: DefaultInferenceSessionCoordinator by lazy {
        coordinatorInitialized = true
        DefaultInferenceSessionCoordinator(
            modelManager = modelManager,
            mlPrefs = mlPrefs,
            goldenSelfTest = goldenSelfTest,
            tokenizerFactory = { modelFile ->
                val handle = SentencePieceNative.openOrThrow(modelFile.absolutePath)
                DefaultGemmaTokenizer(SentencePieceNative, handle)
            },
            ramBytesProvider = {
                val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                if (am != null) {
                    val info = ActivityManager.MemoryInfo()
                    am.getMemoryInfo(info)
                    info.totalMem
                } else {
                    0L
                }
            },
            availMemBytesProvider = {
                val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                if (am != null) {
                    val info = ActivityManager.MemoryInfo()
                    am.getMemoryInfo(info)
                    info.availMem
                } else {
                    Long.MAX_VALUE
                }
            },
            isArm64Provider = { Build.SUPPORTED_ABIS.any { it == "arm64-v8a" } },
            onTokenizerCorrupt = {
                modelManager.markPackError(
                    ModelPackId.SIGLIP2_PACK,
                    "Tokenizer file is corrupted. Please redownload the SigLIP 2 pack.",
                )
            },
        )
    }

    val geoNamesDb: GeoNamesDb by lazy {
        GeoNamesDb { modelManager.installedFile(ModelArtifactId.GEONAMES_CITIES5000_DB) }
    }

    val offlineGeocoder: DefaultOfflineGeocoder by lazy {
        DefaultOfflineGeocoder(geoNamesDb)
    }

    val facePipeline: DefaultFacePipeline by lazy {
        DefaultFacePipeline(coordinator)
    }

    val faceClusterEngine: DefaultFaceClusterEngine by lazy {
        DefaultFaceClusterEngine(mlIndexDb, mlPrefs)
    }

    val semanticSearchEngine: DefaultSemanticSearchEngine by lazy {
        DefaultSemanticSearchEngine(
            mlIndexDb = mlIndexDb,
            hostBridge = delegatingHostBridge,
            coordinator = coordinator,
            activeSemanticModelVerProvider = {
                mlIndexDb.getSchemaMeta(MlDbIndexingStore.META_ACTIVE_SEMANTIC_VER)
            },
            isIndexingProvider = {
                orchestratorInitialized && orchestrator.isIndexing.value
            },
            totalEligibleCountProvider = { activeTotalEligibleCountProvider() },
            requiresReindexBannerProvider = {
                hasAnyOutdated(computeOutdatedFlags())
            },
        )
    }

    val mapPinRepository: DefaultMapPinRepository by lazy {
        DefaultMapPinRepository(
            mlIndexDb = mlIndexDb,
            hostBridge = delegatingHostBridge,
            semanticSearch = { filter -> semanticSearchEngine.search(filter).fileIds },
        )
    }

    val memoryMuteRepository: DefaultMemoryMuteRepository by lazy {
        DefaultMemoryMuteRepository(mlIndexDb)
    }

    val memoryGenerator: DefaultMemoryGenerator by lazy {
        DefaultMemoryGenerator(
            mlIndexDb = mlIndexDb,
            geoNamesDb = geoNamesDb,
            mlPrefs = mlPrefs,
        )
    }

    val indexingStore: MlDbIndexingStore by lazy {
        MlDbIndexingStore(
            mlIndexDb = mlIndexDb,
            isPackInstalled = { packId ->
                modelManager.packStates.value[packId]?.status == PackDownloadStatus.INSTALLED
            },
            onEnsureActiveVersionsSeeded = {
                modelManager.seedMissingActiveVersionsForInstalledPacks()
            },
        )
    }

    val indexingRunner: MlIndexingRunner by lazy {
        MlIndexingRunner(
            hostBridge = delegatingHostBridge,
            store = indexingStore,
            thumbnailProvider = DefaultThumbnailProvider(delegatingHostBridge),
            guard = DefaultThermalAndMemoryGuard(appContext, mlPrefs),
            facePipeline = facePipeline,
            faceClusterEngine = faceClusterEngine,
            semanticSearchEngine = semanticSearchEngine,
            offlineGeocoder = offlineGeocoder,
            coordinator = coordinator,
            geoTagReader = MlIndexingRunner.createMediaReaderGeoTagReader(
                driveClientProvider = { activeDriveClientProvider() },
                entryProvider = { fileId -> activeEntryProvider(fileId) },
            ),
            onProgress = { done, total ->
                MlIndexingNotifications.updateProgress(appContext, done, total)
                notifyUiChanged()
            },
        )
    }

    val orchestrator: DefaultMlIndexingOrchestrator by lazy {
        orchestratorInitialized = true
        DefaultMlIndexingOrchestrator(
            context = appContext,
            mlIndexDb = mlIndexDb,
            modelManager = modelManager,
            coordinator = coordinator,
            isMapLibreInitialized = { MapLibreInitializer.initialized },
            clearMapLibreAmbientCache = { MapLibreInitializer.clearAmbientCacheIfInitialized(appContext) },
            onUnmountMapView = { mapViewUnmountCallback?.invoke() },
            onClearLivePrefs = { mlPrefs.clear() },
        ).also {
            MlIndexingRuntimeRegistry.orchestrator = it
            MlIndexingRuntimeRegistry.runner = indexingRunner
        }
    }

    val mapLibreHttp: OkHttpClient by lazy {
        DriveClient.createMapLibreHttp(
            isMapTilesEnabled = { mlPrefs.mapTilesEnabled },
            appVersion = BuildConfig.VERSION_NAME,
        )
    }

    val mapStyleValidator: MapStyleValidator by lazy {
        MapStyleValidator(
            mapLibreHttp = mapLibreHttp,
            isMapTilesEnabled = { mlPrefs.mapTilesEnabled },
        )
    }

    fun registerMapViewUnmounter(callback: (() -> Unit)?) {
        mapViewUnmountCallback = callback
    }

    fun freeStorageBytes(): Long = runCatching {
        appContext.filesDir.mkdirs()
        appContext.filesDir.usableSpace
    }.getOrDefault(0L)

    fun resetWipeLatch() {
        if (dbInitialized) {
            mlIndexDb.resetWipeLatch()
        }
    }

    fun onFilesDeleted(fileIds: Collection<String>) {
        if (fileIds.isEmpty()) return
        val dbExists = appContext.getDatabasePath(EncryptedMlIndexDb.DEFAULT_DB_NAME).exists()
        if (!dbInitialized && !mlPrefs.mlEnabled && !dbExists) return
        runCatching { mlIndexDb.deleteFiles(fileIds) }
    }

    suspend fun onFilesDeletedLocked(fileIds: Collection<String>) {
        if (fileIds.isEmpty()) return
        val dbExists = appContext.getDatabasePath(EncryptedMlIndexDb.DEFAULT_DB_NAME).exists()
        if (!dbInitialized && !mlPrefs.mlEnabled && !dbExists) return
        runCatching { mlIndexDb.deleteFilesLocked(fileIds) }
    }

    suspend fun wipeOnSignOut() {
        if (orchestratorInitialized) {
            orchestrator.cancelAllAndWipeOnSignOut()
            dbInitialized = false
        } else {
            // Unconditional forensic wipe even if ML/DB/MapLibre were never initialized in this process.
            if (dbInitialized) {
                mlIndexDb.beginWipeLatch()
            }
            if (modelManagerInitialized) {
                modelManager.cancelAndAwaitAllDownloads()
            }
            DefaultMlIndexingOrchestrator.cancelPlatformIndexingJobs(appContext)
            val activeJob = MlIndexingRuntimeRegistry.activeIndexingJob
            if (activeJob != null && activeJob.isActive) {
                activeJob.cancel()
                withTimeoutOrNull(DefaultMlIndexingOrchestrator.ACTIVE_JOB_STOP_TIMEOUT_MS) {
                    activeJob.join()
                }
            }
            MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(activeJob)
            MlIndexingNotifications.cancelNotification(appContext)
            if (coordinatorInitialized) {
                coordinator.unloadAll()
            }
            runCatching { mapViewUnmountCallback?.invoke() }
            runCatching { mlPrefs.clear() }
            runCatching { appContext.deleteSharedPreferences(EncryptedMlIndexDb.DEFAULT_PREFS_NAME) }
            runCatching { appContext.deleteSharedPreferences(MlPreferences.PREFS_NAME) }
            if (dbInitialized) {
                mlIndexDb.closeAndDeleteAllFiles()
                dbInitialized = false
            }
            DefaultMlIndexingOrchestrator.deleteDbFilesAndKeystore(
                context = appContext,
                dbName = EncryptedMlIndexDb.DEFAULT_DB_NAME,
                keyAlias = EncryptedMlIndexDb.DEFAULT_KEY_ALIAS,
            )
            runCatching { File(appContext.cacheDir, "ml_downloads").deleteRecursively() }
            if (MapLibreInitializer.initialized) {
                withTimeoutOrNull(DefaultMlIndexingOrchestrator.MAP_CACHE_CLEAR_TIMEOUT_MS) {
                    runCatching { MapLibreInitializer.clearAmbientCacheIfInitialized(appContext) }
                }
            }
            DefaultMlIndexingOrchestrator.deleteMapLibreOfflineFiles(appContext.filesDir)
        }
        clearHeadlessState()
    }

    fun computeOutdatedFlags(): OutdatedModelFlags {
        if (!shouldOpenDb()) return OutdatedModelFlags(false, false, false)
        return runCatching {
            val faceActive = mlIndexDb.getSchemaMeta(MlDbIndexingStore.META_ACTIVE_FACE_VER)
            val semActive = mlIndexDb.getSchemaMeta(MlDbIndexingStore.META_ACTIVE_SEMANTIC_VER)
            val geoActive = mlIndexDb.getSchemaMeta(MlDbIndexingStore.META_ACTIVE_GEO_VER)
            val faceStaged = modelManager.stagedUpgradeVersion(ModelPackId.FACE_PACK)
            val semStaged = modelManager.stagedUpgradeVersion(ModelPackId.SIGLIP2_PACK)
            val geoStaged = modelManager.stagedUpgradeVersion(ModelPackId.GEONAMES_CITIES5000)
            val vectorOutdated = mlIndexDb.hasOutdatedModelVectors(
                faceStaged ?: faceActive,
                semStaged ?: semActive,
                geoStaged ?: geoActive,
            )
            combineOutdatedFlags(
                faceActive = faceActive,
                semActive = semActive,
                geoActive = geoActive,
                faceStaged = faceStaged,
                semStaged = semStaged,
                geoStaged = geoStaged,
                vectorOutdated = vectorOutdated,
            )
        }.getOrDefault(OutdatedModelFlags(false, false, false))
    }

    suspend fun buildUiState(): MlUiState = withContext(Dispatchers.IO) {
        val packStates = modelManager.packStates.value
        val hasInstalled = packStates.values.any { it.status == PackDownloadStatus.INSTALLED }
        val activeVersions = if (shouldOpenDb() && hasInstalled) {
            runCatching { indexingStore.getActiveVersions() }.getOrNull()
        } else {
            null
        }
        val rawIndexed = if (hasInstalled && activeVersions != null) {
            runCatching { indexingStore.countIndexedAndTotal(activeVersions).first }.getOrDefault(0)
        } else {
            0
        }
        val pauseReason = if (dbInitialized) {
            runCatching {
                listOf(
                    MlIndexingRunner.PIPELINE_FACE,
                    MlIndexingRunner.PIPELINE_SEMANTIC,
                    MlIndexingRunner.PIPELINE_GEO,
                ).firstNotNullOfOrNull { mlIndexDb.getCheckpoint(it)?.pauseReason }
            }.getOrNull()
        } else {
            null
        }
        val backend = if (coordinatorInitialized) {
            coordinator.activeBackend.value
        } else {
            if (mlPrefs.backendLatched == "CPU_FALLBACK_2T") {
                app.inphotomaniak.ml.host.ExecutionBackend.CPU_FALLBACK_2T
            } else {
                app.inphotomaniak.ml.host.ExecutionBackend.HARDWARE_ACCELERATED
            }
        }
        buildMlUiState(
            mlEnabled = mlPrefs.mlEnabled,
            isIndexing = orchestratorInitialized && orchestrator.isIndexing.value,
            packStates = packStates,
            rawIndexedCount = rawIndexed,
            totalEligibleCount = activeTotalEligibleCountProvider(),
            activePauseReason = pauseReason,
            activeBackend = backend,
            backendFallbackReason = mlPrefs.backendReason,
            outdatedFlags = computeOutdatedFlags(),
            mapTilesEnabled = mlPrefs.mapTilesEnabled,
            mapStyleUrl = mlPrefs.mapStyleUrl,
            memoriesEnabled = mlPrefs.memoriesEnabled,
            minFacesThreshold = mlPrefs.minFacesThreshold,
            keystoreResetNotice = dbInitialized && mlIndexDb.keystoreResetNotice,
        )
    }

    suspend fun loadPeopleUi(
        minFacesThreshold: Int = mlPrefs.minFacesThreshold,
        includeHidden: Boolean = true,
    ): List<PersonClusterUi> = withContext(Dispatchers.IO) {
        if (!mlPrefs.mlEnabled && !dbInitialized) return@withContext emptyList()
        runCatching { faceClusterEngine.refineUnassignedChineseWhispers(forceFlush = false) }
        mlIndexDb.withDb { sql ->
            val out = ArrayList<PersonClusterUi>()
            val hiddenClause = if (includeHidden) "" else "AND is_hidden = 0"
            // Inline validated Int literal to avoid SQLite rawQuery affinity traps (ERRORS.md #8).
            val safeMin = minFacesThreshold.coerceAtLeast(1)
            sql.rawQuery(
                """
                SELECT cluster_id, display_name, face_count, photo_count, is_pinned, is_hidden, cover_face_id, mute_mode
                FROM person_clusters
                WHERE is_merged_into IS NULL AND photo_count >= $safeMin $hiddenClause
                ORDER BY is_pinned DESC, photo_count DESC, cluster_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val modeRaw = c.getString(7)
                    out.add(
                        PersonClusterUi(
                            clusterId = c.getString(0),
                            displayName = if (c.isNull(1)) null else c.getString(1),
                            faceCount = c.getInt(2),
                            photoCount = c.getInt(3),
                            isPinned = c.getInt(4) != 0,
                            isHidden = c.getInt(5) != 0,
                            coverFaceId = if (c.isNull(6)) null else c.getString(6),
                            muteMode = PersonMuteMode.entries.firstOrNull { it.name == modeRaw }
                                ?: PersonMuteMode.NONE,
                        ),
                    )
                }
            }
            out
        }
    }

    suspend fun loadLastUndoOp(): UndoHistoryUi? = withContext(Dispatchers.IO) {
        if (!mlPrefs.mlEnabled && !dbInitialized) return@withContext null
        mlIndexDb.withDb { sql ->
            sql.rawQuery(
                """
                SELECT op_id, op_type
                FROM cluster_history
                WHERE undone = 0
                ORDER BY created_at_ms DESC, rowid DESC
                LIMIT 1
                """.trimIndent(),
                null,
            ).use { c ->
                if (!c.moveToFirst()) return@use null
                val type = c.getString(1)
                UndoHistoryUi(
                    opId = c.getString(0),
                    label = when (type) {
                        "MERGE" -> "Merge"
                        "REASSIGN" -> "Reassign face"
                        "SPLIT" -> "Split face"
                        "HIDE_FACE" -> "Hide face"
                        else -> type
                    },
                )
            }
        }
    }

    suspend fun loadPhotoMlInfo(
        fileId: String,
        onReassign: (faceId: String, targetClusterId: String) -> Unit,
        onSplit: (faceId: String) -> Unit,
        onHideFace: (faceId: String) -> Unit,
    ): PhotoMlInfo? = withContext(Dispatchers.IO) {
        if (!mlPrefs.mlEnabled && !dbInitialized) return@withContext null
        val geoInstalled = modelManager.installedFile(ModelArtifactId.GEONAMES_CITIES5000_DB) != null
        mlIndexDb.withDb { sql ->
            val placeLabel: String? = sql.rawQuery(
                "SELECT city_name, country_name FROM photo_places WHERE file_id = ?",
                arrayOf(fileId),
            ).use { c ->
                if (c.moveToFirst()) {
                    "${c.getString(0)}, ${c.getString(1)}"
                } else {
                    sql.rawQuery(
                        "SELECT exif_lat, exif_lon FROM media_index_state WHERE file_id = ?",
                        arrayOf(fileId),
                    ).use { m ->
                        if (m.moveToFirst() && !m.isNull(0) && !m.isNull(1)) {
                            val lat = m.getDouble(0)
                            val lon = m.getDouble(1)
                            if (GeoGridMath.isValidCoordinate(lat, lon)) {
                                if (geoInstalled) {
                                    "%.4f, %.4f".format(lat, lon)
                                } else {
                                    "%.4f, %.4f (install GeoNames pack for city name)".format(lat, lon)
                                }
                            } else {
                                null
                            }
                        } else {
                            null
                        }
                    }
                }
            }

            val clusters = ArrayList<ClusterOption>()
            val clusterNames = HashMap<String, String>()
            sql.rawQuery(
                """
                SELECT cluster_id, display_name, cover_face_id
                FROM person_clusters
                WHERE is_merged_into IS NULL AND is_hidden = 0
                ORDER BY is_pinned DESC, photo_count DESC, cluster_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val id = c.getString(0)
                    val name = if (c.isNull(1) || c.getString(1).isNullOrBlank()) {
                        "Unnamed person"
                    } else {
                        c.getString(1)
                    }
                    val cover = if (c.isNull(2)) null else c.getString(2)
                    clusters.add(ClusterOption(id, name, cover))
                    clusterNames[id] = name
                }
            }

            val faces = ArrayList<PhotoFaceChip>()
            sql.rawQuery(
                """
                SELECT face_id, cluster_id, bbox_x, bbox_y, bbox_w, bbox_h
                FROM face_embeddings
                WHERE file_id = ? AND is_hidden = 0
                ORDER BY score DESC, face_id ASC
                """.trimIndent(),
                arrayOf(fileId),
            ).use { c ->
                while (c.moveToNext()) {
                    val faceId = c.getString(0)
                    val clusterId = if (c.isNull(1)) null else c.getString(1)
                    val label = clusterId?.let { clusterNames[it] } ?: "Unknown face"
                    val rect = RectF(
                        c.getFloat(2),
                        c.getFloat(3),
                        c.getFloat(2) + c.getFloat(4),
                        c.getFloat(3) + c.getFloat(5),
                    )
                    faces.add(PhotoFaceChip(faceId, clusterId, label, rect))
                }
            }

            if (placeLabel == null && faces.isEmpty()) {
                null
            } else {
                PhotoMlInfo(
                    placeLabel = placeLabel,
                    faces = faces,
                    availableClusters = clusters,
                    onReassign = onReassign,
                    onSplit = onSplit,
                    onHideFace = onHideFace,
                )
            }
        }
    }

    suspend fun loadCardPeople(
        cards: List<app.inphotomaniak.ml.memories.MemoryCard>,
    ): Map<String, List<ClusterOption>> = withContext(Dispatchers.IO) {
        if (cards.isEmpty() || (!mlPrefs.mlEnabled && !dbInitialized)) return@withContext emptyMap()
        val allFileIds = cards.flatMap { it.fileIds }.distinct()
        if (allFileIds.isEmpty()) return@withContext emptyMap()
        mlIndexDb.withDb { sql ->
            val clusterOptions = HashMap<String, ClusterOption>()
            sql.rawQuery(
                """
                SELECT cluster_id, display_name, cover_face_id
                FROM person_clusters
                WHERE is_merged_into IS NULL AND is_hidden = 0
                ORDER BY is_pinned DESC, photo_count DESC, cluster_id ASC
                """.trimIndent(),
                null,
            ).use { c ->
                while (c.moveToNext()) {
                    val id = c.getString(0)
                    val name = if (c.isNull(1) || c.getString(1).isNullOrBlank()) {
                        "Unnamed person"
                    } else {
                        c.getString(1)
                    }
                    val cover = if (c.isNull(2)) null else c.getString(2)
                    clusterOptions[id] = ClusterOption(id, name, cover)
                }
            }
            if (clusterOptions.isEmpty()) return@withDb emptyMap()

            val fileToClusters = HashMap<String, LinkedHashSet<String>>()
            allFileIds.chunked(500).forEach { chunk ->
                val placeholders = chunk.joinToString(",") { "?" }
                sql.rawQuery(
                    """
                    SELECT file_id, cluster_id
                    FROM face_embeddings
                    WHERE is_hidden = 0 AND cluster_id IS NOT NULL AND file_id IN ($placeholders)
                    """.trimIndent(),
                    chunk.toTypedArray(),
                ).use { c ->
                    while (c.moveToNext()) {
                        val fileId = c.getString(0)
                        val clusterId = c.getString(1)
                        if (clusterId in clusterOptions) {
                            fileToClusters.getOrPut(fileId) { LinkedHashSet() }.add(clusterId)
                        }
                    }
                }
            }

            val result = HashMap<String, List<ClusterOption>>(cards.size)
            for (card in cards) {
                val seen = LinkedHashSet<ClusterOption>()
                if (card is app.inphotomaniak.ml.memories.MemoryCard.CoPresenceArc) {
                    card.clusterIds.forEach { cid -> clusterOptions[cid]?.let { seen.add(it) } }
                }
                for (fid in card.fileIds) {
                    fileToClusters[fid]?.forEach { cid -> clusterOptions[cid]?.let { seen.add(it) } }
                }
                if (seen.isNotEmpty()) {
                    result[card.memoryId] = seen.toList()
                }
            }
            result
        }
    }

    suspend fun loadMapPins(filter: SearchQuery = SearchQuery()): List<MapPhotoPin> =
        if (!mlPrefs.mlEnabled && !dbInitialized) emptyList() else mapPinRepository.queryPins(filter)

    suspend fun loadUnlocatedCount(filter: SearchQuery = SearchQuery()): Int =
        if (!mlPrefs.mlEnabled && !dbInitialized) 0 else mapPinRepository.countUnlocated(filter)

    suspend fun loadOfflinePlaces(): List<PlaceSummary> =
        if (!mlPrefs.mlEnabled && !dbInitialized) emptyList() else mapPinRepository.listPlacesOffline()

    companion object {
        private val appRuntimeLock = Any()

        @Volatile
        private var appRuntime: MlRuntime? = null

        @Volatile
        private var headlessDriveClient: DriveClient? = null

        @Volatile
        private var headlessDiskCache: DiskCache? = null

        fun combineOutdatedFlags(
            faceActive: String?,
            semActive: String?,
            geoActive: String?,
            faceStaged: String?,
            semStaged: String?,
            geoStaged: String?,
            vectorOutdated: OutdatedModelFlags,
        ): OutdatedModelFlags = OutdatedModelFlags(
            face = (faceStaged != null && faceActive != null && faceStaged != faceActive) || vectorOutdated.face,
            semantic = (semStaged != null && semActive != null && semStaged != semActive) || vectorOutdated.semantic,
            geo = (geoStaged != null && geoActive != null && geoStaged != geoActive) || vectorOutdated.geo,
        )

        /**
         * Returns the shared Application-scoped [MlRuntime], attaching live UI host providers.
         */
        fun getOrAttachAppInstance(
            appContext: Context,
            mlPrefs: MlPreferences,
            hostBridge: PhotoManiakHostBridge,
            totalEligibleCountProvider: () -> Int,
            driveClientProvider: () -> DriveClient?,
            entryProvider: (fileId: String) -> RemoteEntry?,
        ): MlRuntime = synchronized(appRuntimeLock) {
            val existing = appRuntime
            if (existing != null) {
                existing.attachHostProviders(
                    hostBridge = hostBridge,
                    totalEligibleCountProvider = totalEligibleCountProvider,
                    driveClientProvider = driveClientProvider,
                    entryProvider = entryProvider,
                )
                return@synchronized existing
            }
            MlRuntime(
                appContext = appContext.applicationContext,
                mlPrefs = mlPrefs,
                hostBridge = hostBridge,
                totalEligibleCountProvider = totalEligibleCountProvider,
                driveClientProvider = driveClientProvider,
                entryProvider = entryProvider,
            ).also { appRuntime = it }
        }

        /**
         * Headless Application-scoped bootstrapper for WorkManager/JobService/Service/Receiver
         * invocations after process death when `GalleryModel` is not alive.
         */
        fun ensureHeadlessInitialized(context: Context): MlRuntime? = synchronized(appRuntimeLock) {
            val appCtx = context.applicationContext
            val existing = appRuntime
            if (existing != null) {
                if (MlIndexingRuntimeRegistry.orchestrator == null || MlIndexingRuntimeRegistry.runner == null) {
                    existing.orchestrator
                }
                return@synchronized existing
            }

            val settings = Settings(appCtx)
            val account = settings.account() ?: return@synchronized null
            val client = headlessDriveClient?.takeIf { it.account == account } ?: DriveClient(account).also {
                headlessDriveClient = it
            }
            val diskCache = headlessDiskCache ?: DiskCache.Builder()
                .directory(File(appCtx.cacheDir, "images"))
                .maxSizeBytes(256L * 1024L * 1024L)
                .build()
                .also { headlessDiskCache = it }

            val cachedAssetsById = java.util.concurrent.atomic.AtomicReference<Map<String, app.inphotomaniak.Asset>>(emptyMap())

            fun refreshHeadlessAssetCache(): Map<String, app.inphotomaniak.Asset> {
                val loaded = AssetDb(appCtx).use { db ->
                    val rules = settings.rules()
                    buildMap {
                        for (asset in db.all()) {
                            if (rules.accepts(asset.entry.path) && toEligibleHostMediaAsset(asset) != null) {
                                put(asset.entry.collectionId(), asset)
                            }
                        }
                    }
                }
                cachedAssetsById.set(loaded)
                return loaded
            }

            fun getOrRefreshHeadlessAssets(): Map<String, app.inphotomaniak.Asset> =
                cachedAssetsById.get().ifEmpty { refreshHeadlessAssetCache() }

            val headlessBridge = object : PhotoManiakHostBridge {
                override suspend fun listEligibleImageAssets(): List<HostMediaAsset> =
                    withContext(Dispatchers.IO) {
                        refreshHeadlessAssetCache().values.mapNotNull { toEligibleHostMediaAsset(it) }
                    }

                override fun isInitialScanComplete(): Boolean =
                    Settings(appCtx).initialScanComplete()

                override suspend fun getArchivedFileIds(): Set<String> =
                    withContext(Dispatchers.IO) {
                        CollectionDb(appCtx).use { it.snapshot().archived }
                    }

                override fun coilThumbnailCacheKey(fileId: String): String {
                    val activeClient = headlessDriveClient ?: return ""
                    val asset = runCatching { getOrRefreshHeadlessAssets()[fileId] }.getOrNull() ?: return ""
                    return buildCoilThumbnailCacheKey(activeClient.account.driveId, asset.entry)
                }

                override fun coilDiskCache(): DiskCache? = headlessDiskCache

                override suspend fun downloadThumbnailBytes(fileId: String): ThumbnailFetchResult =
                    withContext(Dispatchers.IO) {
                        headlessDriveClient?.downloadThumbnailBytes(fileId)
                            ?: ThumbnailFetchResult.AuthError(401)
                    }

                override fun openPhotoViewer(fileIds: List<String>, startIndex: Int) = Unit
            }

            val runtime = MlRuntime(
                appContext = appCtx,
                mlPrefs = MlPreferences(appCtx),
                hostBridge = headlessBridge,
                totalEligibleCountProvider = {
                    runCatching { getOrRefreshHeadlessAssets().size }.getOrDefault(0)
                },
                driveClientProvider = { headlessDriveClient ?: client },
                entryProvider = { fileId ->
                    runCatching { getOrRefreshHeadlessAssets()[fileId]?.entry }.getOrNull()
                },
            )
            appRuntime = runtime
            runtime.orchestrator
            runtime
        }

        private fun clearHeadlessState() = synchronized(appRuntimeLock) {
            headlessDriveClient?.http?.dispatcher?.cancelAll()
            headlessDriveClient = null
            headlessDiskCache = null
        }
    }
}
