package app.inphotomaniak

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import app.inphotomaniak.ml.geo.PlaceSummary
import app.inphotomaniak.ml.geo.StyleValidationResult
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.MutedItem
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.memories.MemoryCard
import app.inphotomaniak.ml.ui.DiscoverScreen
import app.inphotomaniak.ml.ui.LicensesAttributionScreen
import app.inphotomaniak.ml.ui.MlSettingsScreen
import app.inphotomaniak.ml.ui.MutedMemoriesScreen
import app.inphotomaniak.ml.ui.PeopleScreen
import app.inphotomaniak.ml.ui.PersonClusterUi
import app.inphotomaniak.ml.ui.PlacesMapScreen
import app.inphotomaniak.ml.ui.SearchScreen
import app.inphotomaniak.ml.ui.UndoHistoryUi
import app.inphotomaniak.ml.ui.hasAnyOutdated
import app.inphotomaniak.ml.vector.SearchQuery
import kotlinx.coroutines.launch
import java.time.LocalDate

@OptIn(ExperimentalMaterial3Api::class)
@Composable fun GalleryApp(model: GalleryModel = viewModel()) {
    val s by model.state.collectAsStateWithLifecycle()
    LaunchedEffect(model) { model.updates.checkAutomatically() }
    GalleryContent(s,model)
    UpdateDownloadPreference(model.updates)
    UpdateNotice(model.updates)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable internal fun GalleryContent(s: GalleryState,model: GalleryModel) {
    var selected by rememberSaveable { mutableStateOf<String?>(null) }
    if(!s.ready) { Box(Modifier.fillMaxSize(),contentAlignment=Alignment.Center) { CircularProgressIndicator() }; return }
    if(s.account==null) { Login(s,model); return }
    val grid = rememberLazyGridState()
    val mlState by model.mlState.collectAsStateWithLifecycle()
    val mlViewerReq by model.mlViewerRequest.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    val context = androidx.compose.ui.platform.LocalContext.current
    androidx.lifecycle.compose.LifecycleEventEffect(androidx.lifecycle.Lifecycle.Event.ON_RESUME) { model.syncCollections() }
    val current = selected
    // Freeze the ordering during a viewing session while indexing updates the timeline.
    val visible=s.visibleAssets()
    val viewerAssets = remember(current) { visible }
    // Hoisted Search filters so People/Places/Unlocated navigation pre-applies and searches immediately.
    var searchQueryText by rememberSaveable { mutableStateOf("") }
    var searchSelectedPersons by remember { mutableStateOf<List<PersonClusterUi>>(emptyList()) }
    var searchSelectedPlace by remember { mutableStateOf<PlaceSummary?>(null) }
    var searchUnlocatedOnly by rememberSaveable { mutableStateOf(false) }
    var searchResults by remember { mutableStateOf<List<String>>(emptyList()) }
    var searchRequestId by remember { mutableIntStateOf(0) }
    val triggerSearch: () -> Unit = { searchRequestId++ }
    LaunchedEffect(searchRequestId, mlState.mlEnabled) {
        if (!mlState.mlEnabled) {
            searchResults = emptyList()
        } else if (searchRequestId > 0) {
            val page = runCatching {
                model.mlRuntime.semanticSearchEngine.search(
                    SearchQuery(
                        text = searchQueryText.takeIf { it.isNotBlank() },
                        personClusterIds = searchSelectedPersons.map { it.clusterId }.toSet(),
                        geonameId = searchSelectedPlace?.geonameId,
                        unlocatedOnly = searchUnlocatedOnly,
                    ),
                )
            }.getOrNull()
            searchResults = page?.fileIds.orEmpty()
        }
    }
    val photoThumbnail: @Composable (String, Modifier) -> Unit = { fileId, mod ->
        val asset = remember(fileId, s.assets) { s.assets.firstOrNull { it.entry.collectionId() == fileId } }
        if (asset != null) {
            Photo(asset, model, mod, ContentScale.Crop)
        } else {
            Surface(
                modifier = mod,
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                shape = MaterialTheme.shapes.small,
            ) {
                Box(Modifier.fillMaxSize().padding(8.dp), contentAlignment = Alignment.Center) {
                    Text(fileId, style = MaterialTheme.typography.labelSmall, maxLines = 2)
                }
            }
        }
    }
    mlViewerReq?.let { (fileIds, startIdx) ->
        val targetId = fileIds.getOrNull(startIdx)
        val mapped = remember(fileIds, s.assets) {
            fileIds.mapNotNull { id -> s.assets.firstOrNull { it.entry.collectionId() == id } }
        }
        if (mapped.isNotEmpty()) {
            val mappedIdx = mapped.indexOfFirst { it.entry.collectionId() == targetId }.coerceAtLeast(0)
            Viewer(mapped, mappedIdx, model) { model.consumeMlViewerRequest() }
            return
        } else {
            LaunchedEffect(fileIds) { model.consumeMlViewerRequest() }
        }
    }
    if(current != null && viewerAssets.any { it.entry.path==current }) {
        Viewer(viewerAssets,viewerAssets.indexOfFirst { it.entry.path==current },model) { selected=null }; return
    }
    androidx.activity.compose.BackHandler(s.screen=="timeline" && s.collectionView!="all") { model.screen("collections") }
    Scaffold(
        topBar={ TopAppBar(title={ Text(stringResource(R.string.app_name),fontWeight=FontWeight.Bold) }, actions={
            IconButton(onClick={ model.screen("folders") }) {
                Icon(Icons.Outlined.Folder, stringResource(R.string.folders))
            }
            CastButton(model.casting)
            LibraryScanButton(s,onPause=model::stop,onResume=model::refresh)
        }) },
        bottomBar={ Column { CastControls(model.casting); NavigationBar {
            listOf(
                Triple("timeline", stringResource(R.string.photos), Icons.Outlined.PhotoLibrary),
                Triple("search", "Search", Icons.Outlined.Search),
                Triple("discover", "Discover", Icons.Outlined.AutoAwesome),
                Triple("collections", stringResource(R.string.collections), Icons.Outlined.CollectionsBookmark),
                Triple("settings", stringResource(R.string.settings), Icons.Outlined.Settings),
            ).forEach { (key,label,icon) ->
                NavigationBarItem(
                    selected = s.screen == key,
                    onClick = { if (key == "timeline") model.collectionView("all") else model.screen(key) },
                    icon = { Icon(icon, label) },
                    label = {
                        Text(
                            label,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            style = MaterialTheme.typography.labelSmall,
                        )
                    },
                )
            }
        } } }
    ) { padding -> Column(Modifier.padding(padding).fillMaxSize()) {
        if(s.busy || s.scanning) LinearProgressIndicator(Modifier.fillMaxWidth())
        if(s.progress.isNotBlank()) Text(s.progress,Modifier.padding(horizontal=20.dp,vertical=6.dp),style=MaterialTheme.typography.labelMedium)
        s.error?.let { ErrorCard(it,model::clearError) }
        if(s.syncError!=null && s.screen!="settings") TextButton(onClick={model.screen("settings")}) { Text(stringResource(R.string.collection_sync_problem)) }
        when(s.screen) {
            "folders" -> FolderScreen(s,model)
            "settings" -> SettingsScreen(s,model)
            "collections" -> CollectionsScreen(s,model)
            "ml_settings" -> {
                LaunchedEffect(Unit) { model.refreshMlState() }
                val cm = remember(context) { context.getSystemService(android.content.Context.CONNECTIVITY_SERVICE) as? android.net.ConnectivityManager }
                val isMetered = remember(mlState) { cm?.isActiveNetworkMetered ?: false }
                val indexNowPermissionLauncher = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestPermission(),
                ) {
                    model.mlRuntime.orchestrator.startIndexNow(allowMetered = false)
                    model.refreshMlState()
                }
                val startIndexNowWithPermission: () -> Unit = {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                    ) {
                        indexNowPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    } else {
                        model.mlRuntime.orchestrator.startIndexNow(allowMetered = false)
                        model.refreshMlState()
                    }
                }
                MlSettingsScreen(
                    state = mlState,
                    freeStorageBytes = model.mlRuntime.freeStorageBytes(),
                    isMeteredConnection = isMetered,
                    onToggleMlEnabled = { model.setMlEnabled(it) },
                    onDismissKeystoreNotice = { model.dismissKeystoreResetNotice() },
                    onDownloadPack = { packId: ModelPackId, allowMetered: Boolean ->
                        scope.launch {
                            model.mlRuntime.modelManager.downloadPack(packId, allowMetered)
                            model.refreshMlState()
                        }
                    },
                    onPausePack = { model.mlRuntime.modelManager.pauseDownload(it); model.refreshMlState() },
                    onCancelPack = { model.mlRuntime.modelManager.cancelDownload(it); model.refreshMlState() },
                    onDeletePack = { packId ->
                        scope.launch {
                            model.mlRuntime.modelManager.deletePack(packId)
                            model.refreshMlState()
                        }
                    },
                    onReindexPack = { packId ->
                        scope.launch {
                            model.mlRuntime.modelManager.commitUpgradeAndReindex(packId)
                            startIndexNowWithPermission()
                        }
                    },
                    onIndexNow = startIndexNowWithPermission,
                    onPauseIndexing = {
                        model.mlRuntime.orchestrator.pauseManually()
                        model.refreshMlState()
                    },
                    onClearMlIndex = {
                        scope.launch {
                            model.mlRuntime.orchestrator.clearMlIndex()
                            model.refreshMlState()
                        }
                    },
                    onOpenMapTiles = { model.screen("places_map") },
                    onOpenMutedMemories = { model.screen("muted_memories") },
                    onOpenLicenses = { model.screen("licenses") },
                    onBack = { model.screen("settings") },
                )
            }
            "search" -> {
                var availablePersons by remember { mutableStateOf<List<PersonClusterUi>>(emptyList()) }
                var availablePlaces by remember { mutableStateOf<List<PlaceSummary>>(emptyList()) }
                LaunchedEffect(mlState.mlEnabled) {
                    model.refreshMlState()
                    if (mlState.mlEnabled) {
                        availablePersons = runCatching { model.mlRuntime.loadPeopleUi(includeHidden = false) }.getOrDefault(emptyList())
                        availablePlaces = runCatching { model.mlRuntime.loadOfflinePlaces() }.getOrDefault(emptyList())
                    }
                }
                SearchScreen(
                    mlEnabled = mlState.mlEnabled,
                    queryText = searchQueryText,
                    selectedPersons = searchSelectedPersons,
                    availablePersons = availablePersons,
                    selectedPlace = searchSelectedPlace,
                    availablePlaces = availablePlaces,
                    resultFileIds = searchResults,
                    indexedCount = mlState.indexedCount,
                    totalCount = mlState.totalEligibleCount,
                    showUpgradeBanner = hasAnyOutdated(mlState.outdatedFlags),
                    onQueryChange = { searchQueryText = it },
                    onTogglePersonChip = { person ->
                        searchSelectedPersons = if (searchSelectedPersons.any { it.clusterId == person.clusterId }) {
                            searchSelectedPersons.filterNot { it.clusterId == person.clusterId }
                        } else {
                            searchSelectedPersons + person
                        }
                        triggerSearch()
                    },
                    onSelectPlaceChip = { place ->
                        searchSelectedPlace = place
                        if (place != null) searchUnlocatedOnly = false
                        triggerSearch()
                    },
                    onSearchSubmit = triggerSearch,
                    onReindexClick = { model.screen("ml_settings") },
                    onOpenPeople = { model.screen("people") },
                    onOpenPlacesMap = { model.screen("places_map") },
                    onOpenMlSettings = { model.screen("ml_settings") },
                    onOpenPhoto = { ids, idx -> model.onMlOpenPhotoViewer(ids, idx) },
                    unlocatedOnly = searchUnlocatedOnly,
                    onClearUnlocated = {
                        searchUnlocatedOnly = false
                        triggerSearch()
                    },
                    thumbnailContent = photoThumbnail,
                )
            }
            "people" -> {
                var clusters by remember { mutableStateOf<List<PersonClusterUi>>(emptyList()) }
                var undoOp by remember { mutableStateOf<UndoHistoryUi?>(null) }
                var conflictMessage by remember { mutableStateOf<String?>(null) }
                val reloadPeople: () -> Unit = {
                    scope.launch {
                        clusters = runCatching { model.mlRuntime.loadPeopleUi() }.getOrDefault(emptyList())
                        undoOp = runCatching { model.mlRuntime.loadLastUndoOp() }.getOrNull()
                    }
                }
                LaunchedEffect(Unit) { reloadPeople() }
                PeopleScreen(
                    clusters = clusters,
                    minFacesThreshold = mlState.minFacesThreshold,
                    lastUndoOp = undoOp,
                    undoConflictMessage = conflictMessage,
                    showUpgradeBanner = hasAnyOutdated(mlState.outdatedFlags),
                    onReindexClick = { model.screen("ml_settings") },
                    onRenameCluster = { id, name ->
                        scope.launch {
                            runCatching { model.mlRuntime.faceClusterEngine.renameCluster(id, name) }
                            reloadPeople()
                        }
                    },
                    onMergeClusters = { src, dst ->
                        scope.launch {
                            runCatching { model.mlRuntime.faceClusterEngine.mergeClusters(src, dst) }
                            reloadPeople()
                        }
                    },
                    onToggleHidden = { id, hidden ->
                        scope.launch {
                            runCatching { model.mlRuntime.faceClusterEngine.setClustersHidden(setOf(id), hidden) }
                            reloadPeople()
                        }
                    },
                    onTogglePinned = { id, pinned ->
                        scope.launch {
                            runCatching { model.mlRuntime.faceClusterEngine.setClusterPinned(id, pinned) }
                            reloadPeople()
                        }
                    },
                    onUndoLast = { opId ->
                        scope.launch {
                            when (val result = runCatching { model.mlRuntime.faceClusterEngine.undoOperation(opId) }.getOrNull()) {
                                is app.inphotomaniak.ml.face.UndoResult.Conflict -> {
                                    conflictMessage = "Undo blocked by ${result.blockingOpIds.size} newer change(s)."
                                }
                                else -> conflictMessage = null
                            }
                            reloadPeople()
                        }
                    },
                    onDismissConflict = { conflictMessage = null },
                    onSelectCluster = { cluster ->
                        searchSelectedPersons = listOf(cluster)
                        searchSelectedPlace = null
                        searchUnlocatedOnly = false
                        model.screen("search")
                        triggerSearch()
                    },
                    onBack = { model.screen("search") },
                )
            }
            "places_map" -> {
                var places by remember { mutableStateOf<List<PlaceSummary>>(emptyList()) }
                var pins by remember { mutableStateOf<List<app.inphotomaniak.ml.geo.MapPhotoPin>>(emptyList()) }
                var unlocatedCount by remember { mutableIntStateOf(0) }
                var styleError by remember { mutableStateOf<String?>(null) }
                LaunchedEffect(mlState.mlEnabled) {
                    places = runCatching { model.mlRuntime.loadOfflinePlaces() }.getOrDefault(emptyList())
                    pins = runCatching { model.mlRuntime.loadMapPins() }.getOrDefault(emptyList())
                    unlocatedCount = runCatching { model.mlRuntime.loadUnlocatedCount() }.getOrDefault(0)
                }
                PlacesMapScreen(
                    mapTilesEnabled = mlState.mapTilesEnabled,
                    mapStyleUrl = mlState.mapStyleUrl,
                    styleValidationError = styleError,
                    places = places,
                    pins = pins,
                    unlocatedCount = unlocatedCount,
                    onEnableMapTiles = {
                        styleError = null
                        model.setMapTilesEnabled(true)
                    },
                    onStayOffline = {
                        model.setMapTilesEnabled(false)
                    },
                    onApplyStyleUrl = { candidateUrl ->
                        scope.launch {
                            when (val res = model.mlRuntime.mapStyleValidator.validate(candidateUrl)) {
                                is StyleValidationResult.Valid -> {
                                    styleError = null
                                    model.setMapStyleUrl(res.styleUrl)
                                }
                                is StyleValidationResult.Invalid -> {
                                    styleError = res.reason
                                }
                            }
                        }
                    },
                    onSelectPlace = { place ->
                        searchSelectedPlace = place
                        searchUnlocatedOnly = false
                        model.screen("search")
                        triggerSearch()
                    },
                    onOpenUnlocated = {
                        searchSelectedPlace = null
                        searchUnlocatedOnly = true
                        model.screen("search")
                        triggerSearch()
                    },
                    onOpenClusterPhotos = { ids, idx -> model.onMlOpenPhotoViewer(ids, idx) },
                    onBack = { model.screen("search") },
                    mapLibreHttp = model.mlRuntime.mapLibreHttp,
                    onRegisterUnmounter = { cb -> model.mlRuntime.registerMapViewUnmounter(cb) },
                    thumbnailContent = photoThumbnail,
                )
            }
            "discover" -> {
                var cards by remember { mutableStateOf<List<MemoryCard>>(emptyList()) }
                var cardPeople by remember { mutableStateOf<Map<String, List<ClusterOption>>>(emptyMap()) }
                val reloadCards: () -> Unit = {
                    scope.launch {
                        val loaded = if (mlState.mlEnabled && mlState.memoriesEnabled) {
                            runCatching {
                                model.mlRuntime.memoryGenerator.buildDiscoverFeed(
                                    todayLocalDate = LocalDate.now(),
                                    archivedFileIds = model.mlHostBridge.getArchivedFileIds(),
                                )
                            }.getOrDefault(emptyList())
                        } else {
                            emptyList()
                        }
                        cards = loaded
                        cardPeople = if (loaded.isNotEmpty()) {
                            runCatching { model.mlRuntime.loadCardPeople(loaded) }.getOrDefault(emptyMap())
                        } else {
                            emptyMap()
                        }
                    }
                }
                LaunchedEffect(mlState.mlEnabled, mlState.memoriesEnabled) {
                    model.refreshMlState()
                    reloadCards()
                }
                DiscoverScreen(
                    mlEnabled = mlState.mlEnabled,
                    memoriesEnabled = mlState.memoriesEnabled,
                    cards = cards,
                    cardPeople = cardPeople,
                    showUpgradeBanner = hasAnyOutdated(mlState.outdatedFlags),
                    onReindexClick = { model.screen("ml_settings") },
                    onOpenMlSettings = { model.screen("ml_settings") },
                    onOpenMutedMemories = { model.screen("muted_memories") },
                    onOpenMemoryPhotos = { ids, idx -> model.onMlOpenPhotoViewer(ids, idx) },
                    onHideMemory = { id, label ->
                        scope.launch {
                            runCatching { model.mlRuntime.memoryMuteRepository.hideMemory(id, label) }
                            reloadCards()
                        }
                    },
                    onSetPersonMute = { clusterId, mode: PersonMuteMode ->
                        scope.launch {
                            runCatching { model.mlRuntime.memoryMuteRepository.setPersonMuteMode(clusterId, mode) }
                            reloadCards()
                        }
                    },
                    onMuteDateRange = { startIso, endIso, label ->
                        scope.launch {
                            runCatching { model.mlRuntime.memoryMuteRepository.muteDateRange(startIso, endIso, label) }
                            reloadCards()
                        }
                    },
                )
            }
            "muted_memories" -> {
                var mutes by remember { mutableStateOf<List<MutedItem>>(emptyList()) }
                val reloadMutes: () -> Unit = {
                    scope.launch {
                        mutes = runCatching { model.mlRuntime.memoryMuteRepository.listMutes() }.getOrDefault(emptyList())
                    }
                }
                LaunchedEffect(Unit) { reloadMutes() }
                MutedMemoriesScreen(
                    items = mutes,
                    onUnmutePerson = { clusterId ->
                        scope.launch {
                            runCatching { model.mlRuntime.memoryMuteRepository.unmutePerson(clusterId) }
                            reloadMutes()
                        }
                    },
                    onUnmuteMemoryOrDate = { muteId ->
                        scope.launch {
                            runCatching { model.mlRuntime.memoryMuteRepository.unmuteMemoryOrDate(muteId) }
                            reloadMutes()
                        }
                    },
                    onBack = { model.screen("settings") },
                )
            }
            "licenses" -> LicensesAttributionScreen(onBack = { model.screen("settings") })
            else -> key(s.collectionView,s.albumId) { Timeline(s.copy(assets=visible),model,grid) { selected=it.entry.path } }
        }
    } }
}

@Composable internal fun LibraryScanButton(s: GalleryState,onPause: () -> Unit,onResume: () -> Unit) {
    if(s.scanning && s.readingDates) IconButton(onClick=onResume) {
        Icon(Icons.Outlined.Refresh,stringResource(R.string.refresh_library))
    }
    when {
        !s.initialScanComplete && s.scanning -> IconButton(onClick=onPause) {
            Icon(Icons.Outlined.Pause,stringResource(R.string.pause_initial_scan))
        }
        !s.initialScanComplete -> IconButton(onClick=onResume,enabled=s.rules.included.isNotEmpty() && !s.busy) {
            Icon(Icons.Outlined.PlayArrow,stringResource(R.string.resume_initial_scan))
        }
        s.scanning -> IconButton(onClick=onPause) { Icon(Icons.Outlined.Stop,stringResource(R.string.stop_scan)) }
        else -> IconButton(onClick=onResume,enabled=s.rules.included.isNotEmpty() && !s.busy) {
            Icon(Icons.Outlined.Refresh,stringResource(R.string.refresh_library))
        }
    }
}
