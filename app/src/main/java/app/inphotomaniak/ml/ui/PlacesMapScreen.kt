package app.inphotomaniak.ml.ui

import android.content.Context
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.LocationOn
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import app.inphotomaniak.ml.geo.MapPhotoPin
import app.inphotomaniak.ml.geo.PlaceSummary
import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.OkHttpClient
import org.maplibre.android.MapLibre
import org.maplibre.android.maps.MapView
import org.maplibre.android.maps.Style
import org.maplibre.android.module.http.HttpRequestUtil
import org.maplibre.android.offline.OfflineManager
import org.maplibre.android.style.expressions.Expression
import org.maplibre.android.style.layers.CircleLayer
import org.maplibre.android.style.layers.PropertyFactory
import org.maplibre.android.style.layers.SymbolLayer
import org.maplibre.android.style.sources.GeoJsonOptions
import org.maplibre.android.style.sources.GeoJsonSource
import org.maplibre.geojson.Feature
import org.maplibre.geojson.FeatureCollection
import org.maplibre.geojson.Point
import kotlin.coroutines.resume

/**
 * Enforces the exact MapLibre initialization order required by ERRORS.md #3:
 *   1. MapLibre.getInstance(context) FIRST
 *   2. HttpRequestUtil.setOkHttpClient(mapLibreHttp) SECOND
 *   3. OfflineManager.getInstance(context).setMaximumAmbientCacheSize(50 MiB, ...)
 */
object MapLibreInitializer {
    const val MAX_AMBIENT_CACHE_BYTES: Long = 50L * 1024L * 1024L
    const val CLUSTER_RADIUS_DP: Int = 50
    const val CLUSTER_MAX_ZOOM: Int = 14

    @Volatile
    var initialized: Boolean = false
        private set

    private val lock = Any()

    fun ensureInitialized(context: Context, mapLibreHttp: OkHttpClient) {
        synchronized(lock) {
            // 1. MUST call MapLibre.getInstance(context) FIRST.
            MapLibre.getInstance(context.applicationContext)
            // 2. THEN attach hardened OkHttpClient (blocks http://, *.tile.openstreetmap.org, redirects).
            HttpRequestUtil.setOkHttpClient(mapLibreHttp)
            // 3. THEN cap ambient cache at 50 MB before any MapView requests tiles.
            if (!initialized) {
                runCatching {
                    OfflineManager.getInstance(context.applicationContext)
                        .setMaximumAmbientCacheSize(MAX_AMBIENT_CACHE_BYTES, null)
                }
                initialized = true
            }
        }
    }

    suspend fun clearAmbientCacheIfInitialized(context: Context) {
        if (!initialized) return
        suspendCancellableCoroutine { cont ->
            runCatching {
                OfflineManager.getInstance(context.applicationContext).clearAmbientCache(
                    object : OfflineManager.FileSourceCallback {
                        override fun onSuccess() {
                            if (cont.isActive) cont.resume(Unit)
                        }

                        override fun onError(message: String) {
                            if (cont.isActive) cont.resume(Unit)
                        }
                    },
                )
            }.onFailure {
                if (cont.isActive) cont.resume(Unit)
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun PlacesMapScreen(
    mapTilesEnabled: Boolean,
    mapStyleUrl: String,
    styleValidationError: String?,
    places: List<PlaceSummary>,
    pins: List<MapPhotoPin>,
    unlocatedCount: Int,
    onEnableMapTiles: () -> Unit,
    onStayOffline: () -> Unit,
    onApplyStyleUrl: (String) -> Unit,
    onSelectPlace: (PlaceSummary) -> Unit,
    onOpenUnlocated: () -> Unit,
    onOpenClusterPhotos: (fileIds: List<String>, startIndex: Int) -> Unit,
    onBack: () -> Unit,
    mapLibreHttp: OkHttpClient? = null,
    onRegisterUnmounter: (((() -> Unit)?) -> Unit)? = null,
    selectedClusterFileIdsInitial: List<String>? = null,
    showConsentSheetInitial: Boolean = !mapTilesEnabled,
    thumbnailContent: (@Composable (fileId: String, modifier: Modifier) -> Unit)? = null,
    mapContentOverride: (@Composable (pins: List<MapPhotoPin>, onClusterClick: (List<String>) -> Unit) -> Unit)? = null,
) {
    var showConsentSheet by remember(mapTilesEnabled, showConsentSheetInitial) {
        mutableStateOf(showConsentSheetInitial && !mapTilesEnabled)
    }
    var customStyleInput by remember(mapStyleUrl) { mutableStateOf(mapStyleUrl) }
    var clusterFileIds by remember { mutableStateOf<List<String>?>(selectedClusterFileIdsInitial) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .systemBarsPadding(),
    ) {
        TopAppBar(
            title = { Text("Places & Map") },
            navigationIcon = {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier
                        .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                        .semantics { contentDescription = "Back from Places and Map" },
                ) {
                    Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back")
                }
            },
        )
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                AssistChip(
                    onClick = onOpenUnlocated,
                    leadingIcon = { Icon(Icons.Outlined.LocationOn, contentDescription = null) },
                    label = { Text("$unlocatedCount photos without location") },
                    modifier = Modifier
                        .heightIn(min = 48.dp)
                        .semantics { contentDescription = "$unlocatedCount photos without location" },
                )
                if (!mapTilesEnabled) {
                    OutlinedButton(
                        onClick = { showConsentSheet = true },
                        modifier = Modifier.heightIn(min = 48.dp),
                    ) {
                        Text("Map Tiles")
                    }
                }
            }

            if (mapTilesEnabled) {
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    FilterChip(
                        selected = mapStyleUrl == MlUiState.DEFAULT_MAP_STYLE_URL,
                        onClick = {
                            customStyleInput = MlUiState.DEFAULT_MAP_STYLE_URL
                            onApplyStyleUrl(MlUiState.DEFAULT_MAP_STYLE_URL)
                        },
                        label = { Text("OpenFreeMap Liberty") },
                        modifier = Modifier.heightIn(min = 48.dp),
                    )
                    FilterChip(
                        selected = mapStyleUrl == MlUiState.OPEN_FREE_MAP_BRIGHT_URL,
                        onClick = {
                            customStyleInput = MlUiState.OPEN_FREE_MAP_BRIGHT_URL
                            onApplyStyleUrl(MlUiState.OPEN_FREE_MAP_BRIGHT_URL)
                        },
                        label = { Text("OpenFreeMap Bright") },
                        modifier = Modifier.heightIn(min = 48.dp),
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedTextField(
                        value = customStyleInput,
                        onValueChange = { customStyleInput = it },
                        label = { Text("Custom HTTPS style URL") },
                        singleLine = true,
                        isError = styleValidationError != null,
                        modifier = Modifier.weight(1f),
                    )
                    Button(
                        onClick = { onApplyStyleUrl(customStyleInput.trim()) },
                        modifier = Modifier.heightIn(min = 48.dp),
                    ) {
                        Text("Apply")
                    }
                }
                if (styleValidationError != null) {
                    Text(
                        text = styleValidationError,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                ) {
                    if (mapContentOverride != null) {
                        mapContentOverride(pins) { tapped -> clusterFileIds = tapped }
                    } else if (mapLibreHttp != null) {
                        MapLibreContainer(
                            styleUrl = mapStyleUrl,
                            pins = pins,
                            mapLibreHttp = mapLibreHttp,
                            onRegisterUnmounter = onRegisterUnmounter,
                            onClusterClick = { tapped -> clusterFileIds = tapped },
                        )
                    } else {
                        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                            Text("Map view ready (${pins.size} pins)")
                        }
                    }
                }
            } else {
                // Offline Places list (zero network requests).
                if (places.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = "No offline places indexed yet.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                } else {
                    LazyColumn(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        items(places, key = { it.geonameId }) { place ->
                            Card(
                                onClick = { onSelectPlace(place) },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = 64.dp),
                                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(16.dp),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text(
                                            text = place.cityName,
                                            style = MaterialTheme.typography.titleMedium,
                                            fontWeight = FontWeight.SemiBold,
                                        )
                                        Text(
                                            text = place.countryName,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Text(
                                        text = "${place.photoCount} photos",
                                        style = MaterialTheme.typography.labelLarge,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (showConsentSheet) {
        ModalBottomSheet(onDismissRequest = {
            showConsentSheet = false
            onStayOffline()
        }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp)
                    .padding(bottom = 32.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    text = "Enable online map tiles?",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    text = "Map tiles are fetched over HTTPS from OpenFreeMap (or your custom VersaTiles/Protomaps URL) only when you opt in. Your photo coordinates are never sent to PhotoManiak servers. Map data © OpenStreetMap contributors (ODbL).",
                    style = MaterialTheme.typography.bodyMedium,
                )
                Button(
                    onClick = {
                        showConsentSheet = false
                        onEnableMapTiles()
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp),
                ) {
                    Text("Enable Map Tiles")
                }
                OutlinedButton(
                    onClick = {
                        showConsentSheet = false
                        onStayOffline()
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp),
                ) {
                    Text("Stay Offline (Places List)")
                }
            }
        }
    }

    clusterFileIds?.let { ids ->
        ModalBottomSheet(onDismissRequest = { clusterFileIds = null }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp)
                    .padding(bottom = 32.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text(
                    text = "${ids.size} photos at this location",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.SemiBold,
                )
                if (thumbnailContent != null) {
                    LazyVerticalGrid(
                        columns = GridCells.Adaptive(minSize = 96.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 360.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        itemsIndexed(ids, key = { idx, fileId -> "$idx:$fileId" }) { idx, fileId ->
                            thumbnailContent(
                                fileId,
                                Modifier
                                    .fillMaxWidth()
                                    .aspectRatio(1f)
                                    .semantics { contentDescription = "Open photo $fileId" }
                                    .clickable {
                                        clusterFileIds = null
                                        onOpenClusterPhotos(ids, idx)
                                    },
                            )
                        }
                    }
                } else {
                    ids.take(20).forEachIndexed { idx, fileId ->
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp)
                                .clickable {
                                    clusterFileIds = null
                                    onOpenClusterPhotos(ids, idx)
                                },
                        ) {
                            Text(
                                text = fileId,
                                modifier = Modifier.padding(14.dp),
                                style = MaterialTheme.typography.bodyMedium,
                            )
                        }
                    }
                }
            }
        }
    }
}

private const val PHOTO_PINS_SOURCE_ID = "photo-pins"
private const val PHOTO_CLUSTERS_LAYER_ID = "photo-clusters"
private const val PHOTO_CLUSTER_COUNT_LAYER_ID = "photo-cluster-count"
private const val PHOTO_SINGLE_PIN_LAYER_ID = "photo-single-pin"

private fun attachPhotoPinsSourceAndLayers(style: Style, pins: List<MapPhotoPin>) {
    val features = pins.map { pin ->
        Feature.fromGeometry(Point.fromLngLat(pin.lon, pin.lat)).apply {
            addStringProperty("file_id", pin.fileId)
        }
    }
    val collection = FeatureCollection.fromFeatures(features)
    val existingSource = style.getSourceAs<GeoJsonSource>(PHOTO_PINS_SOURCE_ID)
    if (existingSource != null) {
        existingSource.setGeoJson(collection)
    } else {
        val sourceOptions = GeoJsonOptions()
            .withCluster(true)
            .withClusterRadius(MapLibreInitializer.CLUSTER_RADIUS_DP)
            .withClusterMaxZoom(MapLibreInitializer.CLUSTER_MAX_ZOOM)
        style.addSource(GeoJsonSource(PHOTO_PINS_SOURCE_ID, collection, sourceOptions))
    }
    if (style.getLayer(PHOTO_CLUSTERS_LAYER_ID) == null) {
        style.addLayer(
            CircleLayer(PHOTO_CLUSTERS_LAYER_ID, PHOTO_PINS_SOURCE_ID).withProperties(
                PropertyFactory.circleRadius(18f),
                PropertyFactory.circleColor("#1B5E20"),
            ).withFilter(Expression.has("point_count")),
        )
    }
    if (style.getLayer(PHOTO_CLUSTER_COUNT_LAYER_ID) == null) {
        style.addLayer(
            SymbolLayer(PHOTO_CLUSTER_COUNT_LAYER_ID, PHOTO_PINS_SOURCE_ID).withProperties(
                PropertyFactory.textField(Expression.get("point_count_abbreviated")),
                PropertyFactory.textColor("#FFFFFF"),
                PropertyFactory.textSize(12f),
            ).withFilter(Expression.has("point_count")),
        )
    }
    if (style.getLayer(PHOTO_SINGLE_PIN_LAYER_ID) == null) {
        style.addLayer(
            CircleLayer(PHOTO_SINGLE_PIN_LAYER_ID, PHOTO_PINS_SOURCE_ID).withProperties(
                PropertyFactory.circleRadius(8f),
                PropertyFactory.circleColor("#2E7D32"),
            ).withFilter(Expression.not(Expression.has("point_count"))),
        )
    }
}

@Composable
private fun MapLibreContainer(
    styleUrl: String,
    pins: List<MapPhotoPin>,
    mapLibreHttp: OkHttpClient,
    onRegisterUnmounter: (((() -> Unit)?) -> Unit)?,
    onClusterClick: (List<String>) -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val currentPins by rememberUpdatedState(pins)
    val currentOnClusterClick by rememberUpdatedState(onClusterClick)
    var lastRequestedStyleUrl by remember { mutableStateOf<String?>(null) }
    val mapView = remember(context) {
        MapLibreInitializer.ensureInitialized(context, mapLibreHttp)
        MapView(context)
    }

    DisposableEffect(mapView, lifecycleOwner) {
        val tornDown = java.util.concurrent.atomic.AtomicBoolean(false)
        val tearDown: () -> Unit = {
            if (tornDown.compareAndSet(false, true)) {
                runCatching {
                    mapView.onPause()
                    mapView.onStop()
                    mapView.onDestroy()
                }
            }
        }
        onRegisterUnmounter?.invoke(tearDown)
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_START -> if (!tornDown.get()) mapView.onStart()
                Lifecycle.Event.ON_RESUME -> if (!tornDown.get()) mapView.onResume()
                Lifecycle.Event.ON_PAUSE -> if (!tornDown.get()) mapView.onPause()
                Lifecycle.Event.ON_STOP -> if (!tornDown.get()) mapView.onStop()
                Lifecycle.Event.ON_DESTROY -> tearDown()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            onRegisterUnmounter?.invoke(null)
            lifecycleOwner.lifecycle.removeObserver(observer)
            tearDown()
        }
    }

    AndroidView(
        factory = {
            mapView.apply {
                lastRequestedStyleUrl = styleUrl
                getMapAsync { map ->
                    map.setStyle(Style.Builder().fromUri(styleUrl)) { style ->
                        attachPhotoPinsSourceAndLayers(style, currentPins)
                    }
                    map.addOnMapClickListener { latLng ->
                        val point = map.projection.toScreenLocation(latLng)
                        val features = map.queryRenderedFeatures(
                            point,
                            PHOTO_CLUSTERS_LAYER_ID,
                            PHOTO_SINGLE_PIN_LAYER_ID,
                        )
                        if (features.isEmpty()) return@addOnMapClickListener false
                        val clusterFeature = features.firstOrNull {
                            it.hasProperty("point_count") || it.hasProperty("cluster_id")
                        }
                        if (clusterFeature != null) {
                            val source = map.style?.getSourceAs<GeoJsonSource>(PHOTO_PINS_SOURCE_ID)
                            val count = clusterFeature.getNumberProperty("point_count")
                                ?.toLong()
                                ?.coerceIn(1L, 1000L)
                                ?: 1000L
                            val leafIds = runCatching {
                                source?.getClusterLeaves(clusterFeature, count, 0L)
                                    ?.features()
                                    ?.mapNotNull { it.getStringProperty("file_id") }
                                    .orEmpty()
                            }.getOrDefault(emptyList())
                            if (leafIds.isNotEmpty()) {
                                currentOnClusterClick(leafIds)
                            }
                            true
                        } else {
                            val singleIds = features.mapNotNull { it.getStringProperty("file_id") }
                            if (singleIds.isNotEmpty()) {
                                currentOnClusterClick(singleIds)
                            }
                            true
                        }
                    }
                }
            }
        },
        update = { view ->
            view.getMapAsync { map ->
                if (lastRequestedStyleUrl != styleUrl) {
                    lastRequestedStyleUrl = styleUrl
                    map.setStyle(Style.Builder().fromUri(styleUrl)) { style ->
                        attachPhotoPinsSourceAndLayers(style, currentPins)
                    }
                } else {
                    map.style?.let { style ->
                        attachPhotoPinsSourceAndLayers(style, currentPins)
                    }
                }
            }
        },
        modifier = Modifier.fillMaxSize(),
    )
}
