package app.inphotomaniak

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.PhotoFaceChip
import app.inphotomaniak.ml.host.PhotoMlInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable internal fun PhotoInfoSheet(
    asset: Asset,
    model: GalleryModel,
    mlInfo: PhotoMlInfo? = null,
    onDismiss: ()->Unit,
) {
    var tags by remember(asset.entry) { mutableStateOf<Map<String,String>?>(null) }
    var failed by remember(asset.entry) { mutableStateOf(false) }
    var resolvedMlInfo by remember(asset.entry, mlInfo) { mutableStateOf(mlInfo) }
    var isGeoPackInstalled by remember(asset.entry) { mutableStateOf(false) }
    var mlReloadTick by remember(asset.entry) { mutableIntStateOf(0) }
    val scope = rememberCoroutineScope()
    LaunchedEffect(asset.entry) {
        try { tags=withContext(Dispatchers.IO) { MediaReader.tags(requireNotNull(model.driveClient),asset.entry) } }
        catch(e: CancellationException) { throw e }
        catch(e: Exception) { failed=true }
    }
    LaunchedEffect(asset.entry, mlInfo, mlReloadTick) {
        isGeoPackInstalled = withContext(Dispatchers.IO) {
            runCatching {
                model.mlRuntime.modelManager.installedFile(ModelArtifactId.GEONAMES_CITIES5000_DB) != null
            }.getOrDefault(false)
        }
        if (mlInfo == null) {
            resolvedMlInfo = withContext(Dispatchers.IO) {
                runCatching {
                    model.mlRuntime.loadPhotoMlInfo(
                        fileId = asset.entry.collectionId(),
                        onReassign = { faceId, targetClusterId ->
                            scope.launch(Dispatchers.IO) {
                                runCatching { model.mlRuntime.faceClusterEngine.reassignFace(faceId, targetClusterId) }
                                mlReloadTick++
                            }
                        },
                        onSplit = { faceId ->
                            scope.launch(Dispatchers.IO) {
                                runCatching { model.mlRuntime.faceClusterEngine.reassignFace(faceId, null) }
                                mlReloadTick++
                            }
                        },
                        onHideFace = { faceId ->
                            scope.launch(Dispatchers.IO) {
                                runCatching { model.mlRuntime.faceClusterEngine.hideFace(faceId, true) }
                                mlReloadTick++
                            }
                        },
                    )
                }.getOrNull()
            }
        }
    }
    PhotoInfoSheetContent(
        asset = asset,
        tags = tags,
        failed = failed,
        mlInfo = resolvedMlInfo,
        isGeoPackInstalled = isGeoPackInstalled,
        onDismiss = onDismiss,
    )
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable internal fun PhotoInfoSheetContent(
    asset: Asset,
    tags: Map<String, String>?,
    failed: Boolean,
    mlInfo: PhotoMlInfo? = null,
    isGeoPackInstalled: Boolean = false,
    onDismiss: () -> Unit,
) {
    var activeFaceChip by remember { mutableStateOf<PhotoFaceChip?>(null) }
    var showReassignDialog by remember { mutableStateOf<PhotoFaceChip?>(null) }

    ModalBottomSheet(onDismissRequest=onDismiss,sheetState=rememberModalBottomSheetState(skipPartiallyExpanded=false)) {
        SelectionContainer {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal=24.dp).padding(bottom=32.dp),verticalArrangement=Arrangement.spacedBy(16.dp)) {
                Text(stringResource(R.string.info),style=MaterialTheme.typography.headlineSmall)
                Text(asset.entry.name,style=MaterialTheme.typography.titleMedium)
                Text(dayLabel(asset.date.day))
                Text(stringResource(if(asset.metadataRead) R.string.date_source else R.string.date_source_provisional,dateSourceLabel(asset.date.source)))
                Text(DriveClient.displayPath(asset.entry.path))
                Text(asset.entry.mime)
                HorizontalDivider()
                Text(stringResource(R.string.photo_location),style=MaterialTheme.typography.titleMedium)
                if (mlInfo?.placeLabel != null) {
                    Text(mlInfo.placeLabel)
                }
                when {
                    failed -> Text(stringResource(R.string.metadata_failed))
                    tags==null -> Text(stringResource(R.string.metadata_loading))
                    else -> {
                        val latitude=tags["Latitude"]
                        val longitude=tags["Longitude"]
                        if (mlInfo?.placeLabel == null) {
                            Text(
                                if (latitude != null && longitude != null) {
                                    if (isGeoPackInstalled) {
                                        "$latitude, $longitude"
                                    } else {
                                        "$latitude, $longitude (install GeoNames pack in Settings for city name)"
                                    }
                                } else {
                                    stringResource(R.string.location_missing)
                                },
                            )
                        }
                        val camera=listOfNotNull(tags["Make"],tags["Camera"]).joinToString(" ")
                        if(camera.isNotBlank()) { Text(stringResource(R.string.photo_camera),style=MaterialTheme.typography.titleMedium);Text(camera) }
                        val width=tags["Width"];val height=tags["Height"]
                        if(width!=null && height!=null) { Text(stringResource(R.string.photo_dimensions),style=MaterialTheme.typography.titleMedium);Text("$width × $height") }
                    }
                }
                if (mlInfo != null && mlInfo.faces.isNotEmpty()) {
                    HorizontalDivider()
                    Text("People in this photo", style = MaterialTheme.typography.titleMedium)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        mlInfo.faces.forEach { chip ->
                            Box {
                                AssistChip(
                                    onClick = { activeFaceChip = chip },
                                    label = { Text(chip.label) },
                                    modifier = Modifier.heightIn(min = 48.dp),
                                )
                                DropdownMenu(
                                    expanded = activeFaceChip?.faceId == chip.faceId,
                                    onDismissRequest = { activeFaceChip = null },
                                ) {
                                    DropdownMenuItem(
                                        text = { Text("Reassign") },
                                        onClick = {
                                            activeFaceChip = null
                                            showReassignDialog = chip
                                        },
                                    )
                                    DropdownMenuItem(
                                        text = { Text("Not this person") },
                                        onClick = {
                                            activeFaceChip = null
                                            mlInfo.onSplit(chip.faceId)
                                        },
                                    )
                                    DropdownMenuItem(
                                        text = { Text("Hide face") },
                                        onClick = {
                                            activeFaceChip = null
                                            mlInfo.onHideFace(chip.faceId)
                                        },
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    showReassignDialog?.let { chip ->
        AlertDialog(
            onDismissRequest = { showReassignDialog = null },
            title = { Text("Reassign ${chip.label}") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    mlInfo?.availableClusters.orEmpty().forEach { option ->
                        OutlinedButton(
                            onClick = {
                                showReassignDialog = null
                                mlInfo?.onReassign?.invoke(chip.faceId, option.clusterId)
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp),
                        ) {
                            Text(option.displayName)
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(
                    onClick = { showReassignDialog = null },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Cancel")
                }
            },
        )
    }
}
