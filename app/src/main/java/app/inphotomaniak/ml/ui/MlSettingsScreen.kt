package app.inphotomaniak.ml.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.ChevronRight
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun MlSettingsScreen(
    state: MlUiState,
    freeStorageBytes: Long,
    isMeteredConnection: Boolean,
    onToggleMlEnabled: (Boolean) -> Unit,
    onDismissKeystoreNotice: () -> Unit,
    onDownloadPack: (packId: ModelPackId, allowMetered: Boolean) -> Unit,
    onPausePack: (packId: ModelPackId) -> Unit,
    onCancelPack: (packId: ModelPackId) -> Unit,
    onDeletePack: (packId: ModelPackId) -> Unit,
    onReindexPack: (packId: ModelPackId) -> Unit,
    onIndexNow: () -> Unit,
    onPauseIndexing: () -> Unit,
    onClearMlIndex: () -> Unit,
    onOpenMapTiles: () -> Unit,
    onOpenMutedMemories: () -> Unit,
    onOpenLicenses: () -> Unit,
    onBack: () -> Unit,
) {
    var pendingMeteredPack by remember { mutableStateOf<ModelPackId?>(null) }
    var confirmClearIndex by remember { mutableStateOf(false) }

    Column(Modifier.fillMaxSize()) {
        TopAppBar(
            title = { Text("On-Device Intelligence") },
            navigationIcon = {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier
                        .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                        .semantics { contentDescription = "Back from On-Device Intelligence" },
                ) {
                    Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back")
                }
            },
        )
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (state.keystoreResetNotice) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = MaterialTheme.shapes.medium,
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 16.dp, top = 8.dp, bottom = 8.dp, end = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "The local encryption key was reset after a device security change. Your ML index was cleanly rebuilt.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.weight(1f),
                        )
                        IconButton(
                            onClick = onDismissKeystoreNotice,
                            modifier = Modifier
                                .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                                .semantics { contentDescription = "Dismiss encryption reset notice" },
                        ) {
                            Icon(
                                Icons.Outlined.Close,
                                contentDescription = "Dismiss",
                                tint = MaterialTheme.colorScheme.onErrorContainer,
                            )
                        }
                    }
                }
            }

            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = "Enable On-Device Intelligence",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "Opt-in local face clustering, semantic search, offline places, and calm memories. Zero cloud upload.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = state.mlEnabled,
                        onCheckedChange = onToggleMlEnabled,
                        modifier = Modifier.semantics {
                            contentDescription = "Enable On-Device Intelligence"
                        },
                    )
                }
            }

            Text(
                text = "Model Packs (Free space: ${formatBytesMb(freeStorageBytes)})",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )

            ModelPackId.entries.forEach { packId ->
                val packState = state.packStates[packId]
                    ?: PackDownloadState(packId = packId, status = PackDownloadStatus.NOT_INSTALLED)
                val isOutdated = when (packId) {
                    ModelPackId.FACE_PACK -> state.outdatedFlags.face
                    ModelPackId.SIGLIP2_PACK -> state.outdatedFlags.semantic
                    ModelPackId.GEONAMES_CITIES5000 -> state.outdatedFlags.geo
                }
                ModelPackCard(
                    packId = packId,
                    packState = packState,
                    isOutdated = isOutdated,
                    enabled = state.mlEnabled,
                    onDownloadClick = {
                        if (isMeteredConnection) {
                            pendingMeteredPack = packId
                        } else {
                            onDownloadPack(packId, false)
                        }
                    },
                    onPauseClick = { onPausePack(packId) },
                    onCancelClick = { onCancelPack(packId) },
                    onDeleteClick = { onDeletePack(packId) },
                    onReindexClick = { onReindexPack(packId) },
                )
            }

            HorizontalDivider()

            Text(
                text = "Indexing & Runtime",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )

            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "Indexed ${state.indexedCount} of ${state.totalEligibleCount} photos",
                        style = MaterialTheme.typography.bodyLarge,
                        fontWeight = FontWeight.Medium,
                    )
                    pauseReasonLabel(state.activePauseReason)?.let { label ->
                        Text(
                            text = label,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    AssistChip(
                        onClick = {},
                        enabled = false,
                        label = { Text(backendBadgeLabel(state.activeBackend, state.backendFallbackReason)) },
                        modifier = Modifier.heightIn(min = 36.dp),
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Button(
                            onClick = onIndexNow,
                            enabled = state.mlEnabled && !state.isIndexing,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Index now")
                        }
                        OutlinedButton(
                            onClick = onPauseIndexing,
                            enabled = state.isIndexing,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Pause")
                        }
                        OutlinedButton(
                            onClick = { confirmClearIndex = true },
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Clear ML index")
                        }
                    }
                }
            }

            HorizontalDivider()

            MlSettingsNavRow(
                title = "Map Tiles",
                subtitle = if (state.mapTilesEnabled) "Enabled (OpenFreeMap / custom HTTPS)" else "Offline Places list only",
                onClick = onOpenMapTiles,
            )
            MlSettingsNavRow(
                title = "Muted people & dates",
                subtitle = "Review and unmute items hidden from Discover",
                onClick = onOpenMutedMemories,
            )
            MlSettingsNavRow(
                title = "Licenses & Data Attribution",
                subtitle = "Model licenses, GeoNames CC BY 4.0, OpenStreetMap ODbL",
                onClick = onOpenLicenses,
            )
        }
    }

    pendingMeteredPack?.let { packId ->
        AlertDialog(
            onDismissRequest = { pendingMeteredPack = null },
            title = { Text("Download on mobile data?") },
            text = {
                Text("You are on a metered connection. Download ${packDisplayName(packId)} now or wait for Wi-Fi?")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        pendingMeteredPack = null
                        onDownloadPack(packId, true)
                    },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Download now")
                }
            },
            dismissButton = {
                TextButton(
                    onClick = { pendingMeteredPack = null },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Wait for Wi-Fi")
                }
            },
        )
    }

    if (confirmClearIndex) {
        AlertDialog(
            onDismissRequest = { confirmClearIndex = false },
            title = { Text("Clear ML index?") },
            text = {
                Text("Deletes local embeddings, face clusters, places, and memory mutes. Downloaded model packs and your kDrive photos are kept.")
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        confirmClearIndex = false
                        onClearMlIndex()
                    },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Clear index")
                }
            },
            dismissButton = {
                TextButton(
                    onClick = { confirmClearIndex = false },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Cancel")
                }
            },
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModelPackCard(
    packId: ModelPackId,
    packState: PackDownloadState,
    isOutdated: Boolean,
    enabled: Boolean,
    onDownloadClick: () -> Unit,
    onPauseClick: () -> Unit,
    onCancelClick: () -> Unit,
    onDeleteClick: () -> Unit,
    onReindexClick: () -> Unit,
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = packDisplayName(packId),
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                text = packDescription(packId),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = packStatusLabel(packState),
                style = MaterialTheme.typography.bodyMedium,
                color = if (packState.status == PackDownloadStatus.ERROR) {
                    MaterialTheme.colorScheme.error
                } else {
                    MaterialTheme.colorScheme.primary
                },
            )
            if (packState.status == PackDownloadStatus.DOWNLOADING) {
                if (packState.totalBytes > 0L) {
                    val fraction = (packState.bytesDownloaded.toFloat() / packState.totalBytes.toFloat()).coerceIn(0f, 1f)
                    LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
                } else {
                    LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
            } else if (packState.status == PackDownloadStatus.VERIFYING_SHA256) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            }
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                when (packState.status) {
                    PackDownloadStatus.NOT_INSTALLED -> {
                        Button(
                            onClick = onDownloadClick,
                            enabled = enabled,
                            modifier = Modifier
                                .heightIn(min = 48.dp)
                                .semantics { contentDescription = "Download ${packDisplayName(packId)}" },
                        ) {
                            Text("Download")
                        }
                    }
                    PackDownloadStatus.ERROR -> {
                        Button(
                            onClick = onDownloadClick,
                            enabled = enabled,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Retry")
                        }
                    }
                    PackDownloadStatus.PAUSED -> {
                        Button(
                            onClick = onDownloadClick,
                            enabled = enabled,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Resume")
                        }
                        OutlinedButton(
                            onClick = onCancelClick,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Cancel")
                        }
                    }
                    PackDownloadStatus.DOWNLOADING -> {
                        OutlinedButton(
                            onClick = onPauseClick,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Pause")
                        }
                        OutlinedButton(
                            onClick = onCancelClick,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Cancel")
                        }
                    }
                    PackDownloadStatus.VERIFYING_SHA256 -> {
                        OutlinedButton(
                            onClick = onCancelClick,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Cancel")
                        }
                    }
                    PackDownloadStatus.INSTALLED -> {
                        if (isOutdated) {
                            Button(
                                onClick = onReindexClick,
                                enabled = enabled,
                                modifier = Modifier.heightIn(min = 48.dp),
                            ) {
                                Text("Re-index")
                            }
                        }
                        OutlinedButton(
                            onClick = onDeleteClick,
                            modifier = Modifier
                                .heightIn(min = 48.dp)
                                .semantics { contentDescription = "Delete ${packDisplayName(packId)}" },
                        ) {
                            Text("Delete")
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun MlSettingsNavRow(
    title: String,
    subtitle: String,
    onClick: () -> Unit,
) {
    Surface(
        onClick = onClick,
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp),
        shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .padding(end = 8.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Text(title, style = MaterialTheme.typography.titleMedium)
                Text(
                    subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Icon(Icons.Outlined.ChevronRight, contentDescription = null)
        }
    }
}
