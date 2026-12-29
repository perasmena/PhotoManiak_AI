package app.inphotomaniak.ml.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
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

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun PeopleScreen(
    clusters: List<PersonClusterUi>,
    minFacesThreshold: Int,
    lastUndoOp: UndoHistoryUi?,
    undoConflictMessage: String?,
    showUpgradeBanner: Boolean,
    onReindexClick: () -> Unit,
    onRenameCluster: (clusterId: String, newName: String?) -> Unit,
    onMergeClusters: (sourceClusterId: String, targetClusterId: String) -> Unit,
    onToggleHidden: (clusterId: String, hidden: Boolean) -> Unit,
    onTogglePinned: (clusterId: String, pinned: Boolean) -> Unit,
    onUndoLast: (opId: String) -> Unit,
    onDismissConflict: () -> Unit,
    onSelectCluster: (PersonClusterUi) -> Unit,
    onBack: () -> Unit,
) {
    val visibleClusters = remember(clusters, minFacesThreshold) {
        clusters
            .filter { it.photoCount >= minFacesThreshold }
            .sortedWith(
                compareByDescending<PersonClusterUi> { it.isPinned }
                    .thenByDescending { it.photoCount }
                    .thenBy { it.clusterId },
            )
    }

    var renameTarget by remember { mutableStateOf<PersonClusterUi?>(null) }
    var mergeSource by remember { mutableStateOf<PersonClusterUi?>(null) }

    Column(Modifier.fillMaxSize()) {
        TopAppBar(
            title = { Text("People") },
            navigationIcon = {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier
                        .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                        .semantics { contentDescription = "Back from People" },
                ) {
                    Icon(Icons.AutoMirrored.Outlined.ArrowBack, contentDescription = "Back")
                }
            },
            actions = {
                if (lastUndoOp != null) {
                    TextButton(
                        onClick = { onUndoLast(lastUndoOp.opId) },
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .semantics { contentDescription = "Undo ${lastUndoOp.label}" },
                    ) {
                        Icon(Icons.AutoMirrored.Outlined.Undo, contentDescription = null)
                        Text("Undo", modifier = Modifier.padding(start = 4.dp))
                    }
                }
            },
        )
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (showUpgradeBanner) {
                UpgradeBanner(onReindexClick = onReindexClick)
            }

            if (undoConflictMessage != null) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = MaterialTheme.colorScheme.errorContainer,
                    shape = MaterialTheme.shapes.medium,
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = undoConflictMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(
                            onClick = onDismissConflict,
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) {
                            Text("Dismiss")
                        }
                    }
                }
            }

            if (visibleClusters.isEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "No people with $minFacesThreshold+ photos yet.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            } else {
                LazyColumn(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    items(visibleClusters, key = { it.clusterId }) { cluster ->
                        val title = cluster.displayName?.takeIf { it.isNotBlank() } ?: "Unnamed person"
                        Card(
                            onClick = { onSelectCluster(cluster) },
                            modifier = Modifier.fillMaxWidth(),
                            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
                        ) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text(
                                            text = if (cluster.isPinned) "$title (Pinned)" else title,
                                            style = MaterialTheme.typography.titleMedium,
                                            fontWeight = FontWeight.SemiBold,
                                        )
                                        Text(
                                            text = "${cluster.photoCount} photos" + if (cluster.isHidden) " · Hidden" else "",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Row {
                                        IconButton(
                                            onClick = { onTogglePinned(cluster.clusterId, !cluster.isPinned) },
                                            modifier = Modifier
                                                .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                                                .semantics {
                                                    contentDescription = if (cluster.isPinned) "Unpin $title" else "Pin $title"
                                                },
                                        ) {
                                            Icon(Icons.Outlined.PushPin, contentDescription = null)
                                        }
                                        IconButton(
                                            onClick = { onToggleHidden(cluster.clusterId, !cluster.isHidden) },
                                            modifier = Modifier
                                                .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                                                .semantics {
                                                    contentDescription = if (cluster.isHidden) "Show $title" else "Hide $title"
                                                },
                                        ) {
                                            Icon(
                                                if (cluster.isHidden) Icons.Outlined.Visibility else Icons.Outlined.VisibilityOff,
                                                contentDescription = null,
                                            )
                                        }
                                    }
                                }
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    OutlinedButton(
                                        onClick = { renameTarget = cluster },
                                        modifier = Modifier
                                            .heightIn(min = 48.dp)
                                            .semantics { contentDescription = "Rename $title" },
                                    ) {
                                        Text("Rename")
                                    }
                                    OutlinedButton(
                                        onClick = { mergeSource = cluster },
                                        enabled = visibleClusters.size > 1,
                                        modifier = Modifier
                                            .heightIn(min = 48.dp)
                                            .semantics { contentDescription = "Merge $title" },
                                    ) {
                                        Text("Merge")
                                    }
                                    OutlinedButton(
                                        onClick = { onToggleHidden(cluster.clusterId, !cluster.isHidden) },
                                        modifier = Modifier.heightIn(min = 48.dp),
                                    ) {
                                        Text(if (cluster.isHidden) "Unhide" else "Hide")
                                    }
                                }
                            }
                        }
                    }
                    item {
                        Column(Modifier.padding(bottom = 16.dp)) {}
                    }
                }
            }
        }
    }

    renameTarget?.let { target ->
        var text by remember(target.clusterId) { mutableStateOf(target.displayName.orEmpty()) }
        AlertDialog(
            onDismissRequest = { renameTarget = null },
            title = { Text("Rename person") },
            text = {
                OutlinedTextField(
                    value = text,
                    onValueChange = { text = it },
                    label = { Text("Name") },
                    singleLine = true,
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        renameTarget = null
                        onRenameCluster(target.clusterId, text.trim().takeIf { it.isNotEmpty() })
                    },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Save")
                }
            },
            dismissButton = {
                TextButton(onClick = { renameTarget = null }, modifier = Modifier.heightIn(min = 48.dp)) {
                    Text("Cancel")
                }
            },
        )
    }

    mergeSource?.let { source ->
        val candidates = visibleClusters.filter { it.clusterId != source.clusterId }
        val sourceLabel = source.displayName?.takeIf { it.isNotBlank() } ?: "Unnamed person"
        AlertDialog(
            onDismissRequest = { mergeSource = null },
            title = { Text("Merge $sourceLabel into...") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    candidates.forEach { target ->
                        val targetLabel = target.displayName?.takeIf { it.isNotBlank() } ?: "Unnamed person"
                        OutlinedButton(
                            onClick = {
                                mergeSource = null
                                onMergeClusters(source.clusterId, target.clusterId)
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp),
                        ) {
                            Text("$targetLabel (${target.photoCount})")
                        }
                    }
                }
            },
            dismissButton = {
                TextButton(onClick = { mergeSource = null }, modifier = Modifier.heightIn(min = 48.dp)) {
                    Text("Cancel")
                }
            },
            confirmButton = {},
        )
    }
}
