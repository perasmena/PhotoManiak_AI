package app.inphotomaniak.ml.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import app.inphotomaniak.ml.host.ClusterOption
import app.inphotomaniak.ml.host.PersonMuteMode
import app.inphotomaniak.ml.memories.MemoryCard
import java.time.LocalDate

@Composable
fun DiscoverScreen(
    mlEnabled: Boolean,
    memoriesEnabled: Boolean,
    cards: List<MemoryCard>,
    showUpgradeBanner: Boolean,
    onReindexClick: () -> Unit,
    onOpenMlSettings: () -> Unit,
    onOpenMutedMemories: () -> Unit,
    onOpenMemoryPhotos: (fileIds: List<String>, startIndex: Int) -> Unit,
    onHideMemory: (memoryId: String, label: String) -> Unit,
    onSetPersonMute: (clusterId: String, mode: PersonMuteMode) -> Unit,
    onMuteDateRange: (startDayIso: String, endDayIso: String, label: String) -> Unit,
    cardPeople: Map<String, List<ClusterOption>> = emptyMap(),
) {
    var dateMuteTarget by remember { mutableStateOf<MemoryCard?>(null) }
    var personMutePicker by remember { mutableStateOf<Pair<List<ClusterOption>, PersonMuteMode>?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 16.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Discover",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            TextButton(
                onClick = onOpenMutedMemories,
                modifier = Modifier.heightIn(min = 48.dp),
            ) {
                Text("Muted")
            }
        }

        if (showUpgradeBanner) {
            UpgradeBanner(onReindexClick = onReindexClick)
        }

        if (!mlEnabled || !memoriesEnabled) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Column(
                    modifier = Modifier.padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(Icons.Outlined.AutoAwesome, contentDescription = null)
                    Text(
                        text = if (!mlEnabled) {
                            "On-device Memories are off"
                        } else {
                            "Local Memories are disabled"
                        },
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Calm local memories are generated strictly on this device with zero push notifications and zero changes to your Photos timeline.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    OutlinedButton(
                        onClick = onOpenMlSettings,
                        modifier = Modifier.heightIn(min = 48.dp),
                    ) {
                        Text("Open On-Device Intelligence")
                    }
                }
            }
            return@Column
        }

        if (cards.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        text = "No memories ready yet",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = "Index photos locally in Settings to generate calm memories here.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(cards, key = { it.memoryId }) { card ->
                    val people = cardPeople[card.memoryId].orEmpty()
                    MemoryCardRow(
                        card = card,
                        people = people,
                        onOpen = { onOpenMemoryPhotos(card.fileIds, 0) },
                        onHideMemory = { onHideMemory(card.memoryId, card.title) },
                        onRequestPersonMute = { mode ->
                            when {
                                people.isEmpty() -> Unit
                                people.size == 1 -> onSetPersonMute(people.first().clusterId, mode)
                                else -> personMutePicker = people to mode
                            }
                        },
                        onRequestMuteDateRange = { dateMuteTarget = card },
                    )
                }
                item {
                    Column(Modifier.padding(bottom = 16.dp)) {}
                }
            }
        }
    }

    dateMuteTarget?.let { target ->
        MuteDateRangeDialog(
            defaultLabel = target.title,
            onDismiss = { dateMuteTarget = null },
            onConfirm = { startIso, endIso, label ->
                dateMuteTarget = null
                onMuteDateRange(startIso, endIso, label)
            },
        )
    }

    personMutePicker?.let { (people, mode) ->
        AlertDialog(
            onDismissRequest = { personMutePicker = null },
            title = {
                Text(
                    if (mode == PersonMuteMode.NEVER_FEATURE) "Never feature person" else "Show less of person",
                )
            },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    people.forEach { person ->
                        OutlinedButton(
                            onClick = {
                                personMutePicker = null
                                onSetPersonMute(person.clusterId, mode)
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp),
                        ) {
                            Text(person.displayName)
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(
                    onClick = { personMutePicker = null },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) {
                    Text("Cancel")
                }
            },
        )
    }
}

@Composable
private fun MemoryCardRow(
    card: MemoryCard,
    people: List<ClusterOption>,
    onOpen: () -> Unit,
    onHideMemory: () -> Unit,
    onRequestPersonMute: (mode: PersonMuteMode) -> Unit,
    onRequestMuteDateRange: () -> Unit,
) {
    var menuExpanded by remember { mutableStateOf(false) }

    Card(
        onClick = onOpen,
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 72.dp)
            .semantics { contentDescription = "${card.title}, ${card.subtitle}" },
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
                    .padding(end = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text(
                    text = cardTypeBadge(card),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary,
                )
                Text(
                    text = card.title,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    text = card.subtitle,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Box {
                IconButton(
                    onClick = { menuExpanded = true },
                    modifier = Modifier
                        .sizeIn(minWidth = 48.dp, minHeight = 48.dp)
                        .semantics { contentDescription = "Memory options for ${card.title}" },
                ) {
                    Icon(Icons.Outlined.MoreVert, contentDescription = "Memory options")
                }
                DropdownMenu(
                    expanded = menuExpanded,
                    onDismissRequest = { menuExpanded = false },
                ) {
                    DropdownMenuItem(
                        text = { Text("Hide memory") },
                        onClick = {
                            menuExpanded = false
                            onHideMemory()
                        },
                    )
                    if (people.isNotEmpty()) {
                        DropdownMenuItem(
                            text = { Text("Show less") },
                            onClick = {
                                menuExpanded = false
                                onRequestPersonMute(PersonMuteMode.SHOW_LESS)
                            },
                        )
                        DropdownMenuItem(
                            text = { Text("Never feature") },
                            onClick = {
                                menuExpanded = false
                                onRequestPersonMute(PersonMuteMode.NEVER_FEATURE)
                            },
                        )
                    }
                    DropdownMenuItem(
                        text = { Text("Mute date range") },
                        onClick = {
                            menuExpanded = false
                            onRequestMuteDateRange()
                        },
                    )
                }
            }
        }
    }
}

@Composable
private fun MuteDateRangeDialog(
    defaultLabel: String,
    onDismiss: () -> Unit,
    onConfirm: (startIso: String, endIso: String, label: String) -> Unit,
) {
    val today = remember { LocalDate.now().toString() }
    var startIso by remember { mutableStateOf(today) }
    var endIso by remember { mutableStateOf(today) }
    var error by remember { mutableStateOf<String?>(null) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Mute date range") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("Photos captured in this local date range will be hidden from Discover memories.")
                OutlinedTextField(
                    value = startIso,
                    onValueChange = { startIso = it; error = null },
                    label = { Text("Start date (YYYY-MM-DD)") },
                    singleLine = true,
                )
                OutlinedTextField(
                    value = endIso,
                    onValueChange = { endIso = it; error = null },
                    label = { Text("End date (YYYY-MM-DD)") },
                    singleLine = true,
                )
                error?.let {
                    Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
                }
            }
        },
        confirmButton = {
            TextButton(
                onClick = {
                    val parsedStart = runCatching { LocalDate.parse(startIso.trim()) }.getOrNull()
                    val parsedEnd = runCatching { LocalDate.parse(endIso.trim()) }.getOrNull()
                    when {
                        parsedStart == null || parsedEnd == null -> error = "Enter valid YYYY-MM-DD dates"
                        parsedEnd.isBefore(parsedStart) -> error = "End date must be on or after start date"
                        else -> onConfirm(parsedStart.toString(), parsedEnd.toString(), defaultLabel)
                    }
                },
                modifier = Modifier.heightIn(min = 48.dp),
            ) {
                Text("Mute")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss, modifier = Modifier.heightIn(min = 48.dp)) {
                Text("Cancel")
            }
        },
    )
}

@Composable
internal fun UpgradeBanner(onReindexClick: () -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = MaterialTheme.colorScheme.secondaryContainer,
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
                text = "A newer model version is ready. Existing results stay usable until you re-index.",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier
                    .weight(1f)
                    .padding(end = 8.dp),
            )
            TextButton(
                onClick = onReindexClick,
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .semantics { contentDescription = "Re-index with updated model" },
            ) {
                Text("Re-index")
            }
        }
    }
}

private fun cardTypeBadge(card: MemoryCard): String = when (card) {
    is MemoryCard.OnThisDay -> "ON THIS DAY"
    is MemoryCard.Trip -> "TRIP"
    is MemoryCard.CoPresenceArc -> "TOGETHER"
    is MemoryCard.VisualEcho -> "VISUAL ECHO"
    is MemoryCard.PhenologyOrFirst -> if (card.kind == "FOUR_SEASONS") "SEASONS" else "FIRST VISIT"
}
