package app.inphotomaniak.ml.ui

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
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.LocationOn
import androidx.compose.material.icons.outlined.People
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.InputChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import app.inphotomaniak.ml.geo.PlaceSummary

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SearchScreen(
    mlEnabled: Boolean,
    queryText: String,
    selectedPersons: List<PersonClusterUi>,
    availablePersons: List<PersonClusterUi>,
    selectedPlace: PlaceSummary?,
    availablePlaces: List<PlaceSummary>,
    resultFileIds: List<String>,
    indexedCount: Int,
    totalCount: Int,
    showUpgradeBanner: Boolean,
    onQueryChange: (String) -> Unit,
    onTogglePersonChip: (PersonClusterUi) -> Unit,
    onSelectPlaceChip: (PlaceSummary?) -> Unit,
    onSearchSubmit: () -> Unit,
    onReindexClick: () -> Unit,
    onOpenPeople: () -> Unit,
    onOpenPlacesMap: () -> Unit,
    onOpenMlSettings: () -> Unit,
    onOpenPhoto: (fileIds: List<String>, index: Int) -> Unit,
    unlocatedOnly: Boolean = false,
    onClearUnlocated: () -> Unit = {},
    thumbnailContent: @Composable (fileId: String, modifier: Modifier) -> Unit = { fileId, modifier ->
        Surface(
            modifier = modifier,
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = MaterialTheme.shapes.small,
        ) {
            Box(Modifier.fillMaxSize().padding(8.dp), contentAlignment = Alignment.Center) {
                Text(fileId, style = MaterialTheme.typography.labelSmall, maxLines = 2)
            }
        }
    },
) {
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
                text = "Search",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            AssistChip(
                onClick = {},
                enabled = false,
                label = { Text("Indexed $indexedCount of $totalCount photos") },
                modifier = Modifier.heightIn(min = 36.dp),
            )
        }

        if (showUpgradeBanner) {
            UpgradeBanner(onReindexClick = onReindexClick)
        }

        if (!mlEnabled) {
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            ) {
                Column(
                    modifier = Modifier.padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text(
                        text = "On-Device Search is off",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Enable On-Device Intelligence in Settings to search by meaning (EN/FR/DE/IT/ES), people, and offline places.",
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

        OutlinedTextField(
            value = queryText,
            onValueChange = onQueryChange,
            modifier = Modifier
                .fillMaxWidth()
                .semantics { contentDescription = "Search photos locally" },
            placeholder = { Text("Search scenes, objects, or languages...") },
            leadingIcon = { Icon(Icons.Outlined.Search, contentDescription = null) },
            trailingIcon = {
                if (queryText.isNotEmpty()) {
                    IconButton(
                        onClick = {
                            onQueryChange("")
                            onSearchSubmit()
                        },
                        modifier = Modifier.semantics { contentDescription = "Clear search query" },
                    ) {
                        Icon(Icons.Outlined.Close, contentDescription = "Clear")
                    }
                }
            },
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
            keyboardActions = KeyboardActions(onSearch = { onSearchSubmit() }),
            singleLine = true,
        )

        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            selectedPersons.forEach { person ->
                val label = person.displayName?.takeIf { it.isNotBlank() } ?: "Person"
                InputChip(
                    selected = true,
                    onClick = { onTogglePersonChip(person) },
                    label = { Text(label) },
                    trailingIcon = { Icon(Icons.Outlined.Close, contentDescription = "Remove $label") },
                    modifier = Modifier.heightIn(min = 48.dp),
                )
            }
            selectedPlace?.let { place ->
                InputChip(
                    selected = true,
                    onClick = { onSelectPlaceChip(null) },
                    label = { Text(place.cityName) },
                    trailingIcon = { Icon(Icons.Outlined.Close, contentDescription = "Remove ${place.cityName}") },
                    modifier = Modifier.heightIn(min = 48.dp),
                )
            }
            if (unlocatedOnly) {
                InputChip(
                    selected = true,
                    onClick = onClearUnlocated,
                    label = { Text("Without location") },
                    trailingIcon = { Icon(Icons.Outlined.Close, contentDescription = "Remove without location filter") },
                    modifier = Modifier.heightIn(min = 48.dp),
                )
            }
            AssistChip(
                onClick = onOpenPeople,
                leadingIcon = { Icon(Icons.Outlined.People, contentDescription = null) },
                label = { Text("People") },
                modifier = Modifier.heightIn(min = 48.dp),
            )
            AssistChip(
                onClick = onOpenPlacesMap,
                leadingIcon = { Icon(Icons.Outlined.LocationOn, contentDescription = null) },
                label = { Text("Places & Map") },
                modifier = Modifier.heightIn(min = 48.dp),
            )
        }

        if (availablePersons.isNotEmpty() || availablePlaces.isNotEmpty()) {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                availablePersons.take(6).forEach { person ->
                    val label = person.displayName?.takeIf { it.isNotBlank() } ?: "Person"
                    val isSelected = selectedPersons.any { it.clusterId == person.clusterId }
                    if (!isSelected) {
                        FilterChip(
                            selected = false,
                            onClick = { onTogglePersonChip(person) },
                            label = { Text(label) },
                            modifier = Modifier.heightIn(min = 48.dp),
                        )
                    }
                }
                availablePlaces.take(4).forEach { place ->
                    val isSelected = selectedPlace?.geonameId == place.geonameId
                    if (!isSelected) {
                        FilterChip(
                            selected = false,
                            onClick = { onSelectPlaceChip(place) },
                            label = { Text(place.cityName) },
                            modifier = Modifier.heightIn(min = 48.dp),
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "${resultFileIds.size} matches",
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            OutlinedButton(
                onClick = onSearchSubmit,
                modifier = Modifier.heightIn(min = 48.dp),
            ) {
                Text("Apply filters")
            }
        }

        if (resultFileIds.isEmpty()) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "No matching photos yet.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        } else {
            LazyVerticalGrid(
                columns = GridCells.Adaptive(minSize = 104.dp),
                modifier = Modifier.weight(1f),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                itemsIndexed(resultFileIds, key = { index, id -> "$index:$id" }) { index, fileId ->
                    thumbnailContent(
                        fileId,
                        Modifier
                            .fillMaxWidth()
                            .aspectRatio(1f)
                            .semantics { contentDescription = "Open photo $fileId" }
                            .clickable { onOpenPhoto(resultFileIds, index) },
                    )
                }
            }
        }
    }
}
