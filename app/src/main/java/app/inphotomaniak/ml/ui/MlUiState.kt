package app.inphotomaniak.ml.ui

import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.OutdatedModelFlags
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.host.PersonMuteMode
import java.util.Locale

data class MlUiState(
    val mlEnabled: Boolean = false,
    val isIndexing: Boolean = false,
    val packStates: Map<ModelPackId, PackDownloadState> = emptyMap(),
    val indexedCount: Int = 0,
    val totalEligibleCount: Int = 0,
    val activePauseReason: PauseReason? = null,
    val activeBackend: ExecutionBackend = ExecutionBackend.HARDWARE_ACCELERATED,
    val backendFallbackReason: String? = null,
    val outdatedFlags: OutdatedModelFlags = OutdatedModelFlags(false, false, false),
    val mapTilesEnabled: Boolean = false,
    val mapStyleUrl: String = DEFAULT_MAP_STYLE_URL,
    val memoriesEnabled: Boolean = true,
    val minFacesThreshold: Int = 3,
    val keystoreResetNotice: Boolean = false,
) {
    companion object {
        const val DEFAULT_MAP_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty"
        const val OPEN_FREE_MAP_BRIGHT_URL = "https://tiles.openfreemap.org/styles/bright"
    }
}

data class PersonClusterUi(
    val clusterId: String,
    val displayName: String?,
    val faceCount: Int,
    val photoCount: Int,
    val isPinned: Boolean,
    val isHidden: Boolean,
    val coverFaceId: String? = null,
    val muteMode: PersonMuteMode = PersonMuteMode.NONE,
)

data class UndoHistoryUi(
    val opId: String,
    val label: String,
)

data class AttributionEntry(
    val title: String,
    val license: String,
    val detail: String,
    val url: String,
)

val MANDATORY_ATTRIBUTIONS: List<AttributionEntry> = listOf(
    AttributionEntry(
        title = "OpenCV Zoo YuNet",
        license = "MIT",
        detail = "On-device face detection model (face_detection_yunet_2023mar.onnx). Copyright (c) OpenCV team.",
        url = "https://github.com/opencv/opencv_zoo",
    ),
    AttributionEntry(
        title = "OpenCV Zoo SFace",
        license = "Apache-2.0",
        detail = "On-device face recognition embedding model (face_recognition_sface_2021dec_int8.onnx). Note: MS1M training dataset lineage is disclosed in the project SBOM.",
        url = "https://github.com/opencv/opencv_zoo",
    ),
    AttributionEntry(
        title = "Google SigLIP 2",
        license = "Apache-2.0",
        detail = "Multilingual vision-language model (siglip2-base-patch16-224-ONNX) for local semantic photo search across EN/FR/DE/IT/ES.",
        url = "https://huggingface.co/google/siglip2-base-patch16-224",
    ),
    AttributionEntry(
        title = "ONNX Runtime",
        license = "MIT",
        detail = "Cross-platform on-device inference engine (onnxruntime-android 1.32.0). Copyright (c) Microsoft Corporation.",
        url = "https://github.com/microsoft/onnxruntime",
    ),
    AttributionEntry(
        title = "Google SentencePiece v0.2.1",
        license = "Apache-2.0",
        detail = "Vendored offline C++20 tokenizer library (google/sentencepiece tag v0.2.1, including CVE-2026-1260 fix).",
        url = "https://github.com/google/sentencepiece",
    ),
    AttributionEntry(
        title = "MapLibre Native Android",
        license = "BSD-2-Clause",
        detail = "Open-source vector map renderer (org.maplibre.gl:android-sdk 13.8.1). Zero Google Play Services.",
        url = "https://github.com/maplibre/maplibre-native",
    ),
    AttributionEntry(
        title = "SQLCipher Community",
        license = "BSD-3-Clause",
        detail = "Encrypted SQLite engine (net.zetetic:sqlcipher-android 4.20.0) protecting local-only ML metadata and face embeddings.",
        url = "https://github.com/sqlcipher/sqlcipher-android",
    ),
    AttributionEntry(
        title = "GeoNames",
        license = "CC BY 4.0",
        detail = "Offline city geocoding data derived from GeoNames cities5000. Modification disclosure: dataset is modified by filtering cities5000 entries and adding derived SQLite B-Tree lat_bucket/lon_bucket spatial grid buckets.",
        url = "https://www.geonames.org/",
    ),
    AttributionEntry(
        title = "OpenStreetMap",
        license = "ODbL",
        detail = "Map data © OpenStreetMap contributors, made available under the Open Database License (ODbL) via OpenFreeMap or user-configured HTTPS tile styles.",
        url = "https://www.openstreetmap.org/copyright",
    ),
)

fun pauseReasonLabel(reason: PauseReason?): String? = when (reason) {
    null -> null
    PauseReason.WAITING_CHARGER_WIFI -> "Waiting for charger and Wi-Fi"
    PauseReason.THERMAL -> "Paused: device too warm"
    PauseReason.LOW_MEMORY -> "Paused: low memory"
    PauseReason.MANUAL -> "Paused manually"
    PauseReason.AUTH_ERROR -> "Paused: authentication error"
    PauseReason.STORAGE_LOW -> "Paused: low storage"
}

fun backendBadgeLabel(backend: ExecutionBackend, reason: String? = null): String = when (backend) {
    ExecutionBackend.HARDWARE_ACCELERATED -> "Hardware Accelerated"
    ExecutionBackend.CPU_FALLBACK_2T -> if (reason.isNullOrBlank()) {
        "CPU Fallback (2T)"
    } else {
        "CPU Fallback (2T) — $reason"
    }
}

fun packDisplayName(packId: ModelPackId): String = when (packId) {
    ModelPackId.FACE_PACK -> "Face Recognition Pack"
    ModelPackId.SIGLIP2_PACK -> "Semantic Search Pack"
    ModelPackId.GEONAMES_CITIES5000 -> "Offline Places (GeoNames)"
}

fun packDescription(packId: ModelPackId): String = when (packId) {
    ModelPackId.FACE_PACK -> "YuNet + SFace (~10 MB). Groups faces locally."
    ModelPackId.SIGLIP2_PACK -> "SigLIP 2 (~250–395 MB). Multilingual EN/FR/DE/IT/ES search."
    ModelPackId.GEONAMES_CITIES5000 -> "cities5000 (~3 MB download, ~6.5 MB on disk). Offline city names."
}

fun packStatusLabel(state: PackDownloadState): String = when (state.status) {
    PackDownloadStatus.NOT_INSTALLED -> "Not installed"
    PackDownloadStatus.DOWNLOADING -> {
        if (state.totalBytes > 0L) {
            "Downloading ${formatBytesMb(state.bytesDownloaded)} / ${formatBytesMb(state.totalBytes)}"
        } else {
            "Downloading..."
        }
    }
    PackDownloadStatus.PAUSED -> "Paused"
    PackDownloadStatus.VERIFYING_SHA256 -> "Verifying SHA-256..."
    PackDownloadStatus.INSTALLED -> "Installed"
    PackDownloadStatus.ERROR -> state.errorMessage?.takeIf { it.isNotBlank() }?.let { "Error: $it" } ?: "Error"
}

fun formatBytesMb(bytes: Long): String {
    if (bytes <= 0L) return "0 MB"
    val mb = bytes / (1024.0 * 1024.0)
    return if (mb >= 10.0) {
        String.format(Locale.ENGLISH, "%.0f MB", mb)
    } else {
        String.format(Locale.ENGLISH, "%.1f MB", mb)
    }
}

fun hasAnyOutdated(flags: OutdatedModelFlags): Boolean =
    flags.face || flags.semantic || flags.geo

fun buildMlUiState(
    mlEnabled: Boolean,
    isIndexing: Boolean,
    packStates: Map<ModelPackId, PackDownloadState>,
    rawIndexedCount: Int,
    totalEligibleCount: Int,
    activePauseReason: PauseReason?,
    activeBackend: ExecutionBackend,
    backendFallbackReason: String?,
    outdatedFlags: OutdatedModelFlags,
    mapTilesEnabled: Boolean,
    mapStyleUrl: String,
    memoriesEnabled: Boolean,
    minFacesThreshold: Int,
    keystoreResetNotice: Boolean,
): MlUiState {
    val hasInstalledPack = packStates.values.any { it.status == PackDownloadStatus.INSTALLED }
    val effectiveIndexedCount = if (hasInstalledPack) rawIndexedCount.coerceAtLeast(0) else 0
    return MlUiState(
        mlEnabled = mlEnabled,
        isIndexing = isIndexing,
        packStates = packStates,
        indexedCount = effectiveIndexedCount,
        totalEligibleCount = totalEligibleCount.coerceAtLeast(0),
        activePauseReason = activePauseReason,
        activeBackend = activeBackend,
        backendFallbackReason = backendFallbackReason,
        outdatedFlags = outdatedFlags,
        mapTilesEnabled = mapTilesEnabled,
        mapStyleUrl = mapStyleUrl,
        memoriesEnabled = memoriesEnabled,
        minFacesThreshold = minFacesThreshold,
        keystoreResetNotice = keystoreResetNotice,
    )
}
