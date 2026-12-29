package app.inphotomaniak.ml.models

import android.app.ActivityManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Build
import app.inphotomaniak.DriveClient
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.db.MlIndexDb
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.host.PackDownloadStatus
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Request
import okhttp3.OkHttpClient
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.zip.GZIPInputStream

interface ModelManager {
    val packStates: StateFlow<Map<ModelPackId, PackDownloadState>>
    fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId
    suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit>
    suspend fun commitUpgradeAndReindex(packId: ModelPackId)
    fun pauseDownload(packId: ModelPackId)
    fun cancelDownload(packId: ModelPackId)
    suspend fun cancelAndAwaitAllDownloads()
    suspend fun deletePack(packId: ModelPackId)
    fun installedFile(id: ModelArtifactId, version: String? = null): File?
}

class DefaultModelManager(
    private val context: Context?,
    private val modelsRoot: File = File(requireNotNull(context).filesDir, "ml_models"),
    private val downloadsCacheDir: File = File(requireNotNull(context).cacheDir, "ml_downloads"),
    private val httpClient: OkHttpClient = DriveClient.createMlDownloadHttp(),
    private val mlIndexDb: MlIndexDb? = null,
    private val specProvider: (ModelArtifactId) -> ModelArtifactSpec = { ModelManifest.specFor(it) },
    private val ramBytesProvider: () -> Long = {
        val am = context?.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        if (am != null) {
            val info = ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            info.totalMem
        } else {
            0L
        }
    },
    private val isArm64Provider: () -> Boolean = { Build.SUPPORTED_ABIS.any { it == "arm64-v8a" } },
    private val freeSpaceProvider: (File) -> Long = { dir ->
        dir.mkdirs()
        dir.usableSpace
    },
    private val isMeteredProvider: () -> Boolean = {
        val cm = context?.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
        cm?.isActiveNetworkMetered ?: false
    },
    private val onStopIndexing: suspend () -> Unit = {},
    private val onCancelAndAwaitIndexing: suspend () -> Unit = onStopIndexing,
    private val onUnloadAll: suspend () -> Unit = {},
    private val maxCompressedBytes: Long = ModelManifest.MAX_COMPRESSED_BYTES,
    private val networkMonitorFactory: ((onMetered: () -> Unit) -> Closeable)? = null,
    private val activeVersionProvider: (String) -> String? = { metaKey ->
        (mlIndexDb as? EncryptedMlIndexDb)?.getSchemaMeta(metaKey)
    },
    private val activeVersionSetter: (String, String) -> Unit = { metaKey, version ->
        (mlIndexDb as? EncryptedMlIndexDb)?.setSchemaMeta(metaKey, version)
    },
    private val activeVersionClearer: (String) -> Unit = { metaKey ->
        (mlIndexDb as? EncryptedMlIndexDb)?.deleteSchemaMeta(metaKey)
    },
) : ModelManager {

    private class ActiveDownload {
        val finishedLatch = CountDownLatch(1)

        @Volatile
        var currentCall: Call? = null

        @Volatile
        var pauseRequested: Boolean = false

        @Volatile
        var cancelRequested: Boolean = false

        @Volatile
        var meteredPaused: Boolean = false
    }

    private val downloadsLock = Any()
    private val activeDownloads = HashMap<ModelPackId, ActiveDownload>()

    private val _packStates = MutableStateFlow(initialPackStates())
    override val packStates: StateFlow<Map<ModelPackId, PackDownloadState>> = _packStates.asStateFlow()

    override fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId =
        ModelManifest.selectSigLipTextArtifact(totalDeviceRamBytes, isArm64)

    override suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit> =
        withContext(Dispatchers.IO) {
            if (!allowMetered && isMeteredProvider()) {
                val msg = "Waiting for unmetered Wi-Fi connection"
                updatePackState(packId, PackDownloadStatus.PAUSED, errorMessage = msg)
                return@withContext Result.failure(IOException(msg))
            }

            val active = ActiveDownload()
            synchronized(downloadsLock) {
                if (activeDownloads.containsKey(packId)) {
                    val msg = "Download already in progress for $packId"
                    return@withContext Result.failure(IllegalStateException(msg))
                }
                activeDownloads[packId] = active
            }

            var monitor: Closeable? = null
            val artifacts = artifactsForPack(packId)
            val specs = artifacts.map { specProvider(it) }
            val totalExpectedBytes = specs.sumOf { it.compressedBytes }
            var completedCompressedBytes = 0L

            try {
                modelsRoot.mkdirs()
                downloadsCacheDir.mkdirs()

                // Validate peak headroom for all un-installed artifacts before issuing any HTTP GET.
                for (spec in specs) {
                    val target = ModelManifest.versionedArtifactPath(modelsRoot, spec)
                    if (target.isFile) continue
                    val part = partFileFor(spec.id)
                    val existing = if (part.isFile && part.length() <= spec.compressedBytes) part.length() else 0L
                    val needed = ModelManifest.requiredPeakHeadroomBytes(spec, existing)
                    val free = freeSpaceProvider(modelsRoot)
                    if (free < needed) {
                        val msg = "Insufficient storage: need ${needed / (1024 * 1024) + 1} MiB free for ${spec.relativeFileName}"
                        updatePackState(packId, PackDownloadStatus.ERROR, completedCompressedBytes, totalExpectedBytes, msg)
                        return@withContext Result.failure(IOException(msg))
                    }
                }

                if (!allowMetered) {
                    monitor = registerMeteredMonitor {
                        active.meteredPaused = true
                        active.currentCall?.cancel()
                    }
                }

                for (spec in specs) {
                    checkStopRequested(active)
                    val target = ModelManifest.versionedArtifactPath(modelsRoot, spec)
                    if (target.isFile) {
                        completedCompressedBytes += spec.compressedBytes
                        continue
                    }

                    downloadAndInstallArtifact(
                        packId = packId,
                        spec = spec,
                        targetFile = target,
                        active = active,
                        baseBytesDownloaded = completedCompressedBytes,
                        totalExpectedBytes = totalExpectedBytes,
                    )
                    completedCompressedBytes += spec.compressedBytes
                }

                // Fresh install activates immediately; upgrades stay staged until commitUpgradeAndReindex(packId).
                val metaKey = activeMetaKeyForPack(packId)
                val primaryVersion = specProvider(primaryArtifactForPack(packId)).version
                if (activeVersionProvider(metaKey) == null) {
                    activeVersionSetter(metaKey, primaryVersion)
                    for (spec in specs) {
                        activeVersionSetter(activeArtifactMetaKey(spec.id), spec.version)
                    }
                }

                updatePackState(packId, PackDownloadStatus.INSTALLED, totalExpectedBytes, totalExpectedBytes)
                Result.success(Unit)
            } catch (t: Throwable) {
                val fallbackInstalled = isPackCurrentlyActiveAndInstalled(packId)
                when {
                    active.cancelRequested -> {
                        specs.forEach { cleanupTempFiles(it.id) }
                        updatePackState(
                            packId,
                            if (fallbackInstalled) PackDownloadStatus.INSTALLED else PackDownloadStatus.NOT_INSTALLED,
                        )
                        Result.failure(CancellationException("Download cancelled"))
                    }
                    active.meteredPaused -> {
                        val msg = "Paused: switched to metered network"
                        updatePackState(packId, PackDownloadStatus.PAUSED, errorMessage = msg)
                        Result.failure(IOException(msg))
                    }
                    active.pauseRequested || t is CancellationException -> {
                        updatePackState(packId, PackDownloadStatus.PAUSED, errorMessage = "Paused")
                        Result.failure(CancellationException("Download paused"))
                    }
                    else -> {
                        val msg = t.message ?: "Download failed for $packId"
                        updatePackState(packId, PackDownloadStatus.ERROR, errorMessage = msg)
                        Result.failure(t)
                    }
                }
            } finally {
                runCatching { monitor?.close() }
                synchronized(downloadsLock) {
                    activeDownloads.remove(packId)
                }
                active.finishedLatch.countDown()
            }
        }

    override suspend fun commitUpgradeAndReindex(packId: ModelPackId) = withContext(Dispatchers.IO) {
        onStopIndexing()
        onUnloadAll()

        val activeArtifacts = artifactsForPack(packId)
        val specs = activeArtifacts.map { specProvider(it) }
        for (spec in specs) {
            val target = ModelManifest.versionedArtifactPath(modelsRoot, spec)
            check(target.isFile) { "Target upgrade artifact missing: ${spec.id} (${spec.version})" }
        }

        val primaryVersion = specProvider(primaryArtifactForPack(packId)).version
        activeVersionSetter(activeMetaKeyForPack(packId), primaryVersion)
        for (spec in specs) {
            activeVersionSetter(activeArtifactMetaKey(spec.id), spec.version)
        }

        // Delete superseded version directories for all artifacts belonging to this pack.
        val allPackArtifacts = allPossibleArtifactsForPack(packId)
        for (artifactId in allPackArtifacts) {
            val keepVersion = specProvider(artifactId).version
            val artifactDir = File(modelsRoot, artifactId.name.lowercase(Locale.ROOT))
            artifactDir.listFiles()?.forEach { child ->
                if (child.name != keepVersion) {
                    child.deleteRecursively()
                }
            }
        }

        mlIndexDb?.saveCheckpoint(
            CheckpointRow(
                pipeline = pipelineNameForPack(packId),
                processedCount = 0,
                status = "IDLE",
                pauseReason = null,
                updatedAtMs = System.currentTimeMillis(),
            ),
        )
        val totalBytes = specs.sumOf { it.compressedBytes }
        updatePackState(packId, PackDownloadStatus.INSTALLED, totalBytes, totalBytes)
    }

    override fun pauseDownload(packId: ModelPackId) {
        synchronized(downloadsLock) {
            val active = activeDownloads[packId] ?: return
            active.pauseRequested = true
            active.currentCall?.cancel()
        }
    }

    override fun cancelDownload(packId: ModelPackId) {
        synchronized(downloadsLock) {
            val active = activeDownloads[packId] ?: return
            active.cancelRequested = true
            active.currentCall?.cancel()
        }
    }

    override suspend fun cancelAndAwaitAllDownloads() = withContext(Dispatchers.IO) {
        val snapshot: List<ActiveDownload> = synchronized(downloadsLock) {
            activeDownloads.values.toList().also { list ->
                for (active in list) {
                    active.cancelRequested = true
                    active.currentCall?.cancel()
                }
            }
        }
        for (active in snapshot) {
            active.finishedLatch.await()
        }
    }

    override suspend fun deletePack(packId: ModelPackId) = withContext(Dispatchers.IO) {
        onCancelAndAwaitIndexing()
        onUnloadAll()

        val active: ActiveDownload? = synchronized(downloadsLock) {
            activeDownloads[packId]?.also {
                it.cancelRequested = true
                it.currentCall?.cancel()
            }
        }
        active?.finishedLatch?.await()

        for (artifactId in allPossibleArtifactsForPack(packId)) {
            File(modelsRoot, artifactId.name.lowercase(Locale.ROOT)).deleteRecursively()
            cleanupTempFiles(artifactId)
            runCatching { activeVersionClearer(activeArtifactMetaKey(artifactId)) }
        }
        runCatching { activeVersionClearer(activeMetaKeyForPack(packId)) }
        updatePackState(packId, PackDownloadStatus.NOT_INSTALLED)
    }

    /**
     * Populates missing `ml_schema_meta.active_*_model_ver` entries for packs already present on
     * disk (e.g., retained `filesDir/ml_models/` after sign-out + re-login).
     */
    fun seedMissingActiveVersionsForInstalledPacks() {
        for (packId in ModelPackId.entries) {
            val required = artifactsForPack(packId)
            val versionsOnDisk = required.map { id -> id to installedVersionOnDisk(id) }
            if (versionsOnDisk.any { it.second == null }) continue

            val packMetaKey = activeMetaKeyForPack(packId)
            val primaryId = primaryArtifactForPack(packId)
            val primaryVer = versionsOnDisk.firstOrNull { it.first == primaryId }?.second
                ?: versionsOnDisk.first().second
                ?: continue
            if (runCatching { activeVersionProvider(packMetaKey) }.getOrNull() == null) {
                runCatching { activeVersionSetter(packMetaKey, primaryVer) }
            }
            for ((artifactId, diskVer) in versionsOnDisk) {
                if (diskVer == null) continue
                val artKey = activeArtifactMetaKey(artifactId)
                if (runCatching { activeVersionProvider(artKey) }.getOrNull() == null) {
                    runCatching { activeVersionSetter(artKey, diskVer) }
                }
            }
        }
    }

    /**
     * Returns the manifest version when a newer pack version is already downloaded on disk
     * alongside a different active `ml_schema_meta` version (staged upgrade awaiting re-index).
     */
    fun stagedUpgradeVersion(packId: ModelPackId): String? {
        val activePackVer = runCatching {
            activeVersionProvider(activeMetaKeyForPack(packId))
        }.getOrNull() ?: return null
        val requiredSpecs = artifactsForPack(packId).map { specProvider(it) }
        val manifestPrimaryVer = specProvider(primaryArtifactForPack(packId)).version
        if (manifestPrimaryVer == activePackVer) return null
        val allStagedOnDisk = requiredSpecs.all { spec ->
            ModelManifest.versionedArtifactPath(modelsRoot, spec).isFile
        }
        return if (allStagedOnDisk) manifestPrimaryVer else null
    }

    /**
     * Marks a pack as [PackDownloadStatus.ERROR] (e.g., corrupted tokenizer detected at runtime).
     */
    fun markPackError(packId: ModelPackId, errorMessage: String) {
        updatePackState(packId, PackDownloadStatus.ERROR, errorMessage = errorMessage)
    }

    override fun installedFile(id: ModelArtifactId, version: String?): File? {
        val spec = specProvider(id)
        if (version != null) {
            val candidate = ModelManifest.versionedArtifactPath(modelsRoot, spec.copy(version = version))
            return candidate.takeIf { it.isFile }
        }
        val activeVer = runCatching {
            activeVersionProvider(activeArtifactMetaKey(id))
                ?: activeVersionProvider(activeMetaKeyForPack(spec.packId))
        }.getOrNull()
        if (activeVer != null) {
            // Never fall through to an uncommitted staged manifest version when an active version is set.
            return ModelManifest.versionedArtifactPath(modelsRoot, spec.copy(version = activeVer))
                .takeIf { it.isFile }
        }
        val manifestCandidate = ModelManifest.versionedArtifactPath(modelsRoot, spec)
        return manifestCandidate.takeIf { it.isFile }
    }

    private fun downloadAndInstallArtifact(
        packId: ModelPackId,
        spec: ModelArtifactSpec,
        targetFile: File,
        active: ActiveDownload,
        baseBytesDownloaded: Long,
        totalExpectedBytes: Long,
    ) {
        val partFile = partFileFor(spec.id)
        val tmpFile = tmpFileFor(spec.id)
        val etagFile = etagFileFor(spec.id)

        if (partFile.isFile && partFile.length() > maxCompressedBytes) {
            partFile.delete()
            etagFile.delete()
        }

        val existingPartLen = if (partFile.isFile) partFile.length() else 0L
        val storedEtag = if (etagFile.isFile) etagFile.readText(Charsets.UTF_8).trim().ifBlank { null } else null

        val reqBuilder = Request.Builder().url(spec.httpsUrl).get()
        if (existingPartLen > 0L) {
            reqBuilder.header("Range", "bytes=$existingPartLen-")
            if (storedEtag != null) {
                reqBuilder.header("If-Range", storedEtag)
            }
        }

        val call = httpClient.newCall(reqBuilder.build())
        active.currentCall = call
        checkStopRequested(active)

        try {
            call.execute().use { response ->
                val isResume = response.code == 206 && existingPartLen > 0L
                if (!response.isSuccessful && response.code != 206) {
                    cleanupTempFiles(spec.id)
                    throw IOException("HTTP ${response.code} downloading ${spec.relativeFileName}")
                }
                response.header("ETag")?.trim()?.takeIf { it.isNotEmpty() }?.let { etag ->
                    etagFile.writeText(etag, Charsets.UTF_8)
                }

                val body = response.body ?: run {
                    cleanupTempFiles(spec.id)
                    throw IOException("Empty response body for ${spec.relativeFileName}")
                }

                var writtenForArtifact = if (isResume) existingPartLen else 0L
                if (!isResume && partFile.exists()) {
                    partFile.delete()
                }
                partFile.parentFile?.mkdirs()

                val buffer = ByteArray(16 * 1024)
                body.byteStream().use { input ->
                    FileOutputStream(partFile, isResume).use { output ->
                        while (true) {
                            checkStopRequested(active)
                            val read = input.read(buffer)
                            if (read == -1) break
                            writtenForArtifact += read
                            if (writtenForArtifact > maxCompressedBytes) {
                                output.flush()
                                throw CapExceededException(
                                    "Download exceeded maximum allowed compressed size ($maxCompressedBytes bytes)",
                                )
                            }
                            output.write(buffer, 0, read)
                            updatePackState(
                                packId,
                                PackDownloadStatus.DOWNLOADING,
                                baseBytesDownloaded + writtenForArtifact,
                                totalExpectedBytes,
                            )
                        }
                        output.flush()
                    }
                }
            }
        } catch (e: CapExceededException) {
            cleanupTempFiles(spec.id)
            throw e
        } catch (e: IOException) {
            if (!active.pauseRequested && !active.cancelRequested && !active.meteredPaused) {
                cleanupTempFiles(spec.id)
            }
            throw e
        } finally {
            active.currentCall = null
        }

        checkStopRequested(active)
        updatePackState(
            packId,
            PackDownloadStatus.VERIFYING_SHA256,
            baseBytesDownloaded + spec.compressedBytes,
            totalExpectedBytes,
        )

        val finalCandidate: File = if (spec.isGzipped) {
            decompressWithLimit(spec, partFile, tmpFile, active)
            tmpFile
        } else {
            partFile
        }

        val shaOk = try {
            ModelManifest.verifySha256(finalCandidate, spec.sha256Hex)
        } catch (t: Throwable) {
            cleanupTempFiles(spec.id)
            throw t
        }
        if (!shaOk) {
            cleanupTempFiles(spec.id)
            throw IOException("SHA-256 verification failed for ${spec.relativeFileName}")
        }

        atomicInstall(finalCandidate, targetFile)
        cleanupTempFiles(spec.id)
    }

    private fun decompressWithLimit(
        spec: ModelArtifactSpec,
        gzFile: File,
        outFile: File,
        active: ActiveDownload,
    ) {
        if (outFile.exists()) outFile.delete()
        val buffer = ByteArray(16 * 1024)
        var totalOut = 0L
        try {
            GZIPInputStream(gzFile.inputStream().buffered()).use { gzipIn ->
                FileOutputStream(outFile).use { output ->
                    while (true) {
                        checkStopRequested(active)
                        val read = gzipIn.read(buffer)
                        if (read == -1) break
                        totalOut += read
                        if (totalOut > spec.uncompressedBytes) {
                            throw IOException(
                                "Decompressed ${spec.relativeFileName} exceeds limit (${spec.uncompressedBytes} bytes)",
                            )
                        }
                        output.write(buffer, 0, read)
                    }
                    output.flush()
                }
            }
        } catch (t: Throwable) {
            cleanupTempFiles(spec.id)
            throw t
        }
    }

    private fun atomicInstall(source: File, destination: File) {
        val parent = destination.parentFile ?: error("Missing parent dir for ${destination.path}")
        parent.mkdirs()
        if (source.renameTo(destination)) {
            return
        }
        val staging = File(parent, "${destination.name}.installing")
        if (staging.exists()) staging.delete()
        try {
            source.inputStream().use { input ->
                FileOutputStream(staging).use { output ->
                    input.copyTo(output)
                    output.fd.sync()
                }
            }
            if (destination.exists()) {
                destination.delete()
            }
            check(staging.renameTo(destination)) {
                "Failed to atomically move ${staging.path} to ${destination.path}"
            }
        } catch (t: Throwable) {
            staging.delete()
            throw t
        }
    }

    private fun checkStopRequested(active: ActiveDownload) {
        if (active.cancelRequested) throw CancellationException("Download cancelled")
        if (active.pauseRequested) throw CancellationException("Download paused")
        if (active.meteredPaused) throw IOException("Paused: switched to metered network")
    }

    private fun registerMeteredMonitor(onMetered: () -> Unit): Closeable {
        if (networkMonitorFactory != null) {
            return networkMonitorFactory.invoke(onMetered)
        }
        val ctx = context ?: return Closeable {}
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return Closeable {}
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) {
                if (!networkCapabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)) {
                    onMetered()
                }
            }
        }
        val registered = runCatching { cm.registerDefaultNetworkCallback(callback) }.isSuccess
        return Closeable {
            if (registered) {
                runCatching { cm.unregisterNetworkCallback(callback) }
            }
        }
    }

    private fun partFileFor(id: ModelArtifactId): File =
        File(downloadsCacheDir, "${id.name.lowercase(Locale.ROOT)}.part")

    private fun tmpFileFor(id: ModelArtifactId): File =
        File(downloadsCacheDir, "${id.name.lowercase(Locale.ROOT)}.tmp")

    private fun etagFileFor(id: ModelArtifactId): File =
        File(downloadsCacheDir, "${id.name.lowercase(Locale.ROOT)}.etag")

    private fun cleanupTempFiles(id: ModelArtifactId) {
        partFileFor(id).delete()
        tmpFileFor(id).delete()
        etagFileFor(id).delete()
    }

    private fun artifactsForPack(packId: ModelPackId): List<ModelArtifactId> = when (packId) {
        ModelPackId.FACE_PACK -> listOf(
            ModelArtifactId.YUNET_2023MAR,
            ModelArtifactId.SFACE_2021DEC_INT8,
        )
        ModelPackId.SIGLIP2_PACK -> listOf(
            ModelArtifactId.SIGLIP2_VISION_INT8,
            selectSigLipTextArtifact(ramBytesProvider(), isArm64Provider()),
            ModelArtifactId.SIGLIP2_TOKENIZER_MODEL,
        )
        ModelPackId.GEONAMES_CITIES5000 -> listOf(
            ModelArtifactId.GEONAMES_CITIES5000_DB,
        )
    }

    private fun allPossibleArtifactsForPack(packId: ModelPackId): List<ModelArtifactId> = when (packId) {
        ModelPackId.FACE_PACK -> listOf(
            ModelArtifactId.YUNET_2023MAR,
            ModelArtifactId.SFACE_2021DEC_INT8,
        )
        ModelPackId.SIGLIP2_PACK -> listOf(
            ModelArtifactId.SIGLIP2_VISION_INT8,
            ModelArtifactId.SIGLIP2_TEXT_Q4,
            ModelArtifactId.SIGLIP2_TEXT_INT8,
            ModelArtifactId.SIGLIP2_TOKENIZER_MODEL,
        )
        ModelPackId.GEONAMES_CITIES5000 -> listOf(
            ModelArtifactId.GEONAMES_CITIES5000_DB,
        )
    }

    private fun primaryArtifactForPack(packId: ModelPackId): ModelArtifactId = when (packId) {
        ModelPackId.FACE_PACK -> ModelArtifactId.YUNET_2023MAR
        ModelPackId.SIGLIP2_PACK -> ModelArtifactId.SIGLIP2_VISION_INT8
        ModelPackId.GEONAMES_CITIES5000 -> ModelArtifactId.GEONAMES_CITIES5000_DB
    }

    private fun activeMetaKeyForPack(packId: ModelPackId): String = when (packId) {
        ModelPackId.FACE_PACK -> META_ACTIVE_FACE_VER
        ModelPackId.SIGLIP2_PACK -> META_ACTIVE_SEMANTIC_VER
        ModelPackId.GEONAMES_CITIES5000 -> META_ACTIVE_GEO_VER
    }

    private fun pipelineNameForPack(packId: ModelPackId): String = when (packId) {
        ModelPackId.FACE_PACK -> "FACE"
        ModelPackId.SIGLIP2_PACK -> "SEMANTIC"
        ModelPackId.GEONAMES_CITIES5000 -> "GEO"
    }

    private fun isPackCurrentlyActiveAndInstalled(packId: ModelPackId): Boolean =
        artifactsForPack(packId).all { installedFile(it) != null }

    /**
     * Pure filesystem scan (never opens SQLCipher) returning the manifest version if installed,
     * otherwise the first sorted version subdirectory containing `spec.relativeFileName`.
     */
    private fun installedVersionOnDisk(id: ModelArtifactId): String? {
        val spec = specProvider(id)
        if (!ModelManifest.validateRelativeFileName(spec.relativeFileName)) return null
        val manifestTarget = runCatching { ModelManifest.versionedArtifactPath(modelsRoot, spec) }.getOrNull()
        if (manifestTarget != null && manifestTarget.isFile) return spec.version

        val artifactDir = File(modelsRoot, id.name.lowercase(Locale.ROOT))
        val versionDirs = artifactDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: return null
        return versionDirs.firstOrNull { dir ->
            File(dir, spec.relativeFileName).isFile
        }?.name
    }

    private fun initialPackStates(): Map<ModelPackId, PackDownloadState> =
        ModelPackId.entries.associateWith { packId ->
            val required = artifactsForPack(packId)
            val allOnDisk = required.all { installedVersionOnDisk(it) != null }
            if (allOnDisk) {
                val totalBytes = required.sumOf { specProvider(it).compressedBytes }
                PackDownloadState(
                    packId = packId,
                    status = PackDownloadStatus.INSTALLED,
                    bytesDownloaded = totalBytes,
                    totalBytes = totalBytes,
                )
            } else {
                PackDownloadState(
                    packId = packId,
                    status = PackDownloadStatus.NOT_INSTALLED,
                )
            }
        }

    private fun updatePackState(
        packId: ModelPackId,
        status: PackDownloadStatus,
        bytesDownloaded: Long = 0L,
        totalBytes: Long = 0L,
        errorMessage: String? = null,
    ) {
        _packStates.update { current ->
            current + (
                packId to PackDownloadState(
                    packId = packId,
                    status = status,
                    bytesDownloaded = bytesDownloaded,
                    totalBytes = totalBytes,
                    errorMessage = errorMessage,
                )
                )
        }
    }

    private class CapExceededException(message: String) : IOException(message)

    companion object {
        const val META_ACTIVE_FACE_VER = "active_face_model_ver"
        const val META_ACTIVE_SEMANTIC_VER = "active_semantic_model_ver"
        const val META_ACTIVE_GEO_VER = "active_geo_db_ver"

        fun activeArtifactMetaKey(id: ModelArtifactId): String =
            "active_${id.name.lowercase(Locale.ROOT)}_ver"
    }
}
