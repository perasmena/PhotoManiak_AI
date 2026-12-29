package app.inphotomaniak.ml.indexing

import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import androidx.core.content.ContextCompat
import androidx.work.WorkManager
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.db.MlIndexDb
import app.inphotomaniak.ml.host.CheckpointRow
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.ModelManager
import app.inphotomaniak.ml.prefs.MlPreferences
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.maplibre.android.MapLibre
import org.maplibre.android.offline.OfflineManager
import java.io.File
import java.security.KeyStore
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume

object MlIndexingRuntimeRegistry {
    @Volatile
    var orchestrator: MlIndexingOrchestrator? = null

    @Volatile
    var runner: MlIndexingRunner? = null

    @Volatile
    var activeIndexingJob: Job? = null

    @Volatile
    internal var legacyWatchdogOverrideMs: Long? = null

    fun clearActiveIndexingJobIfSame(job: Job?) {
        if (job != null && activeIndexingJob === job) {
            activeIndexingJob = null
        }
    }

    fun clear() {
        orchestrator = null
        runner = null
        activeIndexingJob = null
        legacyWatchdogOverrideMs = null
    }
}

interface MlIndexingOrchestrator {
    val isIndexing: StateFlow<Boolean>
    fun isCancelled(): Boolean
    fun setIndexingActive(active: Boolean) {}
    fun scheduleDefaultChargingWork()
    fun startIndexNow(allowMetered: Boolean)
    fun pauseManually()
    fun cancelIndexing()
    suspend fun cancelAndAwaitForPackDeletion() {
        cancelIndexing()
    }
    suspend fun clearMlIndex()
    suspend fun cancelAllAndWipeOnSignOut()
}

class DefaultMlIndexingOrchestrator(
    private val context: Context,
    private val mlIndexDb: MlIndexDb,
    private val modelManager: ModelManager,
    private val coordinator: InferenceSessionCoordinator,
    private val keyAlias: String = EncryptedMlIndexDb.DEFAULT_KEY_ALIAS,
    private val keyPrefsName: String = EncryptedMlIndexDb.DEFAULT_PREFS_NAME,
    private val settingsPrefsName: String = MlPreferences.PREFS_NAME,
    private val isMapLibreInitialized: () -> Boolean = { runCatching { MapLibre.hasInstance() }.getOrDefault(false) },
    private val clearMapLibreAmbientCache: suspend () -> Unit = { defaultClearMapLibreAmbientCache(context) },
    private val onUnmountMapView: () -> Unit = {},
    private val onClearLivePrefs: () -> Unit = {},
    private val cancelAndAwaitActiveIndexing: suspend () -> Unit = {
        cancelPlatformIndexingJobs(context)
    },
    private val sdkInt: Int = Build.VERSION.SDK_INT,
) : MlIndexingOrchestrator {

    private val cancelled = AtomicBoolean(false)
    private val _isIndexing = MutableStateFlow(false)
    override val isIndexing: StateFlow<Boolean> = _isIndexing.asStateFlow()

    override fun isCancelled(): Boolean = cancelled.get()

    override fun setIndexingActive(active: Boolean) {
        _isIndexing.value = active
    }

    suspend fun awaitActiveIndexingStopped(timeoutMs: Long = ACTIVE_JOB_STOP_TIMEOUT_MS) {
        val job = MlIndexingRuntimeRegistry.activeIndexingJob
        if (job != null && job.isActive) {
            job.cancel()
            withTimeoutOrNull(timeoutMs) { job.join() }
        }
        MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(job)
    }

    override fun scheduleDefaultChargingWork() {
        if (!app.inphotomaniak.ml.prefs.MlPreferences(context).mlEnabled) return
        cancelled.set(false)
        MlChunkWorker.enqueueDefaultChargingWork(WorkManager.getInstance(context))
    }

    override fun startIndexNow(allowMetered: Boolean) {
        if (!app.inphotomaniak.ml.prefs.MlPreferences(context).mlEnabled) {
            _isIndexing.value = false
            return
        }
        cancelled.set(false)
        _isIndexing.value = true

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val js = context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler
            val online = isOnline()
            val canUidt = js != null && runCatching { js.canRunUserInitiatedJobs() }.getOrDefault(false)
            if (canUidt && online) {
                val component = ComponentName(context, MlIndexNowJobService::class.java)
                val netType = if (allowMetered) {
                    JobInfo.NETWORK_TYPE_ANY
                } else {
                    JobInfo.NETWORK_TYPE_UNMETERED
                }
                val info = JobInfo.Builder(MlIndexNowJobService.JOB_ID, component)
                    .setUserInitiated(true)
                    .setRequiredNetworkType(netType)
                    .build()
                val scheduled = runCatching { js!!.schedule(info) }.getOrDefault(JobScheduler.RESULT_FAILURE)
                if (scheduled == JobScheduler.RESULT_SUCCESS) {
                    return
                }
            }
            // Offline or UIDT disallowed/rejected: fall back to expedited OneTimeWorkRequest.
            MlChunkWorker.enqueueExpeditedFallback(WorkManager.getInstance(context))
        } else {
            val intent = Intent(context, MlLegacyIndexService::class.java)
            runCatching { ContextCompat.startForegroundService(context, intent) }
                .onFailure {
                    MlChunkWorker.enqueueExpeditedFallback(WorkManager.getInstance(context))
                }
        }
    }

    override fun pauseManually() {
        cancelled.set(true)
        _isIndexing.value = false
        stopActiveIndexNowPlatform()
        val now = System.currentTimeMillis()
        for (pipeline in listOf(
            MlIndexingRunner.PIPELINE_FACE,
            MlIndexingRunner.PIPELINE_SEMANTIC,
            MlIndexingRunner.PIPELINE_GEO,
        )) {
            runCatching {
                val current = mlIndexDb.getCheckpoint(pipeline)
                if (current != null) {
                    mlIndexDb.saveCheckpoint(
                        CheckpointRow(
                            pipeline = pipeline,
                            processedCount = current.processedCount,
                            status = "PAUSED",
                            pauseReason = PauseReason.MANUAL,
                            updatedAtMs = now,
                        ),
                    )
                }
            }
        }
        MlIndexingNotifications.cancelNotification(context)
    }

    override fun cancelIndexing() {
        cancelled.set(true)
        _isIndexing.value = false
        stopActiveIndexNowPlatform()
        runCatching {
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.WORK_NAME)
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
        }
        MlIndexingNotifications.cancelNotification(context)
    }

    override suspend fun cancelAndAwaitForPackDeletion() = withContext(Dispatchers.IO) {
        cancelled.set(true)
        _isIndexing.value = false
        stopActiveIndexNowPlatform()
        runCatching {
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.WORK_NAME)
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
        }
        cancelAndAwaitActiveIndexing()
        awaitActiveIndexingStopped()
        MlIndexingNotifications.cancelNotification(context)
    }

    override suspend fun clearMlIndex() = withContext(Dispatchers.IO) {
        cancelled.set(true)
        _isIndexing.value = false
        cancelAndAwaitActiveIndexing()
        awaitActiveIndexingStopped()
        runCatching {
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.WORK_NAME)
            WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
        }
        coordinator.unloadAll()
        val encDb = mlIndexDb as? EncryptedMlIndexDb
        if (encDb != null) {
            encDb.truncateIndexTablesLocked()
        } else {
            mlIndexDb.truncateIndexTables()
        }
        MlIndexingNotifications.cancelNotification(context)
    }

    /**
     * Race-free forensic sign-out wipe strictly in Rev 4 order:
     *   1. mlIndexDb.beginWipeLatch()
     *   2. modelManager.cancelAndAwaitAllDownloads()
     *   3. cancel & await active indexing job/worker/service
     *   4. coordinator.unloadAll()
     *   5. onUnmountMapView()
     *   6. onClearLivePrefs() + deleteSharedPreferences("ml_keys") & deleteSharedPreferences("ml_settings")
     *   7. mlIndexDb.closeAndDeleteAllFiles(), delete ml_index.db*, delete cacheDir/ml_downloads/, delete Keystore alias
     *   8. clear MapLibre ambient cache (ONLY if initialized, 3 s timeout) + delete filesDir/mbgl-offline.db*
     *      (retains public filesDir/ml_models/).
     */
    override suspend fun cancelAllAndWipeOnSignOut() = withContext(Dispatchers.IO) {
        // 1. Block concurrent opens immediately.
        mlIndexDb.beginWipeLatch()
        cancelled.set(true)
        _isIndexing.value = false

        // 2. Cancel and await all active model downloads.
        modelManager.cancelAndAwaitAllDownloads()

        // 3. Cancel and await active indexing jobs / workers / legacy service.
        cancelAndAwaitActiveIndexing()
        awaitActiveIndexingStopped()
        MlIndexingNotifications.cancelNotification(context)

        // 4. Unload ORT sessions under coordinator mutex.
        coordinator.unloadAll()

        // 5. Unmount MapView callback (if currently mounted).
        runCatching { onUnmountMapView() }

        // 6. Clear live prefs and delete SharedPreferences ("ml_keys" and "ml_settings").
        runCatching { onClearLivePrefs() }
        runCatching { context.deleteSharedPreferences(keyPrefsName) }
        runCatching { context.deleteSharedPreferences(settingsPrefsName) }

        // 7. Close & delete encrypted DB files, ml_downloads cache, and Keystore alias.
        mlIndexDb.closeAndDeleteAllFiles()
        deleteDbFilesAndKeystore(context, EncryptedMlIndexDb.DEFAULT_DB_NAME, keyAlias)
        runCatching { File(context.cacheDir, "ml_downloads").deleteRecursively() }

        // 8. Clear MapLibre ambient cache ONLY if initialized (3 s timeout), then delete mbgl-offline.db*.
        if (isMapLibreInitialized()) {
            withTimeoutOrNull(MAP_CACHE_CLEAR_TIMEOUT_MS) {
                runCatching { clearMapLibreAmbientCache() }
            }
        }
        deleteMapLibreOfflineFiles(context.filesDir)
    }

    private fun stopActiveIndexNowPlatform() {
        runCatching {
            val js = context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler
            js?.cancel(MlIndexNowJobService.JOB_ID)
        }
        runCatching {
            context.stopService(Intent(context, MlLegacyIndexService::class.java))
        }
    }

    private fun isOnline(): Boolean {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return false
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    private fun deleteKeystoreAliasQuietly() {
        runCatching {
            val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            if (ks.containsAlias(keyAlias)) {
                ks.deleteEntry(keyAlias)
            }
        }
    }

    companion object {
        const val MAP_CACHE_CLEAR_TIMEOUT_MS = 3_000L
        const val ACTIVE_JOB_STOP_TIMEOUT_MS = 5_000L
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private val MBGL_OFFLINE_SUFFIXES = listOf("", "-wal", "-shm", "-journal")

        fun deleteMapLibreOfflineFiles(filesDir: File) {
            for (suffix in MBGL_OFFLINE_SUFFIXES) {
                val target = File(filesDir, "mbgl-offline.db$suffix")
                if (target.exists()) target.delete()
            }
        }

        fun deleteDbFilesAndKeystore(
            context: Context,
            dbName: String = EncryptedMlIndexDb.DEFAULT_DB_NAME,
            keyAlias: String = EncryptedMlIndexDb.DEFAULT_KEY_ALIAS,
        ) {
            runCatching {
                val dbFile = context.getDatabasePath(dbName)
                for (suffix in MBGL_OFFLINE_SUFFIXES) {
                    val target = File(dbFile.absolutePath + suffix)
                    if (target.exists()) target.delete()
                }
            }
            runCatching {
                val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
                if (ks.containsAlias(keyAlias)) {
                    ks.deleteEntry(keyAlias)
                }
            }
        }

        private suspend fun defaultClearMapLibreAmbientCache(context: Context) {
            suspendCancellableCoroutine<Unit> { cont ->
                val offlineManager = OfflineManager.getInstance(context)
                offlineManager.clearAmbientCache(
                    object : OfflineManager.FileSourceCallback {
                        override fun onSuccess() {
                            if (cont.isActive) cont.resume(Unit)
                        }

                        override fun onError(message: String) {
                            if (cont.isActive) cont.resume(Unit)
                        }
                    },
                )
            }
        }

        internal fun cancelPlatformIndexingJobs(context: Context) {
            runCatching {
                WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.WORK_NAME)
                WorkManager.getInstance(context).cancelUniqueWork(MlChunkWorker.EXPEDITED_WORK_NAME)
            }
            runCatching {
                val js = context.getSystemService(Context.JOB_SCHEDULER_SERVICE) as? JobScheduler
                js?.cancel(MlIndexNowJobService.JOB_ID)
            }
            runCatching {
                context.stopService(Intent(context, MlLegacyIndexService::class.java))
            }
        }
    }
}
