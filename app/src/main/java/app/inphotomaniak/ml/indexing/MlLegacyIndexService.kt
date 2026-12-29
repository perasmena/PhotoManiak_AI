package app.inphotomaniak.ml.indexing

import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import app.inphotomaniak.ml.ui.MlRuntime
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * API 26–33 `dataSync` foreground service for explicit "Index now",
 * strictly bounded by a 20-minute self-watchdog timer.
 */
class MlLegacyIndexService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var activeJob: Job? = null

    @Volatile
    private var stopRequested: Boolean = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (!app.inphotomaniak.ml.prefs.MlPreferences(applicationContext).mlEnabled) {
            MlIndexingRuntimeRegistry.orchestrator?.setIndexingActive(false)
            stopSelf(startId)
            return START_NOT_STICKY
        }
        if (MlIndexingRuntimeRegistry.orchestrator == null || MlIndexingRuntimeRegistry.runner == null) {
            MlRuntime.ensureHeadlessInitialized(applicationContext)
        }
        val orchestrator = MlIndexingRuntimeRegistry.orchestrator
        val runner = MlIndexingRuntimeRegistry.runner
        if (orchestrator == null || runner == null || orchestrator.isCancelled()) {
            orchestrator?.setIndexingActive(false)
            stopSelf(startId)
            return START_NOT_STICKY
        }

        val notification = MlIndexingNotifications.buildNotification(this, 0, 0)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                MlIndexingNotifications.NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
        } else {
            startForeground(MlIndexingNotifications.NOTIFICATION_ID, notification)
        }

        val timeoutMs = MlIndexingRuntimeRegistry.legacyWatchdogOverrideMs ?: WATCHDOG_TIMEOUT_MS
        activeJob?.cancel()
        stopRequested = false
        orchestrator.setIndexingActive(true)
        val job = scope.launch {
            val myJob = currentCoroutineContext()[Job]
            try {
                runWithWatchdog(
                    timeoutMs = timeoutMs,
                    onRequestStop = { stopRequested = true },
                    work = {
                        runner.runChunk(
                            isStopped = { stopRequested || orchestrator.isCancelled() },
                            enforceDeadline = false,
                        )
                    },
                    onCleanup = { _ ->
                        runner.unloadAll()
                        if (activeJob === myJob) {
                            orchestrator.setIndexingActive(false)
                            MlIndexingNotifications.cancelNotification(this@MlLegacyIndexService)
                            stopForeground(STOP_FOREGROUND_REMOVE)
                            stopSelf(startId)
                        }
                    },
                )
            } finally {
                MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(myJob)
                if (activeJob === myJob) {
                    orchestrator.setIndexingActive(false)
                }
            }
        }
        activeJob = job
        MlIndexingRuntimeRegistry.activeIndexingJob = job
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        stopRequested = true
        val job = activeJob
        activeJob = null
        job?.cancel()
        MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(job)
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        const val WATCHDOG_TIMEOUT_MS: Long = 20L * 60_000L
        const val WATCHDOG_GRACE_MS: Long = 500L

        internal suspend fun runWithWatchdog(
            timeoutMs: Long,
            onRequestStop: () -> Unit = {},
            work: suspend () -> Unit,
            onCleanup: suspend (timedOut: Boolean) -> Unit,
        ) {
            var timedOut = false
            try {
                coroutineScope {
                    val workerJob = launch { work() }
                    val watchdogJob = launch {
                        delay(timeoutMs)
                        timedOut = true
                        // Signal cooperative stop BEFORE cancelling so runner exits cleanly at batch boundary.
                        onRequestStop()
                        val exitedCleanly = withTimeoutOrNull(WATCHDOG_GRACE_MS) {
                            workerJob.join()
                            true
                        }
                        if (exitedCleanly == null) {
                            workerJob.cancel()
                            withTimeoutOrNull(WATCHDOG_GRACE_MS) {
                                workerJob.join()
                            }
                        }
                    }
                    workerJob.join()
                    watchdogJob.cancel()
                }
            } catch (_: CancellationException) {
                // External cancellation (e.g. stopService / onDestroy); keep timedOut as-is.
            } finally {
                withContext(NonCancellable) {
                    onCleanup(timedOut)
                }
            }
        }
    }
}
