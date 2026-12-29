package app.inphotomaniak.ml.indexing

import android.app.job.JobParameters
import android.app.job.JobService
import android.os.Build
import app.inphotomaniak.ml.ui.MlRuntime
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * API 34+ User-Initiated Data Transfer (UIDT) job for explicit "Index now".
 * Stops cleanly without blocking the main thread in `onStopJob()`.
 */
class MlIndexNowJobService : JobService() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var activeJob: Job? = null

    @Volatile
    private var stopRequested: Boolean = false

    override fun onStartJob(params: JobParameters): Boolean {
        if (!app.inphotomaniak.ml.prefs.MlPreferences(applicationContext).mlEnabled) {
            MlIndexingRuntimeRegistry.orchestrator?.setIndexingActive(false)
            return false
        }
        if (MlIndexingRuntimeRegistry.orchestrator == null || MlIndexingRuntimeRegistry.runner == null) {
            MlRuntime.ensureHeadlessInitialized(applicationContext)
        }
        val orchestrator = MlIndexingRuntimeRegistry.orchestrator
        val runner = MlIndexingRuntimeRegistry.runner
        if (orchestrator == null || runner == null || orchestrator.isCancelled()) {
            orchestrator?.setIndexingActive(false)
            return false
        }
        stopRequested = false
        orchestrator.setIndexingActive(true)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val notification = MlIndexingNotifications.buildNotification(this, 0, 0)
            setNotification(
                params,
                MlIndexingNotifications.NOTIFICATION_ID,
                notification,
                JOB_END_NOTIFICATION_POLICY_DETACH,
            )
        }

        val job = scope.launch {
            val myJob = currentCoroutineContext()[Job]
            var reschedule = false
            try {
                val outcome = runner.runChunk(
                    isStopped = { stopRequested || orchestrator.isCancelled() },
                    enforceDeadline = false,
                )
                reschedule = outcome is ChunkOutcome.Retry ||
                    (outcome is ChunkOutcome.MorePending && !orchestrator.isCancelled())
            } catch (_: CancellationException) {
                reschedule = !orchestrator.isCancelled()
            } finally {
                MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(myJob)
                withContext(NonCancellable) {
                    runner.unloadAll()
                    if (activeJob === myJob || activeJob == null) {
                        orchestrator.setIndexingActive(false)
                        MlIndexingNotifications.cancelNotification(this@MlIndexNowJobService)
                    }
                }
                jobFinished(params, reschedule)
            }
        }
        activeJob = job
        MlIndexingRuntimeRegistry.activeIndexingJob = job
        return true
    }

    override fun onStopJob(params: JobParameters): Boolean {
        stopRequested = true
        val job = activeJob
        activeJob = null
        val runner = MlIndexingRuntimeRegistry.runner
        val orchestrator = MlIndexingRuntimeRegistry.orchestrator

        job?.cancel()
        // Dispatch bounded flush off the main thread so ANR watchdog is never tripped.
        val cleanupScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        cleanupScope.launch {
            try {
                withTimeoutOrNull(STOP_FLUSH_TIMEOUT_MS) {
                    job?.join()
                    runner?.unloadAll()
                }
            } finally {
                MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(job)
                orchestrator?.setIndexingActive(false)
                MlIndexingNotifications.cancelNotification(this@MlIndexNowJobService)
                cleanupScope.cancel()
            }
        }
        return orchestrator?.isCancelled() != true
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

    internal suspend fun stopAndFlushForTest(
        work: suspend () -> Unit,
        onCleanup: suspend () -> Unit,
        timeoutMs: Long = STOP_FLUSH_TIMEOUT_MS,
    ): Boolean {
        val testJob = scope.launch { work() }
        testJob.cancel()
        val finished = withTimeoutOrNull(timeoutMs) {
            testJob.join()
            onCleanup()
            true
        }
        return finished == true
    }

    companion object {
        const val JOB_ID = 4102
        const val STOP_FLUSH_TIMEOUT_MS = 1800L
    }
}
