package app.inphotomaniak.ml.indexing

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequest
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.OutOfQuotaPolicy
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import app.inphotomaniak.ml.ui.MlRuntime
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import java.util.concurrent.TimeUnit

class MlChunkWorker(
    appContext: Context,
    params: WorkerParameters,
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        if (!app.inphotomaniak.ml.prefs.MlPreferences(applicationContext).mlEnabled) {
            if (TAG_EXPEDITED_INDEX_NOW in tags) {
                MlIndexingRuntimeRegistry.orchestrator?.setIndexingActive(false)
            }
            return Result.success()
        }
        if (MlIndexingRuntimeRegistry.orchestrator == null || MlIndexingRuntimeRegistry.runner == null) {
            MlRuntime.ensureHeadlessInitialized(applicationContext)
        }
        val orchestrator = MlIndexingRuntimeRegistry.orchestrator
        val runner = MlIndexingRuntimeRegistry.runner
        if (orchestrator == null || runner == null || orchestrator.isCancelled()) {
            if (TAG_EXPEDITED_INDEX_NOW in tags) {
                orchestrator?.setIndexingActive(false)
            }
            return Result.success()
        }

        val isExpedited = TAG_EXPEDITED_INDEX_NOW in tags
        val myJob = currentCoroutineContext()[Job]
        MlIndexingRuntimeRegistry.activeIndexingJob = myJob
        if (isExpedited) {
            orchestrator.setIndexingActive(true)
        }

        try {
            val outcome = runner.runChunk(
                isStopped = { isStopped || orchestrator.isCancelled() },
                enforceDeadline = true,
            )

            return when (outcome) {
                is ChunkOutcome.Completed -> Result.success()
                is ChunkOutcome.MorePending -> {
                    if (shouldEnqueueContinuation(outcome, isStopped, orchestrator.isCancelled())) {
                        enqueueContinuationWork(WorkManager.getInstance(applicationContext))
                    }
                    Result.success()
                }
                is ChunkOutcome.Retry -> Result.retry()
                is ChunkOutcome.Halted -> Result.failure()
                is ChunkOutcome.Stopped -> Result.success()
            }
        } finally {
            MlIndexingRuntimeRegistry.clearActiveIndexingJobIfSame(myJob)
            if (isExpedited) {
                orchestrator.setIndexingActive(false)
            }
        }
    }

    companion object {
        const val WORK_NAME = "photomaniak_ml_chunk_work"
        const val EXPEDITED_WORK_NAME = "photomaniak_ml_expedited_work"
        const val TAG_EXPEDITED_INDEX_NOW = "photomaniak_ml_expedited_index_now"
        const val BACKOFF_MINUTES = 15L

        val CHARGING_WIFI_CONSTRAINTS: Constraints = Constraints.Builder()
            .setRequiresCharging(true)
            .setRequiredNetworkType(NetworkType.UNMETERED)
            .setRequiresBatteryNotLow(true)
            .build()

        fun buildChunkRequest(): OneTimeWorkRequest =
            OneTimeWorkRequestBuilder<MlChunkWorker>()
                .setConstraints(CHARGING_WIFI_CONSTRAINTS)
                .setBackoffCriteria(BackoffPolicy.LINEAR, BACKOFF_MINUTES, TimeUnit.MINUTES)
                .build()

        fun buildExpeditedFallbackRequest(): OneTimeWorkRequest =
            OneTimeWorkRequestBuilder<MlChunkWorker>()
                .addTag(TAG_EXPEDITED_INDEX_NOW)
                .setExpedited(OutOfQuotaPolicy.RUN_AS_NON_EXPEDITED_WORK_REQUEST)
                .setConstraints(
                    Constraints.Builder()
                        .setRequiredNetworkType(NetworkType.CONNECTED)
                        .build(),
                )
                .setBackoffCriteria(BackoffPolicy.LINEAR, BACKOFF_MINUTES, TimeUnit.MINUTES)
                .build()

        fun enqueueDefaultChargingWork(workManager: WorkManager) {
            workManager.enqueueUniqueWork(
                WORK_NAME,
                ExistingWorkPolicy.KEEP,
                buildChunkRequest(),
            )
        }

        fun enqueueContinuationWork(workManager: WorkManager) {
            workManager.enqueueUniqueWork(
                WORK_NAME,
                ExistingWorkPolicy.APPEND_OR_REPLACE,
                buildChunkRequest(),
            )
        }

        fun enqueueExpeditedFallback(workManager: WorkManager) {
            workManager.enqueueUniqueWork(
                EXPEDITED_WORK_NAME,
                ExistingWorkPolicy.REPLACE,
                buildExpeditedFallbackRequest(),
            )
        }

        fun shouldEnqueueContinuation(
            outcome: ChunkOutcome,
            isStopped: Boolean,
            isCancelled: Boolean,
        ): Boolean = outcome is ChunkOutcome.MorePending && !isStopped && !isCancelled
    }
}
