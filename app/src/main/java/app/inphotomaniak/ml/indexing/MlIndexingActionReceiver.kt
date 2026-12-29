package app.inphotomaniak.ml.indexing

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import app.inphotomaniak.ml.ui.MlRuntime

class MlIndexingActionReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (MlIndexingRuntimeRegistry.orchestrator == null) {
            MlRuntime.ensureHeadlessInitialized(context)
        }
        val orchestrator = MlIndexingRuntimeRegistry.orchestrator ?: return
        when (intent.action) {
            MlIndexingNotifications.ACTION_PAUSE_ML -> orchestrator.pauseManually()
            MlIndexingNotifications.ACTION_CANCEL_ML -> orchestrator.cancelIndexing()
        }
    }
}
