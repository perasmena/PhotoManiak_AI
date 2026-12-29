package app.inphotomaniak.ml.indexing

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.app.NotificationCompat

object MlIndexingNotifications {
    const val CHANNEL_ID = "ml_indexing"
    const val CHANNEL_NAME = "On-device indexing"
    const val NOTIFICATION_ID = 4101
    const val ACTION_PAUSE_ML = "app.inphotomaniak.action.PAUSE_ML"
    const val ACTION_CANCEL_ML = "app.inphotomaniak.action.CANCEL_ML"

    fun ensureChannel(context: Context) {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                CHANNEL_NAME,
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Progress for optional local photo indexing"
                setShowBadge(false)
            }
            nm.createNotificationChannel(channel)
        }
    }

    fun buildNotification(context: Context, done: Int, total: Int): Notification {
        ensureChannel(context)
        val pauseIntent = Intent(context, MlIndexingActionReceiver::class.java).apply {
            action = ACTION_PAUSE_ML
        }
        val cancelIntent = Intent(context, MlIndexingActionReceiver::class.java).apply {
            action = ACTION_CANCEL_ML
        }
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val pausePi = PendingIntent.getBroadcast(context, 1, pauseIntent, flags)
        val cancelPi = PendingIntent.getBroadcast(context, 2, cancelIntent, flags)

        return NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("On-device indexing")
            .setContentText("Indexed $done of $total photos")
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(total.coerceAtLeast(1), done.coerceIn(0, total.coerceAtLeast(1)), total <= 0)
            .addAction(android.R.drawable.ic_media_pause, "Pause", pausePi)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Cancel", cancelPi)
            .build()
    }

    fun updateProgress(context: Context, done: Int, total: Int) {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        runCatching {
            nm.notify(NOTIFICATION_ID, buildNotification(context, done, total))
        }
    }

    fun cancelNotification(context: Context) {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        runCatching { nm.cancel(NOTIFICATION_ID) }
    }
}
