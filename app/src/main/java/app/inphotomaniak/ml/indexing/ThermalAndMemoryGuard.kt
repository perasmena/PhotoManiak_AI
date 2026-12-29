package app.inphotomaniak.ml.indexing

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import app.inphotomaniak.ml.host.PauseReason
import app.inphotomaniak.ml.prefs.MlPreferences

data class GuardCheckResult(
    val allowed: Boolean,
    val pauseReason: PauseReason? = null,
)

interface ThermalAndMemoryGuard {
    fun checkCanContinue(): GuardCheckResult
}

object ThermalAndMemoryGuardEvaluator {
    const val MIN_FREE_MEMORY_BYTES: Long = 250L * 1024L * 1024L
    const val MIN_FREE_STORAGE_BYTES: Long = 250L * 1024L * 1024L
    const val API26_TEMP_PAUSE_THRESHOLD: Int = 400 // 40.0 C (tenths of a degree)
    const val API26_TEMP_RESUME_THRESHOLD: Int = 360 // 36.0 C (tenths of a degree)
    const val THERMAL_STATUS_MODERATE: Int = 2 // PowerManager.THERMAL_STATUS_MODERATE

    fun evaluateApi29PlusThermal(thermalStatus: Int): Boolean =
        thermalStatus >= THERMAL_STATUS_MODERATE

    /**
     * Returns `(shouldPause, nextPersistedLatch)`.
     * If sticky battery intent is unavailable (`null`), returns `shouldPause = false` (allowed).
     */
    fun evaluateApi26ThermalHysteresis(
        batteryTempTenthsC: Int?,
        wasPaused: Boolean,
    ): Pair<Boolean, Boolean> {
        if (batteryTempTenthsC == null) {
            return false to wasPaused
        }
        return when {
            batteryTempTenthsC >= API26_TEMP_PAUSE_THRESHOLD -> true to true
            batteryTempTenthsC <= API26_TEMP_RESUME_THRESHOLD -> false to false
            else -> wasPaused to wasPaused
        }
    }

    fun evaluate(
        thermalPaused: Boolean,
        lowMemoryFlag: Boolean,
        availMemBytes: Long,
        usableStorageBytes: Long,
    ): GuardCheckResult = when {
        thermalPaused -> GuardCheckResult(allowed = false, pauseReason = PauseReason.THERMAL)
        lowMemoryFlag || availMemBytes < MIN_FREE_MEMORY_BYTES ->
            GuardCheckResult(allowed = false, pauseReason = PauseReason.LOW_MEMORY)
        usableStorageBytes < MIN_FREE_STORAGE_BYTES ->
            GuardCheckResult(allowed = false, pauseReason = PauseReason.STORAGE_LOW)
        else -> GuardCheckResult(allowed = true, pauseReason = null)
    }
}

class DefaultThermalAndMemoryGuard(
    private val context: Context,
    private val mlPrefs: MlPreferences,
    private val sdkInt: Int = Build.VERSION.SDK_INT,
) : ThermalAndMemoryGuard {

    override fun checkCanContinue(): GuardCheckResult {
        val thermalPaused = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && sdkInt >= Build.VERSION_CODES.Q) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            val status = pm?.currentThermalStatus ?: PowerManager.THERMAL_STATUS_NONE
            ThermalAndMemoryGuardEvaluator.evaluateApi29PlusThermal(status)
        } else {
            val sticky = runCatching {
                context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            }.getOrNull()
            val rawTemp = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                ?.takeIf { it != Int.MIN_VALUE }
            val (shouldPause, nextLatch) = ThermalAndMemoryGuardEvaluator.evaluateApi26ThermalHysteresis(
                batteryTempTenthsC = rawTemp,
                wasPaused = mlPrefs.thermalPausedV26,
            )
            if (nextLatch != mlPrefs.thermalPausedV26) {
                mlPrefs.thermalPausedV26 = nextLatch
            }
            shouldPause
        }

        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        am?.getMemoryInfo(memInfo)

        val usableSpace = runCatching { context.filesDir.usableSpace }.getOrDefault(Long.MAX_VALUE)

        return ThermalAndMemoryGuardEvaluator.evaluate(
            thermalPaused = thermalPaused,
            lowMemoryFlag = memInfo.lowMemory,
            availMemBytes = if (am != null) memInfo.availMem else Long.MAX_VALUE,
            usableStorageBytes = usableSpace,
        )
    }
}
