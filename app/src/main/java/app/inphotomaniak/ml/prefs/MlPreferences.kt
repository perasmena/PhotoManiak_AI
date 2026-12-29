package app.inphotomaniak.ml.prefs

import android.content.Context
import android.content.SharedPreferences
import app.inphotomaniak.ml.ui.MlUiState

class MlPreferences private constructor(
    private val prefsProvider: () -> SharedPreferences,
    @Suppress("UNUSED_PARAMETER") marker: Unit,
) {
    constructor(prefs: SharedPreferences) : this({ prefs }, Unit)

    constructor(context: Context) : this(
        context.applicationContext.let { appCtx ->
            { appCtx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE) }
        },
        Unit,
    )

    private val prefs: SharedPreferences
        get() = prefsProvider()

    private val cwEpochLock = Any()

    var mlEnabled: Boolean
        get() = prefs.getBoolean(KEY_ML_ENABLED, false)
        set(value) {
            check(prefs.edit().putBoolean(KEY_ML_ENABLED, value).commit())
        }

    var wifiOnlyDownloads: Boolean
        get() = prefs.getBoolean(KEY_WIFI_ONLY_DOWNLOADS, true)
        set(value) {
            check(prefs.edit().putBoolean(KEY_WIFI_ONLY_DOWNLOADS, value).commit())
        }

    var memoriesEnabled: Boolean
        get() = prefs.getBoolean(KEY_MEMORIES_ENABLED, true)
        set(value) {
            check(prefs.edit().putBoolean(KEY_MEMORIES_ENABLED, value).commit())
        }

    var minFacesThreshold: Int
        get() = prefs.getInt(KEY_MIN_FACES_THRESHOLD, DEFAULT_MIN_FACES_THRESHOLD)
        set(value) {
            check(prefs.edit().putInt(KEY_MIN_FACES_THRESHOLD, value).commit())
        }

    var mapTilesEnabled: Boolean
        get() = prefs.getBoolean(KEY_MAP_TILES_ENABLED, false)
        set(value) {
            check(prefs.edit().putBoolean(KEY_MAP_TILES_ENABLED, value).commit())
        }

    var mapStyleUrl: String
        get() = prefs.getString(KEY_MAP_STYLE_URL, DEFAULT_MAP_STYLE_URL) ?: DEFAULT_MAP_STYLE_URL
        set(value) {
            check(prefs.edit().putString(KEY_MAP_STYLE_URL, value).commit())
        }

    var backendLatched: String?
        get() = prefs.getString(KEY_BACKEND_LATCHED, null)
        set(value) {
            check(prefs.edit().putString(KEY_BACKEND_LATCHED, value).commit())
        }

    var backendReason: String?
        get() = prefs.getString(KEY_BACKEND_REASON, null)
        set(value) {
            check(prefs.edit().putString(KEY_BACKEND_REASON, value).commit())
        }

    var backendBuildFp: String?
        get() = prefs.getString(KEY_BACKEND_BUILD_FP, null)
        set(value) {
            check(prefs.edit().putString(KEY_BACKEND_BUILD_FP, value).commit())
        }

    var selftestPassedFp: String?
        get() = prefs.getString(KEY_SELFTEST_PASSED_FP, null)
        set(value) {
            check(prefs.edit().putString(KEY_SELFTEST_PASSED_FP, value).commit())
        }

    var selftestPassedFpFace: String?
        get() = prefs.getString(KEY_SELFTEST_PASSED_FP_FACE, null)
        set(value) {
            check(prefs.edit().putString(KEY_SELFTEST_PASSED_FP_FACE, value).commit())
        }

    var selftestPassedFpVision: String?
        get() = prefs.getString(KEY_SELFTEST_PASSED_FP_VISION, null)
        set(value) {
            check(prefs.edit().putString(KEY_SELFTEST_PASSED_FP_VISION, value).commit())
        }

    var selftestPassedFpText: String?
        get() = prefs.getString(KEY_SELFTEST_PASSED_FP_TEXT, null)
        set(value) {
            check(prefs.edit().putString(KEY_SELFTEST_PASSED_FP_TEXT, value).commit())
        }

    var thermalPausedV26: Boolean
        get() = prefs.getBoolean(KEY_THERMAL_PAUSED_V26, false)
        set(value) {
            check(prefs.edit().putBoolean(KEY_THERMAL_PAUSED_V26, value).commit())
        }

    val cwEpoch: Long
        get() = synchronized(cwEpochLock) {
            prefs.getLong(KEY_CW_EPOCH, 0L)
        }

    fun incrementCwEpoch(): Long = synchronized(cwEpochLock) {
        val next = prefs.getLong(KEY_CW_EPOCH, 0L) + 1L
        check(prefs.edit().putLong(KEY_CW_EPOCH, next).commit())
        next
    }

    fun clear() = synchronized(cwEpochLock) {
        check(prefs.edit().clear().commit())
    }

    companion object {
        const val PREFS_NAME = "ml_settings"
        const val DEFAULT_MIN_FACES_THRESHOLD = 3
        const val DEFAULT_MAP_STYLE_URL = MlUiState.DEFAULT_MAP_STYLE_URL

        const val KEY_ML_ENABLED = "ml_enabled"
        const val KEY_WIFI_ONLY_DOWNLOADS = "ml_wifi_only_downloads"
        const val KEY_MEMORIES_ENABLED = "ml_memories_enabled"
        const val KEY_MIN_FACES_THRESHOLD = "ml_min_faces_threshold"
        const val KEY_MAP_TILES_ENABLED = "ml_map_tiles_enabled"
        const val KEY_MAP_STYLE_URL = "ml_map_style_url"
        const val KEY_BACKEND_LATCHED = "ml_backend_latched"
        const val KEY_BACKEND_REASON = "ml_backend_reason"
        const val KEY_BACKEND_BUILD_FP = "ml_backend_build_fp"
        const val KEY_SELFTEST_PASSED_FP = "ml_selftest_passed_fp"
        const val KEY_SELFTEST_PASSED_FP_FACE = "ml_selftest_passed_fp_face"
        const val KEY_SELFTEST_PASSED_FP_VISION = "ml_selftest_passed_fp_vision"
        const val KEY_SELFTEST_PASSED_FP_TEXT = "ml_selftest_passed_fp_text"
        const val KEY_THERMAL_PAUSED_V26 = "ml_thermal_paused_v26"
        const val KEY_CW_EPOCH = "ml_cw_epoch"
    }
}
