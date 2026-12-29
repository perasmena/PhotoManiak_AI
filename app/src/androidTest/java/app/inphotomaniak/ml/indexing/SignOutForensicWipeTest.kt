package app.inphotomaniak.ml.indexing

import android.content.Context
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.db.EncryptedMlIndexDb
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.HostMediaAsset
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.models.InferenceSessionCoordinator
import app.inphotomaniak.ml.models.ModelManager
import app.inphotomaniak.ml.prefs.MlPreferences
import app.inphotomaniak.ml.vector.GemmaTokenizer
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import ai.onnxruntime.OrtSession
import java.io.File
import java.security.KeyStore

@RunWith(AndroidJUnit4::class)
class SignOutForensicWipeTest {

    private lateinit var context: Context
    private val testDbName = "test_wipe_ml_index.db"
    private val testKeyPrefs = "ml_keys"
    private val testSettingsPrefs = "ml_settings"
    private val testKeyAlias = "test_wipe_ml_db_key"
    private lateinit var db: EncryptedMlIndexDb

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        cleanupAll()
        db = EncryptedMlIndexDb(context, testKeyAlias, testDbName, testKeyPrefs)
    }

    @After
    fun tearDown() {
        runCatching { db.resetWipeLatch() }
        runCatching { db.closeAndDeleteAllFiles() }
        cleanupAll()
    }

    private fun cleanupAll() {
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { File(dbFile.absolutePath + it).delete() }
        context.deleteSharedPreferences(testKeyPrefs)
        context.deleteSharedPreferences(testSettingsPrefs)
        listOf("", "-wal", "-shm", "-journal").forEach {
            File(context.filesDir, "mbgl-offline.db$it").delete()
        }
        File(context.cacheDir, "ml_downloads").deleteRecursively()
        runCatching {
            val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            if (ks.containsAlias(testKeyAlias)) ks.deleteEntry(testKeyAlias)
        }
    }

    @Test
    fun signOutMidDownloadWithUninitializedMapLibreWipesPersonalDataAndAllowsReLogin() = runBlocking {
        // Seed DB + prefs + download cache + MapLibre offline db files + retained public ml_models/.
        db.reconcileAndUpsertAssets(listOf(HostMediaAsset("p1", "e1", 100L, null, null, "image/jpeg")))
        val mlPrefs = MlPreferences(context)
        mlPrefs.mlEnabled = true
        mlPrefs.mapTilesEnabled = true

        val downloadsDir = File(context.cacheDir, "ml_downloads").apply { mkdirs() }
        val partFile = File(downloadsDir, "yunet.part").apply { writeText("partial") }

        val modelsDir = File(context.filesDir, "ml_models/yunet_2023mar/v1").apply { mkdirs() }
        val retainedModel = File(modelsDir, "face_detection_yunet_2023mar.onnx").apply { writeText("public-model") }

        val mbglFiles = listOf("", "-wal", "-shm", "-journal").map { suffix ->
            File(context.filesDir, "mbgl-offline.db$suffix").apply { writeText("tile-cache-$suffix") }
        }

        val order = mutableListOf<String>()
        val fakeModelManager = object : ModelManager {
            override val packStates: StateFlow<Map<ModelPackId, PackDownloadState>> = MutableStateFlow(emptyMap())
            override fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId =
                ModelArtifactId.SIGLIP2_TEXT_Q4
            override suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit> =
                Result.success(Unit)
            override suspend fun commitUpgradeAndReindex(packId: ModelPackId) = Unit
            override fun pauseDownload(packId: ModelPackId) = Unit
            override fun cancelDownload(packId: ModelPackId) = Unit
            override suspend fun cancelAndAwaitAllDownloads() {
                delay(50L)
                order.add("cancel_downloads")
            }
            override suspend fun deletePack(packId: ModelPackId) = Unit
            override fun installedFile(id: ModelArtifactId, version: String?): File? = null
        }

        val fakeCoord = object : InferenceSessionCoordinator {
            override val activeBackend: StateFlow<ExecutionBackend> =
                MutableStateFlow(ExecutionBackend.HARDWARE_ACCELERATED)
            override suspend fun <T> withFaceSessions(block: suspend (OrtSession, OrtSession) -> T): T = error("unused")
            override suspend fun <T> withSigLipVisionSession(block: suspend (OrtSession) -> T): T = error("unused")
            override suspend fun <T> withSigLipTextSession(block: suspend (OrtSession, GemmaTokenizer) -> T): T = error("unused")
            override suspend fun unloadAll() {
                order.add("unload_all")
            }
        }

        var mapCacheCleared = false
        val orchestrator = DefaultMlIndexingOrchestrator(
            context = context,
            mlIndexDb = db,
            modelManager = fakeModelManager,
            coordinator = fakeCoord,
            keyAlias = testKeyAlias,
            isMapLibreInitialized = { false }, // uninitialized MapLibre must NOT throw or init!
            clearMapLibreAmbientCache = {
                mapCacheCleared = true
            },
            onUnmountMapView = {
                order.add("unmount_map")
            },
            cancelAndAwaitActiveIndexing = {
                order.add("cancel_indexing")
            },
        )

        orchestrator.cancelAllAndWipeOnSignOut()

        // Verify strict wipe ordering: downloads -> indexing -> unload -> unmount.
        assertEquals(
            listOf("cancel_downloads", "cancel_indexing", "unload_all", "unmount_map"),
            order,
        )
        assertFalse("Uninitialized MapLibre must not invoke clearAmbientCache", mapCacheCleared)

        // Verify personal artifacts deleted.
        val dbFile = context.getDatabasePath(testDbName)
        listOf("", "-wal", "-shm", "-journal").forEach { suffix ->
            assertFalse("DB file leaked: $suffix", File(dbFile.absolutePath + suffix).exists())
        }
        assertFalse("ml_downloads/part must be deleted", partFile.exists())
        mbglFiles.forEach { file ->
            assertFalse("MapLibre offline DB leaked: ${file.name}", file.exists())
        }
        val keyPrefsFile = File(context.applicationInfo.dataDir, "shared_prefs/$testKeyPrefs.xml")
        val settingsPrefsFile = File(context.applicationInfo.dataDir, "shared_prefs/$testSettingsPrefs.xml")
        assertFalse("ml_keys.xml leaked", keyPrefsFile.exists())
        assertFalse("ml_settings.xml leaked", settingsPrefsFile.exists())

        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        assertFalse("Keystore alias leaked", ks.containsAlias(testKeyAlias))

        // Verify public models retained.
        assertTrue("Public ml_models/ must be retained on sign-out", retainedModel.exists())

        // Verify wipe latch blocks reopen while latched, then fresh same-process sign-in works cleanly.
        val blocked = runCatching {
            db.reconcileAndUpsertAssets(listOf(HostMediaAsset("p2", "e2", 200L, null, null, "image/jpeg")))
        }
        assertTrue("Wipe latch must block DB reopen", blocked.isFailure)

        db.resetWipeLatch()
        val inserted = db.reconcileAndUpsertAssets(
            listOf(HostMediaAsset("p2", "e2", 200L, null, null, "image/jpeg")),
        )
        assertEquals(1, inserted)
        modelsDir.deleteRecursively()
        Unit
    }
}
