package app.inphotomaniak.ml.models

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import app.inphotomaniak.ml.host.PackDownloadState
import app.inphotomaniak.ml.prefs.MlPreferences
import app.inphotomaniak.ml.vector.GemmaTokenizer
import app.inphotomaniak.ml.vector.SentencePieceNative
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
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

@RunWith(AndroidJUnit4::class)
class GoldenSelfTestAndJniIntegrationTest {

    private lateinit var testDir: File
    private lateinit var prefsName: String
    private lateinit var mlPrefs: MlPreferences
    private lateinit var files: Map<ModelArtifactId, File>
    private lateinit var perturbedSfaceFile: File

    private fun copyTestAsset(name: String): File {
        val instrCtx = InstrumentationRegistry.getInstrumentation().context
        val out = File(testDir, name)
        instrCtx.assets.open("ml_test/$name").use { input ->
            out.outputStream().use { output -> input.copyTo(output) }
        }
        return out
    }

    private class NativeTestTokenizer(modelFile: File) : GemmaTokenizer, Closeable {
        private val handle: Long = SentencePieceNative.openOrThrow(modelFile.absolutePath)
        private val padId: Int = SentencePieceNative.nativePadId(handle)
        private val eosId: Int = SentencePieceNative.nativeEosId(handle)

        override fun encodeToFixed64(rawQuery: String): LongArray {
            val ids = SentencePieceNative.nativeEncode(handle, rawQuery.lowercase().trim())
            val out = LongArray(64) { padId.toLong() }
            val copyCount = minOf(ids.size, 63)
            for (i in 0 until copyCount) out[i] = ids[i].toLong()
            out[copyCount] = eosId.toLong()
            return out
        }

        override fun close() {
            SentencePieceNative.nativeClose(handle)
        }
    }

    private class FakeModelManager(
        private val installed: Map<ModelArtifactId, File>,
        private val textArtifact: ModelArtifactId = ModelArtifactId.SIGLIP2_TEXT_Q4,
    ) : ModelManager {
        override val packStates: StateFlow<Map<ModelPackId, PackDownloadState>> = MutableStateFlow(emptyMap())
        override fun selectSigLipTextArtifact(totalDeviceRamBytes: Long, isArm64: Boolean): ModelArtifactId = textArtifact
        override suspend fun downloadPack(packId: ModelPackId, allowMetered: Boolean): Result<Unit> = Result.success(Unit)
        override suspend fun commitUpgradeAndReindex(packId: ModelPackId) = Unit
        override fun pauseDownload(packId: ModelPackId) = Unit
        override fun cancelDownload(packId: ModelPackId) = Unit
        override suspend fun cancelAndAwaitAllDownloads() = Unit
        override suspend fun deletePack(packId: ModelPackId) = Unit
        override fun installedFile(id: ModelArtifactId, version: String?): File? = installed[id]
    }

    @Before
    fun setUp() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val suffix = System.nanoTime().toString()
        testDir = File(ctx.cacheDir, "golden_selftest_$suffix").apply { mkdirs() }
        prefsName = "ml_selftest_prefs_$suffix"
        mlPrefs = MlPreferences(ctx.getSharedPreferences(prefsName, android.content.Context.MODE_PRIVATE))

        files = mapOf(
            ModelArtifactId.YUNET_2023MAR to copyTestAsset("yunet.onnx"),
            ModelArtifactId.SFACE_2021DEC_INT8 to copyTestAsset("sface.onnx"),
            ModelArtifactId.SIGLIP2_VISION_INT8 to copyTestAsset("siglip_vision.onnx"),
            ModelArtifactId.SIGLIP2_TEXT_Q4 to copyTestAsset("siglip_text_q4.onnx"),
            ModelArtifactId.SIGLIP2_TEXT_INT8 to copyTestAsset("siglip_text_int8.onnx"),
            ModelArtifactId.SIGLIP2_TOKENIZER_MODEL to copyTestAsset("mini_tokenizer.model"),
        )
        perturbedSfaceFile = copyTestAsset("sface_perturbed.onnx")
    }

    @After
    fun tearDown() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        ctx.deleteSharedPreferences(prefsName)
        testDir.deleteRecursively()
    }

    private fun createSyntheticGoldenSelfTest(): DefaultGoldenSelfTest {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val instrCtx = InstrumentationRegistry.getInstrumentation().context
        return DefaultGoldenSelfTest(
            context = ctx,
            assetOpener = { instrCtx.assets.open(it) },
            baseDir = "ml_test",
        )
    }

    @Test
    fun goldenSelfTestPassesForAllSyntheticModelsAndRealSentencePieceJni() = runBlocking {
        val golden = createSyntheticGoldenSelfTest()
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
        }
        opts.use {
            env.createSession(files.getValue(ModelArtifactId.YUNET_2023MAR).absolutePath, opts).use { yunet ->
                env.createSession(files.getValue(ModelArtifactId.SFACE_2021DEC_INT8).absolutePath, opts).use { sface ->
                    val faceRes = golden.verifyFaceSession(yunet, sface)
                    assertTrue("Face self-test failed: $faceRes", faceRes.passed)
                    assertTrue("Expected cosine >= 0.99, got ${faceRes.cosineSimilarity}", faceRes.cosineSimilarity >= 0.99f)
                }
            }
            env.createSession(files.getValue(ModelArtifactId.SIGLIP2_VISION_INT8).absolutePath, opts).use { vision ->
                val visRes = golden.verifySigLipVisionSession(vision)
                assertTrue("Vision self-test failed: $visRes", visRes.passed)
                assertTrue("Expected cosine >= 0.99, got ${visRes.cosineSimilarity}", visRes.cosineSimilarity >= 0.99f)
            }
            NativeTestTokenizer(files.getValue(ModelArtifactId.SIGLIP2_TOKENIZER_MODEL)).use { tok ->
                env.createSession(files.getValue(ModelArtifactId.SIGLIP2_TEXT_Q4).absolutePath, opts).use { q4 ->
                    val q4Res = golden.verifySigLipTextSession(q4, tok, ModelArtifactId.SIGLIP2_TEXT_Q4)
                    assertTrue("Text Q4 self-test failed: $q4Res", q4Res.passed)
                }
                env.createSession(files.getValue(ModelArtifactId.SIGLIP2_TEXT_INT8).absolutePath, opts).use { int8 ->
                    val int8Res = golden.verifySigLipTextSession(int8, tok, ModelArtifactId.SIGLIP2_TEXT_INT8)
                    assertTrue("Text INT8 self-test failed: $int8Res", int8Res.passed)
                }
            }
        }
    }

    @Test
    fun perturbedDelegateCosine072LatchesCpuFallbackPassesRetryAndSkipsSecondCall() = runBlocking {
        val realGolden = createSyntheticGoldenSelfTest()
        val selfTestCalls = AtomicInteger(0)
        val seenCosines = mutableListOf<Float>()

        val countingGolden = object : GoldenSelfTest {
            override suspend fun verifyFaceSession(yunet: OrtSession, sface: OrtSession): SelfTestResult {
                selfTestCalls.incrementAndGet()
                return realGolden.verifyFaceSession(yunet, sface).also { seenCosines += it.cosineSimilarity }
            }

            override suspend fun verifySigLipVisionSession(vision: OrtSession): SelfTestResult =
                realGolden.verifySigLipVisionSession(vision)

            override suspend fun verifySigLipTextSession(
                text: OrtSession,
                tokenizer: GemmaTokenizer,
                textArtifact: ModelArtifactId,
            ): SelfTestResult = realGolden.verifySigLipTextSession(text, tokenizer, textArtifact)
        }

        val buildFp = "pixel10pro-test:16"
        val coordinator = DefaultInferenceSessionCoordinator(
            modelManager = FakeModelManager(files),
            mlPrefs = mlPrefs,
            goldenSelfTest = countingGolden,
            tokenizerFactory = { NativeTestTokenizer(it) },
            buildFingerprint = buildFp,
            sessionCreator = { env, modelPath, backend, _ ->
                val actualPath = if (backend == ExecutionBackend.HARDWARE_ACCELERATED && modelPath.endsWith("sface.onnx")) {
                    perturbedSfaceFile.absolutePath
                } else {
                    modelPath
                }
                OrtSession.SessionOptions().use { opts ->
                    opts.setIntraOpNumThreads(2)
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    env.createSession(actualPath, opts)
                }
            },
            ramBytesProvider = { 12L * 1024 * 1024 * 1024 },
            isArm64Provider = { true },
        )

        try {
            assertEquals(ExecutionBackend.HARDWARE_ACCELERATED, coordinator.activeBackend.value)

            // Call 1: HW returns perturbed ~0.72 -> latches CPU_FALLBACK_2T -> retries CPU -> passes >= 0.99
            val ranBlock1 = coordinator.withFaceSessions { yunet, sface ->
                yunet.inputNames.contains("input") && sface.inputNames.isNotEmpty()
            }
            assertTrue(ranBlock1)
            assertEquals(ExecutionBackend.CPU_FALLBACK_2T, coordinator.activeBackend.value)
            assertEquals(ExecutionBackend.CPU_FALLBACK_2T.name, mlPrefs.backendLatched)
            assertEquals(buildFp, mlPrefs.backendBuildFp)
            assertEquals(buildFp, mlPrefs.selftestPassedFpFace)
            assertEquals(null, mlPrefs.selftestPassedFpVision)
            assertEquals(null, mlPrefs.selftestPassedFpText)
            assertEquals("Expected 2 self-test calls (HW fail + CPU pass)", 2, selfTestCalls.get())
            assertTrue("Expected perturbed HW cosine ~0.72, got ${seenCosines[0]}", seenCosines[0] in 0.70f..0.74f)
            assertTrue("Expected CPU retry cosine >= 0.99, got ${seenCosines[1]}", seenCosines[1] >= 0.99f)

            // Call 2: must skip GoldenSelfTest via persisted ml_selftest_passed_fp_face
            coordinator.withFaceSessions { _, _ -> Unit }
            assertEquals("Call 2 must skip self-test", 2, selfTestCalls.get())

            // Unload and verify clean reload still skips self-test on same buildFp
            coordinator.unloadAll()
            coordinator.withFaceSessions { _, _ -> Unit }
            assertEquals(2, selfTestCalls.get())
        } finally {
            coordinator.unloadAll()
        }
    }

    @Test
    fun hardwareExceptionLatchesCpuFallbackAndSucceeds() = runBlocking {
        val buildFp = "hw-throw-test:16"
        val coordinator = DefaultInferenceSessionCoordinator(
            modelManager = FakeModelManager(files),
            mlPrefs = mlPrefs,
            goldenSelfTest = createSyntheticGoldenSelfTest(),
            tokenizerFactory = { NativeTestTokenizer(it) },
            buildFingerprint = buildFp,
            sessionCreator = { env, modelPath, backend, _ ->
                if (backend == ExecutionBackend.HARDWARE_ACCELERATED) {
                    throw OrtException("Simulated hardware delegate failure")
                }
                OrtSession.SessionOptions().use { opts ->
                    opts.setIntraOpNumThreads(2)
                    opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    env.createSession(modelPath, opts)
                }
            },
            ramBytesProvider = { 12L * 1024 * 1024 * 1024 },
            isArm64Provider = { true },
        )
        try {
            coordinator.withSigLipTextSession { text, tokenizer ->
                val ids = tokenizer.encodeToFixed64("dog in snow")
                assertEquals(64, ids.size)
                assertTrue(text.inputNames.contains("input_ids"))
            }
            assertEquals(ExecutionBackend.CPU_FALLBACK_2T, coordinator.activeBackend.value)
            assertEquals(buildFp, mlPrefs.selftestPassedFpText)
            assertEquals(null, mlPrefs.selftestPassedFpFace)
            assertFalse(mlPrefs.backendReason.isNullOrBlank())
        } finally {
            coordinator.unloadAll()
        }
    }
}
