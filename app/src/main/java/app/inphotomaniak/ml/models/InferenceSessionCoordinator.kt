package app.inphotomaniak.ml.models

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.os.Build
import app.inphotomaniak.BuildConfig
import app.inphotomaniak.ml.host.ExecutionBackend
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.prefs.MlPreferences
import app.inphotomaniak.ml.vector.GemmaTokenizer
import app.inphotomaniak.ml.vector.TokenizerLoadException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.Closeable
import java.io.File

interface InferenceSessionCoordinator {
    val activeBackend: StateFlow<ExecutionBackend>
    suspend fun <T> withFaceSessions(block: suspend (yunet: OrtSession, sface: OrtSession) -> T): T
    suspend fun <T> withSigLipVisionSession(block: suspend (vision: OrtSession) -> T): T
    suspend fun <T> withSigLipTextSession(block: suspend (text: OrtSession, tokenizer: GemmaTokenizer) -> T): T
    suspend fun unloadAll()
}

class DefaultInferenceSessionCoordinator(
    private val modelManager: ModelManager,
    private val mlPrefs: MlPreferences,
    private val goldenSelfTest: GoldenSelfTest,
    private val tokenizerFactory: (File) -> GemmaTokenizer,
    private val buildFingerprint: String = "${Build.FINGERPRINT}:${BuildConfig.VERSION_CODE}",
    private val sdkInt: Int = Build.VERSION.SDK_INT,
    private val ortEnvProvider: () -> OrtEnvironment = { OrtEnvironment.getEnvironment() },
    private val ramBytesProvider: () -> Long = { 0L },
    private val availMemBytesProvider: () -> Long = { Long.MAX_VALUE },
    private val isArm64Provider: () -> Boolean = { Build.SUPPORTED_ABIS.any { it == "arm64-v8a" } },
    private val onTokenizerCorrupt: () -> Unit = {},
    private val sessionCreator: (
        env: OrtEnvironment,
        modelPath: String,
        backend: ExecutionBackend,
        isQ4Model: Boolean,
    ) -> OrtSession = { env, modelPath, backend, isQ4Model ->
        createDefaultOrtSession(env, modelPath, backend, isQ4Model, sdkInt)
    },
) : InferenceSessionCoordinator {

    private val mutex = Mutex()

    private val _activeBackend = MutableStateFlow(
        if (mlPrefs.backendLatched == ExecutionBackend.CPU_FALLBACK_2T.name &&
            mlPrefs.backendBuildFp == buildFingerprint
        ) {
            ExecutionBackend.CPU_FALLBACK_2T
        } else {
            ExecutionBackend.HARDWARE_ACCELERATED
        },
    )
    override val activeBackend: StateFlow<ExecutionBackend> = _activeBackend.asStateFlow()

    private var yunetSession: OrtSession? = null
    private var sfaceSession: OrtSession? = null
    private var visionSession: OrtSession? = null
    private var textSession: OrtSession? = null
    private var tokenizer: GemmaTokenizer? = null
    private var loadedTextArtifact: ModelArtifactId? = null

    override suspend fun <T> withFaceSessions(
        block: suspend (yunet: OrtSession, sface: OrtSession) -> T,
    ): T = mutex.withLock {
        val yunetFile = requireInstalled(ModelArtifactId.YUNET_2023MAR)
        val sfaceFile = requireInstalled(ModelArtifactId.SFACE_2021DEC_INT8)

        val (yunet, sface) = ensureWithSelfTestFallback(
            isAlreadyLoaded = { yunetSession != null && sfaceSession != null },
            currentPair = { yunetSession!! to sfaceSession!! },
            load = { backend ->
                closeFaceLocked()
                val env = ortEnvProvider()
                val y = sessionCreator(env, yunetFile.absolutePath, backend, false)
                try {
                    val s = sessionCreator(env, sfaceFile.absolutePath, backend, false)
                    yunetSession = y
                    sfaceSession = s
                    y to s
                } catch (t: Throwable) {
                    runCatching { y.close() }
                    throw t
                }
            },
            verify = { (y, s) -> goldenSelfTest.verifyFaceSession(y, s) },
            closeCurrent = { closeFaceLocked() },
            isSelfTestPassed = { mlPrefs.selftestPassedFpFace == buildFingerprint },
            markSelfTestPassed = { mlPrefs.selftestPassedFpFace = buildFingerprint },
        )
        block(yunet, sface)
    }

    override suspend fun <T> withSigLipVisionSession(
        block: suspend (vision: OrtSession) -> T,
    ): T = mutex.withLock {
        val visionFile = requireInstalled(ModelArtifactId.SIGLIP2_VISION_INT8)
        val vision = ensureWithSelfTestFallback(
            isAlreadyLoaded = { visionSession != null },
            currentPair = { visionSession!! },
            load = { backend ->
                closeVisionLocked()
                val env = ortEnvProvider()
                val v = sessionCreator(env, visionFile.absolutePath, backend, false)
                visionSession = v
                v
            },
            verify = { v -> goldenSelfTest.verifySigLipVisionSession(v) },
            closeCurrent = { closeVisionLocked() },
            isSelfTestPassed = { mlPrefs.selftestPassedFpVision == buildFingerprint },
            markSelfTestPassed = { mlPrefs.selftestPassedFpVision = buildFingerprint },
        )
        block(vision)
    }

    override suspend fun <T> withSigLipTextSession(
        block: suspend (text: OrtSession, tokenizer: GemmaTokenizer) -> T,
    ): T = mutex.withLock {
        val textArtifact = modelManager.selectSigLipTextArtifact(ramBytesProvider(), isArm64Provider())
        val textFile = requireInstalled(textArtifact)
        val tokFile = requireInstalled(ModelArtifactId.SIGLIP2_TOKENIZER_MODEL)
        val isQ4 = textArtifact == ModelArtifactId.SIGLIP2_TEXT_Q4

        val isLoaded = textSession != null && tokenizer != null && loadedTextArtifact == textArtifact
        val isInt8 = textArtifact == ModelArtifactId.SIGLIP2_TEXT_INT8
        val ramBytes = ramBytesProvider()
        if (!isLoaded && isInt8 && ramBytes in 1L until ModelManifest.RAM_THRESHOLD_BYTES) {
            closeFaceLocked()
            closeVisionLocked()
            System.gc()
            val availMem = availMemBytesProvider()
            if (availMem < MIN_TEXT_INT8_AVAIL_MEM_BYTES) {
                throw IllegalStateException(
                    "Insufficient available memory (${availMem / (1024L * 1024L)} MiB < 250 MiB) to load SigLIP 2 INT8 text model",
                )
            }
        }

        val (text, tok) = ensureWithSelfTestFallback(
            isAlreadyLoaded = {
                textSession != null && tokenizer != null && loadedTextArtifact == textArtifact
            },
            currentPair = { textSession!! to tokenizer!! },
            load = { backend ->
                closeTextLocked()
                val env = ortEnvProvider()
                val t = sessionCreator(env, textFile.absolutePath, backend, isQ4)
                try {
                    val tk = tokenizerFactory(tokFile)
                    textSession = t
                    tokenizer = tk
                    loadedTextArtifact = textArtifact
                    t to tk
                } catch (e: Throwable) {
                    runCatching { t.close() }
                    throw e
                }
            },
            verify = { (t, tk) -> goldenSelfTest.verifySigLipTextSession(t, tk, textArtifact) },
            closeCurrent = { closeTextLocked() },
            isSelfTestPassed = { mlPrefs.selftestPassedFpText == buildFingerprint },
            markSelfTestPassed = { mlPrefs.selftestPassedFpText = buildFingerprint },
        )
        block(text, tok)
    }

    override suspend fun unloadAll(): Unit = mutex.withLock {
        closeFaceLocked()
        closeVisionLocked()
        closeTextLocked()
    }

    internal suspend fun <S> ensureWithSelfTestFallback(
        isAlreadyLoaded: () -> Boolean,
        currentPair: () -> S,
        load: (ExecutionBackend) -> S,
        verify: suspend (S) -> SelfTestResult,
        closeCurrent: () -> Unit,
        isSelfTestPassed: () -> Boolean,
        markSelfTestPassed: () -> Unit,
    ): S {
        val needsSelfTest = !isSelfTestPassed()
        if (isAlreadyLoaded() && !needsSelfTest) {
            return currentPair()
        }

        val initialBackend = _activeBackend.value
        if (initialBackend == ExecutionBackend.HARDWARE_ACCELERATED) {
            val hwFailureReason = try {
                val sessions = if (isAlreadyLoaded()) currentPair() else load(ExecutionBackend.HARDWARE_ACCELERATED)
                if (!needsSelfTest) return sessions
                val res = verify(sessions)
                if (res.passed) {
                    markSelfTestPassed()
                    return sessions
                }
                "Golden self-test failed: ${res.detail}"
            } catch (e: TokenizerLoadException) {
                closeCurrent()
                runCatching { onTokenizerCorrupt() }
                throw e
            } catch (t: Throwable) {
                "Hardware backend error: ${t.message ?: t.javaClass.simpleName}"
            }
            closeCurrent()
            latchCpuFallback(hwFailureReason)
        }

        val cpuSessions = try {
            if (isAlreadyLoaded()) currentPair() else load(ExecutionBackend.CPU_FALLBACK_2T)
        } catch (e: TokenizerLoadException) {
            closeCurrent()
            runCatching { onTokenizerCorrupt() }
            throw e
        }
        if (!needsSelfTest) return cpuSessions

        val cpuResult = try {
            verify(cpuSessions)
        } catch (e: TokenizerLoadException) {
            closeCurrent()
            runCatching { onTokenizerCorrupt() }
            throw e
        } catch (t: Throwable) {
            closeCurrent()
            throw IllegalStateException("Golden self-test threw on CPU fallback: ${t.message}", t)
        }
        if (!cpuResult.passed) {
            closeCurrent()
            throw IllegalStateException("Golden self-test failed on CPU fallback: ${cpuResult.detail}")
        }
        markSelfTestPassed()
        return cpuSessions
    }

    private fun latchCpuFallback(reason: String) {
        mlPrefs.backendLatched = ExecutionBackend.CPU_FALLBACK_2T.name
        mlPrefs.backendReason = reason
        mlPrefs.backendBuildFp = buildFingerprint
        _activeBackend.value = ExecutionBackend.CPU_FALLBACK_2T
    }

    private fun requireInstalled(id: ModelArtifactId): File =
        modelManager.installedFile(id)
            ?: throw IllegalStateException("Model artifact $id is not installed")

    private fun closeFaceLocked() {
        runCatching { yunetSession?.close() }
        runCatching { sfaceSession?.close() }
        yunetSession = null
        sfaceSession = null
    }

    private fun closeVisionLocked() {
        runCatching { visionSession?.close() }
        visionSession = null
    }

    private fun closeTextLocked() {
        runCatching { textSession?.close() }
        runCatching { (tokenizer as? Closeable)?.close() }
        textSession = null
        tokenizer = null
        loadedTextArtifact = null
    }

    companion object {
        const val MIN_TEXT_INT8_AVAIL_MEM_BYTES: Long = 250L * 1024L * 1024L

        fun createDefaultOrtSession(
            env: OrtEnvironment,
            modelPath: String,
            backend: ExecutionBackend,
            isQ4Model: Boolean,
            sdkInt: Int = Build.VERSION.SDK_INT,
        ): OrtSession {
            OrtSession.SessionOptions().use { opts ->
                opts.setIntraOpNumThreads(2)
                when (backend) {
                    ExecutionBackend.HARDWARE_ACCELERATED -> {
                        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        runCatching { opts.addXnnpack(mapOf("intra_op_num_threads" to "2")) }
                        if (sdkInt >= Build.VERSION_CODES.Q && !isQ4Model) {
                            runCatching { opts.addNnapi() }
                        }
                    }
                    ExecutionBackend.CPU_FALLBACK_2T -> {
                        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                    }
                }
                return env.createSession(modelPath, opts)
            }
        }
    }
}
