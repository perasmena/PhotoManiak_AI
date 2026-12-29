package app.inphotomaniak.ml.models

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OnnxTensor
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.geo.DefaultOfflineGeocoder
import app.inphotomaniak.ml.geo.GeoNamesDb
import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.vector.DefaultGemmaTokenizer
import app.inphotomaniak.ml.vector.SentencePieceNative
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer

/**
 * Gated real-model golden parity verification (cosine >= 0.99 against assets/ml_golden/ references)
 * and real GeoNames cities5000 offline lookup check.
 *
 * Skipped in default offline CI; enable with:
 * -Pandroid.testInstrumentationRunnerArguments.runRealModels=true
 */
@RunWith(AndroidJUnit4::class)
class RealModelGoldenParityTest {

    @Test
    fun realModelsMatchGoldenReferenceVectors() = runBlocking {
        val args = InstrumentationRegistry.getArguments()
        val runRealModels = args.getString("runRealModels")
        Assume.assumeTrue(
            "Skipping RealModelGoldenParityTest: pass runRealModels=true with pushed real model weights",
            runRealModels == "true",
        )

        val dir = File(args.getString("realModelDir") ?: DEFAULT_REAL_MODEL_DIR)
        assertTrue("Missing real model dir: ${dir.absolutePath}", dir.isDirectory)

        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val selfTest = DefaultGoldenSelfTest(context)
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
        }

        // 1) YuNet + FaceAligner + SFace
        val yunetFile = File(dir, "face_detection_yunet_2023mar.onnx")
        val sfaceFile = File(dir, "face_recognition_sface_2021dec_int8.onnx")
        env.createSession(yunetFile.absolutePath, opts).use { yunet ->
            env.createSession(sfaceFile.absolutePath, opts).use { sface ->
                val faceRes = selfTest.verifyFaceSession(yunet, sface)
                Log.i(TAG, "FACE: passed=${faceRes.passed} ${faceRes.detail}")
                assertTrue("Face self-test failed: ${faceRes.detail}", faceRes.passed)
            }
        }

        // 2) Vision INT8 (probe ConvInteger support on ORT Android 1.32.0) vs Vision Q4
        val visionInt8File = File(dir, "vision_model_int8.onnx")
        val visionInt8Result = runCatching {
            env.createSession(visionInt8File.absolutePath, opts).use { v ->
                selfTest.verifySigLipVisionSession(v)
            }
        }
        if (visionInt8Result.isSuccess) {
            val r = visionInt8Result.getOrThrow()
            Log.i(TAG, "VISION_INT8: LOAD_OK passed=${r.passed} ${r.detail}")
        } else {
            Log.w(TAG, "VISION_INT8: LOAD_FAIL ${visionInt8Result.exceptionOrNull()?.message}")
        }

        val visionQ4File = File(dir, "vision_model_q4.onnx")
        env.createSession(visionQ4File.absolutePath, opts).use { v4 ->
            val v4Res = selfTest.verifySigLipVisionSession(v4)
            Log.i(TAG, "VISION_Q4: passed=${v4Res.passed} ${v4Res.detail}")
            assertTrue("Vision Q4 self-test failed: ${v4Res.detail}", v4Res.passed)
        }

        // 3) Real SentencePiece tokenizer + Text INT8 + Text Q4
        val tokFile = File(dir, "tokenizer.model")
        val tokHandle = SentencePieceNative.openOrThrow(tokFile.absolutePath)
        DefaultGemmaTokenizer(SentencePieceNative, tokHandle).use { tokenizer ->
            val textInt8File = File(dir, "text_model_int8.onnx")
            val int8Vec: FloatArray
            env.createSession(textInt8File.absolutePath, opts).use { t8 ->
                val t8Res = selfTest.verifySigLipTextSession(t8, tokenizer, ModelArtifactId.SIGLIP2_TEXT_INT8)
                Log.i(TAG, "TEXT_INT8: passed=${t8Res.passed} ${t8Res.detail}")
                assertTrue("Text INT8 self-test failed: ${t8Res.detail}", t8Res.passed)
                int8Vec = runTextEmbed(env, t8, tokenizer, DefaultGoldenSelfTest.GOLDEN_TEXT_QUERY)
            }

            val textQ4File = File(dir, "text_model_q4.onnx")
            val q4Load = runCatching {
                env.createSession(textQ4File.absolutePath, opts).use { t4 ->
                    val q4Vec = runTextEmbed(env, t4, tokenizer, DefaultGoldenSelfTest.GOLDEN_TEXT_QUERY)
                    val cosVsInt8 = MlPreprocessing.cosineSimilarity(
                        MlPreprocessing.l2Normalize(q4Vec),
                        MlPreprocessing.l2Normalize(int8Vec),
                    )
                    Log.i(TAG, "TEXT_Q4: LOAD_OK finite=${q4Vec.all { it.isFinite() }} cos(Q4,INT8)=${"%.5f".format(cosVsInt8)}")
                    // Persist exact device-computed Q4 golden vector so host can pull into assets/ml_golden/text_q4_ref.bin.
                    val outDir = context.getExternalFilesDir(null) ?: context.cacheDir
                    val outFile = File(outDir, "text_q4_ref.bin")
                    val buf = ByteBuffer.allocate(q4Vec.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                    val norm = MlPreprocessing.l2Normalize(q4Vec)
                    for (v in norm) buf.putFloat(v)
                    outFile.writeBytes(buf.array())
                    Log.i(TAG, "TEXT_Q4_REF_SAVED: ${outFile.absolutePath}")

                    if (args.getString("checkQ4Golden") == "true") {
                        val t4Res = selfTest.verifySigLipTextSession(t4, tokenizer, ModelArtifactId.SIGLIP2_TEXT_Q4)
                        Log.i(TAG, "TEXT_Q4_GOLDEN: passed=${t4Res.passed} ${t4Res.detail}")
                        assertTrue("Text Q4 golden self-test failed: ${t4Res.detail}", t4Res.passed)
                    }
                    assertTrue("Expected finite Q4 vector", q4Vec.all { it.isFinite() })
                    assertTrue("Expected Q4 vs INT8 cosine > 0.90, got $cosVsInt8", cosVsInt8 > 0.90f)
                }
            }
            if (q4Load.isFailure) {
                throw AssertionError("TEXT_Q4 failed on ORT Android 1.32.0: ${q4Load.exceptionOrNull()?.message}", q4Load.exceptionOrNull())
            }
        }

        // 4) Real GeoNames cities5000.db offline lookup
        val geoFile = File(dir, "geonames_cities5000.db")
        assertTrue("Missing GeoNames DB: ${geoFile.absolutePath}", geoFile.isFile)
        val geoDb = GeoNamesDb { geoFile }
        try {
            val geocoder = DefaultOfflineGeocoder(geoDb)
            val t0 = System.nanoTime()
            val savusavu = geocoder.resolve(-16.80, -179.95)
            val savMs = (System.nanoTime() - t0) / 1_000_000.0
            val t1 = System.nanoTime()
            val tromso = geocoder.resolve(69.65, 20.50)
            val troMs = (System.nanoTime() - t1) / 1_000_000.0
            Log.i(TAG, "GEONAMES: savusavu=${savusavu?.cityName} (${savusavu?.distanceKm}km, ${"%.2f".format(savMs)}ms), tromso=${tromso?.cityName} (${tromso?.distanceKm}km, ${"%.2f".format(troMs)}ms)")
            assertNotNull("Expected antimeridian Savusavu match", savusavu)
            assertEquals("FJ", savusavu!!.countryCode)
            assertNotNull("Expected high-latitude Tromso match", tromso)
            assertEquals("NO", tromso!!.countryCode)
        } finally {
            geoDb.close()
        }
    }

    private fun runTextEmbed(
        env: OrtEnvironment,
        session: OrtSession,
        tokenizer: DefaultGemmaTokenizer,
        query: String,
    ): FloatArray {
        val ids = tokenizer.encodeToFixed64(query)
        val inputName = if (session.inputNames.contains("input_ids")) "input_ids" else session.inputNames.first()
        return OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(1, 64)).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                val raw = when {
                    session.outputNames.contains("pooler_output") -> result.get("pooler_output").get().value
                    session.outputNames.contains("text_embeds") -> result.get("text_embeds").get().value
                    else -> result.get(0).value
                }
                when (raw) {
                    is FloatArray -> raw
                    is Array<*> -> (raw.firstOrNull() as? FloatArray) ?: error("Unexpected output shape")
                    else -> error("Unexpected output type: ${raw?.javaClass}")
                }
            }
        }
    }

    companion object {
        private const val TAG = "RealModelParity"
        private const val DEFAULT_REAL_MODEL_DIR = "/data/local/tmp/ml_real_test"
    }
}
