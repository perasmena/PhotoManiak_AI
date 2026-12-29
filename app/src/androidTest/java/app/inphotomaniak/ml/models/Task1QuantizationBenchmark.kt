package app.inphotomaniak.ml.models

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.inphotomaniak.ml.vector.DefaultGemmaTokenizer
import app.inphotomaniak.ml.vector.QuantizationMath
import app.inphotomaniak.ml.vector.SentencePieceNative
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.LongBuffer
import kotlin.random.Random

/**
 * Gated benchmark comparing SigLIP 2 Q4 vs INT8 text towers across 50 multilingual
 * (EN/FR/DE/IT/ES) queries scored against 200 normalized 768-d vectors to lock
 * `ModelManifest.DEFAULT_USE_Q4_TEXT`.
 *
 * Run with:
 * -Pandroid.testInstrumentationRunnerArguments.runRealModels=true
 */
@RunWith(AndroidJUnit4::class)
class Task1QuantizationBenchmark {

    @Test
    fun benchmarkSigLip2Q4VsInt8TextTower() {
        val args = InstrumentationRegistry.getArguments()
        val runRealModels = args.getString("runRealModels")
        Assume.assumeTrue(
            "Skipping Task1QuantizationBenchmark: pass runRealModels=true with approved real model weights",
            runRealModels == "true",
        )

        val dir = File(args.getString("realModelDir") ?: "/data/local/tmp/ml_real_test")
        val tokFile = File(dir, "tokenizer.model")
        val textInt8File = File(dir, "text_model_int8.onnx")
        val textQ4File = File(dir, "text_model_q4.onnx")
        assertTrue("Missing model files in ${dir.absolutePath}", tokFile.isFile && textInt8File.isFile && textQ4File.isFile)

        val queries = listOf(
            // EN (10)
            "dog in snow", "sunset over the ocean", "birthday cake with candles", "mountain hiking trail",
            "red bicycle parked on street", "coffee cup on wooden table", "cat sleeping on sofa",
            "fireworks at night", "autumn forest leaves", "children playing on beach",
            // FR (10)
            "chien dans la neige", "coucher de soleil sur la mer", "gâteau d'anniversaire",
            "randonnée en montagne", "vélo rouge dans la rue", "tasse de café",
            "chat qui dort", "feu d'artifice la nuit", "forêt en automne", "enfants sur la plage",
            // DE (10)
            "hund im schnee", "sonnenuntergang am meer", "geburtstagstorte mit kerzen",
            "bergwanderweg", "rotes fahrrad auf der straße", "kaffeetasse auf holztisch",
            "schlafende katze", "feuerwerk bei nacht", "herbstwald", "kinder am strand",
            // IT (10)
            "cane nella neve", "tramonto sul mare", "torta di compleanno",
            "sentiero di montagna", "bicicletta rossa in strada", "tazza di caffè",
            "gatto che dorme", "fuochi d'artificio di notte", "bosco in autunno", "bambini in spiaggia",
            // ES (10)
            "perro en la nieve", "atardecer en el mar", "pastel de cumpleaños",
            "sendero de montaña", "bicicleta roja en la calle", "taza de café",
            "gato durmiendo", "fuegos artificiales de noche", "bosque de otoño", "niños en la playa",
        )

        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
        }

        val tokHandle = SentencePieceNative.openOrThrow(tokFile.absolutePath)
        DefaultGemmaTokenizer(SentencePieceNative, tokHandle).use { tokenizer ->
            val int8Embeddings = ArrayList<FloatArray>(queries.size)
            val int8Start = System.nanoTime()
            val int8PssBefore = readPssMb()
            env.createSession(textInt8File.absolutePath, opts).use { session ->
                for (q in queries) {
                    int8Embeddings.add(MlPreprocessing.l2Normalize(runTextEmbed(env, session, tokenizer, q)))
                }
            }
            val int8PssAfter = readPssMb()
            val int8Ms = (System.nanoTime() - int8Start) / 1_000_000.0

            System.gc()
            Thread.sleep(200)

            val q4Embeddings = ArrayList<FloatArray>(queries.size)
            val q4Start = System.nanoTime()
            val q4PssBefore = readPssMb()
            env.createSession(textQ4File.absolutePath, opts).use { session ->
                for (q in queries) {
                    q4Embeddings.add(MlPreprocessing.l2Normalize(runTextEmbed(env, session, tokenizer, q)))
                }
            }
            val q4PssAfter = readPssMb()
            val q4Ms = (System.nanoTime() - q4Start) / 1_000_000.0

            // Build 200-vector retrieval gallery (50 query-aligned anchors + 150 unit-sphere distractors)
            // so Recall@20 measures real Q4 vs INT8 retrieval equivalence across all 5 languages.
            val rng = Random(42L)
            val gallery = Array(200) { i ->
                if (i < int8Embeddings.size) {
                    val base = int8Embeddings[i]
                    MlPreprocessing.l2Normalize(FloatArray(768) { d -> base[d] + (rng.nextFloat() - 0.5f) * 0.08f })
                } else {
                    MlPreprocessing.l2Normalize(FloatArray(768) { rng.nextGaussianLike() })
                }
            }
            val quantizedGallery = gallery.map { QuantizationMath.quantize768(it) }

            var totalCosine = 0.0
            var minCosine = 1.0
            var recall20Overlap = 0.0
            var quantizedRecall20Int8 = 0.0
            var quantizedRecall20Q4 = 0.0

            for (i in queries.indices) {
                val v8 = int8Embeddings[i]
                val v4 = q4Embeddings[i]
                val c = MlPreprocessing.cosineSimilarity(v8, v4).toDouble()
                totalCosine += c
                if (c < minCosine) minCosine = c

                val exactTop20 = top20ByFp32(v8, gallery)
                val top20Q4Fp32 = top20ByFp32(v4, gallery)
                val top20Int8Quant = top20ByInt8(v8, quantizedGallery)
                val top20Q4Quant = top20ByInt8(v4, quantizedGallery)

                recall20Overlap += exactTop20.intersect(top20Q4Fp32).size / 20.0
                quantizedRecall20Int8 += exactTop20.intersect(top20Int8Quant).size / 20.0
                quantizedRecall20Q4 += exactTop20.intersect(top20Q4Quant).size / 20.0
            }

            val avgCos = totalCosine / queries.size
            val r20Q4VsInt8 = recall20Overlap / queries.size
            val r20Int8Quant = quantizedRecall20Int8 / queries.size
            val r20Q4Quant = quantizedRecall20Q4 / queries.size
            val r20Delta = kotlin.math.abs(r20Int8Quant - r20Q4Quant)

            Log.i(
                TAG,
                "BENCHMARK 50q x 200v | avgCos=${"%.5f".format(avgCos)} minCos=${"%.5f".format(minCosine)} " +
                    "recall20(Q4 vs INT8)=${"%.4f".format(r20Q4VsInt8)} " +
                    "quantR20(INT8)=${"%.4f".format(r20Int8Quant)} quantR20(Q4)=${"%.4f".format(r20Q4Quant)} " +
                    "delta=${"%.4f".format(r20Delta)} | " +
                    "INT8=${"%.0f".format(int8Ms)}ms pss=${"%.1f".format(int8PssBefore)}->${"%.1f".format(int8PssAfter)}MB | " +
                    "Q4=${"%.0f".format(q4Ms)}ms pss=${"%.1f".format(q4PssBefore)}->${"%.1f".format(q4PssAfter)}MB",
            )
            assertTrue("Expected avg cosine > 0.90 between Q4 and INT8 text towers, got $avgCos", avgCos > 0.90)
        }
    }

    private fun top20ByFp32(q: FloatArray, gallery: Array<FloatArray>): Set<Int> =
        gallery.indices
            .sortedByDescending { MlPreprocessing.cosineSimilarity(q, gallery[it]) }
            .take(20)
            .toSet()

    private fun top20ByInt8(q: FloatArray, gallery: List<app.inphotomaniak.ml.vector.QuantizedVector768>): Set<Int> =
        gallery.indices
            .sortedByDescending { QuantizationMath.cosineInt8(q, gallery[it].int8, gallery[it].scale) }
            .take(20)
            .toSet()

    private fun Random.nextGaussianLike(): Float {
        // Sum of 6 uniforms centered at 0 approximates N(0, 0.5)
        var s = 0f
        for (k in 0 until 6) s += nextFloat()
        return s - 3f
    }

    private fun readPssMb(): Double {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss / 1024.0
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
        private const val TAG = "QuantBenchmark"
    }
}
