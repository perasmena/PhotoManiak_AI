package app.inphotomaniak.ml.vector

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.random.Random

@RunWith(AndroidJUnit4::class)
class VectorScanBenchmark {

    @Test
    fun benchmark50kBinaryScanUnder50msP95And15MbRam() {
        val count = 50_000
        val rng = Random(2026L)
        val cache = BinaryIndexCache()
        val tmpBytes = ByteArray(QuantizationMath.BINARY_BYTES)

        cache.ensureLoaded("siglip2-bench", expectedCount = count) { sink ->
            for (i in 0 until count) {
                rng.nextBytes(tmpBytes)
                sink.add("p$i", tmpBytes, 1_700_000_000_000L + i * 1000L)
            }
        }
        assertEquals(count, cache.size)

        val estBytes = cache.estimatedBytes()
        val estMb = estBytes / (1024.0 * 1024.0)

        val query = ByteArray(QuantizationMath.BINARY_BYTES).also { rng.nextBytes(it) }

        // Warm up JIT
        repeat(5) {
            val top = cache.topKHamming(query, null, 300)
            assertEquals(300, top.size)
        }

        // Measure 20 warm scans
        val durationsMs = DoubleArray(20)
        for (run in durationsMs.indices) {
            val t0 = System.nanoTime()
            val top = cache.topKHamming(query, null, 300)
            durationsMs[run] = (System.nanoTime() - t0) / 1_000_000.0
            assertEquals(300, top.size)
        }
        durationsMs.sort()
        val p50 = durationsMs[9]
        val p95 = durationsMs[18] // 95th percentile of 20 samples
        val maxMs = durationsMs[19]

        Log.i(
            "VectorScanBenchmark",
            "50k x 768-d BinaryIndexCache: p50=${"%.2f".format(p50)}ms p95=${"%.2f".format(p95)}ms max=${"%.2f".format(maxMs)}ms estBytes=$estBytes (${"%.2f".format(estMb)} MiB)",
        )
        println(
            "VectorScanBenchmark: p50=${"%.2f".format(p50)}ms p95=${"%.2f".format(p95)}ms max=${"%.2f".format(maxMs)}ms estBytes=$estBytes (${"%.2f".format(estMb)} MiB)",
        )

        assertTrue("Expected p95 < 50 ms, got $p95 ms", p95 < 50.0)
        assertTrue("Expected estimatedBytes() < 15 MB, got $estBytes bytes ($estMb MiB)", estBytes < 15L * 1024L * 1024L)
    }
}
