package app.inphotomaniak.ml.vector

import app.inphotomaniak.ml.models.MlPreprocessing
import kotlin.math.abs
import kotlin.math.roundToInt

data class QuantizedVector768(
    val binary96: ByteArray,
    val int8: ByteArray,
    val scale: Float,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is QuantizedVector768) return false
        return scale == other.scale &&
            binary96.contentEquals(other.binary96) &&
            int8.contentEquals(other.int8)
    }

    override fun hashCode(): Int {
        var result = binary96.contentHashCode()
        result = 31 * result + int8.contentHashCode()
        result = 31 * result + scale.hashCode()
        return result
    }
}

object QuantizationMath {
    const val DIM_768: Int = 768
    const val BINARY_BYTES: Int = 96
    const val BINARY_LONGS: Int = 12

    /**
     * MSB-first sign quantization: bit 1 iff v[i] >= 0f.
     * Byte index = i ushr 3, bit position = 7 - (i and 7).
     */
    fun toBinary96(vector: FloatArray): ByteArray {
        require(vector.size == DIM_768) { "Expected $DIM_768-d vector, got ${vector.size}" }
        val out = ByteArray(BINARY_BYTES)
        var i = 0
        for (byteIdx in 0 until BINARY_BYTES) {
            var b = 0
            for (bitPos in 7 downTo 0) {
                if (vector[i++] >= 0f) {
                    b = b or (1 shl bitPos)
                }
            }
            out[byteIdx] = b.toByte()
        }
        return out
    }

    /**
     * Symmetric INT8 quantization:
     * maxAbs = max(1e-6f, max(|v|)), scale = maxAbs / 127f, round(v[i] / scale).coerceIn(-127, 127).
     */
    fun toInt8(vector: FloatArray): Pair<ByteArray, Float> {
        var maxAbs = 1e-6f
        for (v in vector) {
            if (v.isFinite()) {
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }
        }
        val scale = maxAbs / 127f
        val invScale = 1f / scale
        val out = ByteArray(vector.size)
        for (i in vector.indices) {
            val v = vector[i]
            val q = if (v.isFinite()) (v * invScale).roundToInt().coerceIn(-127, 127) else 0
            out[i] = q.toByte()
        }
        return out to scale
    }

    /**
     * L2-normalizes a 768-d FP32 vector (safely producing zeros for zero-norm/non-finite input),
     * then produces both 96-byte MSB-first binary sign code and symmetric INT8 vector + scale.
     */
    fun quantize768(fp32: FloatArray): QuantizedVector768 {
        require(fp32.size == DIM_768) { "Expected $DIM_768-d vector, got ${fp32.size}" }
        val unit = MlPreprocessing.l2Normalize(fp32)
        val binary96 = toBinary96(unit)
        val (int8, scale) = toInt8(unit)
        return QuantizedVector768(binary96 = binary96, int8 = int8, scale = scale)
    }

    fun dequantizeInt8(int8: ByteArray, scale: Float): FloatArray {
        val out = FloatArray(int8.size)
        for (i in int8.indices) {
            out[i] = int8[i].toFloat() * scale
        }
        return out
    }

    fun packBinary96ToLongs(
        binary96: ByteArray,
        dst: LongArray,
        dstLongOffset: Int = 0,
        srcOffset: Int = 0,
    ) {
        var bOff = srcOffset
        for (j in 0 until BINARY_LONGS) {
            dst[dstLongOffset + j] = readLongBigEndian(binary96, bOff)
            bOff += 8
        }
    }

    fun hammingDistance96(a: ByteArray, aOffset: Int = 0, b: ByteArray, bOffset: Int = 0): Int {
        var dist = 0
        var ao = aOffset
        var bo = bOffset
        for (j in 0 until BINARY_LONGS) {
            val la = readLongBigEndian(a, ao)
            val lb = readLongBigEndian(b, bo)
            dist += java.lang.Long.bitCount(la xor lb)
            ao += 8
            bo += 8
        }
        return dist
    }

    fun hammingDistance12Longs(a: LongArray, aOffset: Int, b: LongArray, bOffset: Int): Int {
        return java.lang.Long.bitCount(a[aOffset] xor b[bOffset]) +
            java.lang.Long.bitCount(a[aOffset + 1] xor b[bOffset + 1]) +
            java.lang.Long.bitCount(a[aOffset + 2] xor b[bOffset + 2]) +
            java.lang.Long.bitCount(a[aOffset + 3] xor b[bOffset + 3]) +
            java.lang.Long.bitCount(a[aOffset + 4] xor b[bOffset + 4]) +
            java.lang.Long.bitCount(a[aOffset + 5] xor b[bOffset + 5]) +
            java.lang.Long.bitCount(a[aOffset + 6] xor b[bOffset + 6]) +
            java.lang.Long.bitCount(a[aOffset + 7] xor b[bOffset + 7]) +
            java.lang.Long.bitCount(a[aOffset + 8] xor b[bOffset + 8]) +
            java.lang.Long.bitCount(a[aOffset + 9] xor b[bOffset + 9]) +
            java.lang.Long.bitCount(a[aOffset + 10] xor b[bOffset + 10]) +
            java.lang.Long.bitCount(a[aOffset + 11] xor b[bOffset + 11])
    }

    fun cosineInt8(qL2Fp32: FloatArray, vInt8: ByteArray, scale: Float): Float {
        require(qL2Fp32.size == vInt8.size) {
            "Vector size mismatch: ${qL2Fp32.size} vs ${vInt8.size}"
        }
        var dot = 0f
        for (i in qL2Fp32.indices) {
            dot += qL2Fp32[i] * vInt8[i].toFloat()
        }
        return dot * scale
    }

    /**
     * Zero-allocation top-K smallest Hamming distance scan over packed 12-Long vectors.
     * Returns indices sorted by (distance ASC, index ASC).
     */
    fun topKHamming(
        queryBinary96: ByteArray,
        packedVectors: LongArray,
        count: Int,
        candidateIndices: IntArray? = null,
        k: Int,
    ): IntArray {
        require(queryBinary96.size == BINARY_BYTES) {
            "Expected $BINARY_BYTES-byte binary query, got ${queryBinary96.size}"
        }
        if (k <= 0 || count <= 0) return IntArray(0)
        if (candidateIndices != null && candidateIndices.isEmpty()) return IntArray(0)

        val qLongs = LongArray(BINARY_LONGS)
        packBinary96ToLongs(queryBinary96, qLongs, 0)
        return topKHammingPacked(qLongs, packedVectors, count, candidateIndices, k)
    }

    internal fun topKHammingPacked(
        qLongs: LongArray,
        packedVectors: LongArray,
        count: Int,
        candidateIndices: IntArray?,
        k: Int,
    ): IntArray {
        val maxSize = if (candidateIndices != null) minOf(k, candidateIndices.size) else minOf(k, count)
        if (maxSize <= 0) return IntArray(0)

        val heapDist = IntArray(maxSize)
        val heapIdx = IntArray(maxSize)
        var heapSize = 0

        val q0 = qLongs[0]
        val q1 = qLongs[1]
        val q2 = qLongs[2]
        val q3 = qLongs[3]
        val q4 = qLongs[4]
        val q5 = qLongs[5]
        val q6 = qLongs[6]
        val q7 = qLongs[7]
        val q8 = qLongs[8]
        val q9 = qLongs[9]
        val q10 = qLongs[10]
        val q11 = qLongs[11]

        fun consider(idx: Int) {
            val base = idx * BINARY_LONGS
            val dist =
                java.lang.Long.bitCount(q0 xor packedVectors[base]) +
                    java.lang.Long.bitCount(q1 xor packedVectors[base + 1]) +
                    java.lang.Long.bitCount(q2 xor packedVectors[base + 2]) +
                    java.lang.Long.bitCount(q3 xor packedVectors[base + 3]) +
                    java.lang.Long.bitCount(q4 xor packedVectors[base + 4]) +
                    java.lang.Long.bitCount(q5 xor packedVectors[base + 5]) +
                    java.lang.Long.bitCount(q6 xor packedVectors[base + 6]) +
                    java.lang.Long.bitCount(q7 xor packedVectors[base + 7]) +
                    java.lang.Long.bitCount(q8 xor packedVectors[base + 8]) +
                    java.lang.Long.bitCount(q9 xor packedVectors[base + 9]) +
                    java.lang.Long.bitCount(q10 xor packedVectors[base + 10]) +
                    java.lang.Long.bitCount(q11 xor packedVectors[base + 11])

            if (heapSize < maxSize) {
                heapDist[heapSize] = dist
                heapIdx[heapSize] = idx
                siftUp(heapDist, heapIdx, heapSize)
                heapSize++
            } else {
                val rootDist = heapDist[0]
                if (dist < rootDist || (dist == rootDist && idx < heapIdx[0])) {
                    heapDist[0] = dist
                    heapIdx[0] = idx
                    siftDown(heapDist, heapIdx, 0, heapSize)
                }
            }
        }

        if (candidateIndices == null) {
            for (idx in 0 until count) {
                consider(idx)
            }
        } else {
            for (pos in candidateIndices.indices) {
                val idx = candidateIndices[pos]
                if (idx in 0 until count) {
                    consider(idx)
                }
            }
        }

        return sortHeapAscending(heapDist, heapIdx, heapSize)
    }

    internal fun siftUp(heapDist: IntArray, heapIdx: IntArray, startPos: Int) {
        var pos = startPos
        while (pos > 0) {
            val parent = (pos - 1) ushr 1
            if (isWorse(heapDist[pos], heapIdx[pos], heapDist[parent], heapIdx[parent])) {
                swap(heapDist, heapIdx, pos, parent)
                pos = parent
            } else {
                break
            }
        }
    }

    internal fun siftDown(heapDist: IntArray, heapIdx: IntArray, startPos: Int, size: Int) {
        var pos = startPos
        val half = size ushr 1
        while (pos < half) {
            var worst = (pos shl 1) + 1
            val right = worst + 1
            if (right < size && isWorse(heapDist[right], heapIdx[right], heapDist[worst], heapIdx[worst])) {
                worst = right
            }
            if (isWorse(heapDist[worst], heapIdx[worst], heapDist[pos], heapIdx[pos])) {
                swap(heapDist, heapIdx, pos, worst)
                pos = worst
            } else {
                break
            }
        }
    }

    internal fun sortHeapAscending(heapDist: IntArray, heapIdx: IntArray, size: Int): IntArray {
        val out = IntArray(size)
        var remaining = size
        for (writePos in size - 1 downTo 0) {
            out[writePos] = heapIdx[0]
            remaining--
            if (remaining > 0) {
                heapDist[0] = heapDist[remaining]
                heapIdx[0] = heapIdx[remaining]
                siftDown(heapDist, heapIdx, 0, remaining)
            }
        }
        return out
    }

    private fun isWorse(d1: Int, i1: Int, d2: Int, i2: Int): Boolean {
        return d1 > d2 || (d1 == d2 && i1 > i2)
    }

    private fun swap(heapDist: IntArray, heapIdx: IntArray, a: Int, b: Int) {
        val td = heapDist[a]
        heapDist[a] = heapDist[b]
        heapDist[b] = td
        val ti = heapIdx[a]
        heapIdx[a] = heapIdx[b]
        heapIdx[b] = ti
    }

    private fun readLongBigEndian(bytes: ByteArray, offset: Int): Long {
        return ((bytes[offset].toLong() and 0xFFL) shl 56) or
            ((bytes[offset + 1].toLong() and 0xFFL) shl 48) or
            ((bytes[offset + 2].toLong() and 0xFFL) shl 40) or
            ((bytes[offset + 3].toLong() and 0xFFL) shl 32) or
            ((bytes[offset + 4].toLong() and 0xFFL) shl 24) or
            ((bytes[offset + 5].toLong() and 0xFFL) shl 16) or
            ((bytes[offset + 6].toLong() and 0xFFL) shl 8) or
            (bytes[offset + 7].toLong() and 0xFFL)
    }
}
