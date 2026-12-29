package app.inphotomaniak.ml.face

import android.graphics.Bitmap
import kotlin.math.floor
import kotlin.math.sqrt

data class Point2f(val x: Float, val y: Float)

/**
 * Proper 2D 4-DOF similarity transform (uniform scale s > 0, rotation theta with det(R) = +1,
 * translation tx/ty; NO reflection):
 *   u = a * x - b * y + tx
 *   v = b * x + a * y + ty
 */
data class SimilarityTransform2D(
    val a: Double,
    val b: Double,
    val tx: Double,
    val ty: Double,
) {
    fun determinant(): Double = a * a + b * b

    fun apply(p: Point2f): Point2f = Point2f(
        x = (a * p.x - b * p.y + tx).toFloat(),
        y = (b * p.x + a * p.y + ty).toFloat(),
    )

    fun inverse(u: Double, v: Double): Pair<Double, Double> {
        val det = determinant()
        val dx = u - tx
        val dy = v - ty
        val sx = (a * dx + b * dy) / det
        val sy = (-b * dx + a * dy) / det
        return sx to sy
    }
}

object FaceAligner {
    const val OUTPUT_SIZE = 112

    /** Exact 5 canonical SFace target landmarks in 112x112 coordinates. */
    val CANONICAL_SFACE_LANDMARKS_5: Array<Point2f> = arrayOf(
        Point2f(38.2946f, 51.6963f),
        Point2f(73.5318f, 51.5014f),
        Point2f(56.0252f, 71.7366f),
        Point2f(41.5493f, 92.3655f),
        Point2f(70.7299f, 92.2041f),
    )

    /**
     * Closed-form 2D Umeyama 4-DOF similarity transform enforcing det(R) = +1 (no reflection).
     * Returns null if points are degenerate or fewer than 2 pairs are provided.
     */
    fun estimateSimilarityTransform4Dof(
        src5: Array<Point2f>,
        dst5: Array<Point2f> = CANONICAL_SFACE_LANDMARKS_5,
    ): SimilarityTransform2D? {
        require(src5.size == dst5.size) { "Landmark count mismatch: ${src5.size} vs ${dst5.size}" }
        val n = src5.size
        if (n < 2) return null

        var meanSrcX = 0.0
        var meanSrcY = 0.0
        var meanDstX = 0.0
        var meanDstY = 0.0
        for (i in 0 until n) {
            meanSrcX += src5[i].x
            meanSrcY += src5[i].y
            meanDstX += dst5[i].x
            meanDstY += dst5[i].y
        }
        meanSrcX /= n
        meanSrcY /= n
        meanDstX /= n
        meanDstY /= n

        var varSrc = 0.0
        var dotSum = 0.0
        var crossSum = 0.0
        for (i in 0 until n) {
            val sx = src5[i].x - meanSrcX
            val sy = src5[i].y - meanSrcY
            val dx = dst5[i].x - meanDstX
            val dy = dst5[i].y - meanDstY
            varSrc += sx * sx + sy * sy
            dotSum += sx * dx + sy * dy
            crossSum += sx * dy - sy * dx
        }
        varSrc /= n
        val avgDot = dotSum / n
        val avgCross = crossSum / n
        if (varSrc <= 1e-12 || !varSrc.isFinite()) return null

        val r = sqrt(avgDot * avgDot + avgCross * avgCross)
        if (r <= 1e-12 || !r.isFinite()) return null

        // Optimal proper similarity: scale = r / varSrc, cos = avgDot / r, sin = avgCross / r
        // => a = scale * cos = avgDot / varSrc, b = scale * sin = avgCross / varSrc.
        val a = avgDot / varSrc
        val b = avgCross / varSrc
        val tx = meanDstX - (a * meanSrcX - b * meanSrcY)
        val ty = meanDstY - (b * meanSrcX + a * meanSrcY)
        if (!a.isFinite() || !b.isFinite() || !tx.isFinite() || !ty.isFinite()) return null

        return SimilarityTransform2D(a = a, b = b, tx = tx, ty = ty)
    }

    /**
     * Pure JVM bilinear warp with zero-border fill outputting [1, 3, 112, 112] NCHW RGB
     * normalized as (px - 127.5f) / 127.5f.
     */
    fun warpRgb112(
        pixelsArgb: IntArray,
        srcW: Int,
        srcH: Int,
        srcLandmarks: Array<Point2f>,
        dstLandmarks: Array<Point2f> = CANONICAL_SFACE_LANDMARKS_5,
    ): FloatArray? {
        if (srcW <= 0 || srcH <= 0 || pixelsArgb.size < srcW * srcH) return null
        val tf = estimateSimilarityTransform4Dof(srcLandmarks, dstLandmarks) ?: return null
        val det = tf.determinant()
        if (det <= 1e-12 || !det.isFinite()) return null

        val hw = OUTPUT_SIZE * OUTPUT_SIZE
        val out = FloatArray(3 * hw)
        val maxX = (srcW - 1).toDouble()
        val maxY = (srcH - 1).toDouble()
        val zeroNorm = (0f - 127.5f) / 127.5f

        val a = tf.a
        val b = tf.b
        val tx = tf.tx
        val ty = tf.ty
        val invDet = 1.0 / det

        for (v in 0 until OUTPUT_SIZE) {
            val dy = v.toDouble() - ty
            val rowOffset = v * OUTPUT_SIZE
            for (u in 0 until OUTPUT_SIZE) {
                val dx = u.toDouble() - tx
                val sx = (a * dx + b * dy) * invDet
                val sy = (-b * dx + a * dy) * invDet
                val idx = rowOffset + u

                if (sx < 0.0 || sx > maxX || sy < 0.0 || sy > maxY || !sx.isFinite() || !sy.isFinite()) {
                    out[idx] = zeroNorm
                    out[hw + idx] = zeroNorm
                    out[2 * hw + idx] = zeroNorm
                    continue
                }

                val x0 = floor(sx).toInt().coerceIn(0, srcW - 1)
                val y0 = floor(sy).toInt().coerceIn(0, srcH - 1)
                val x1 = (x0 + 1).coerceAtMost(srcW - 1)
                val y1 = (y0 + 1).coerceAtMost(srcH - 1)
                val fx = (sx - x0).toFloat()
                val fy = (sy - y0).toFloat()
                val w00 = (1f - fx) * (1f - fy)
                val w10 = fx * (1f - fy)
                val w01 = (1f - fx) * fy
                val w11 = fx * fy

                val p00 = pixelsArgb[y0 * srcW + x0]
                val p10 = pixelsArgb[y0 * srcW + x1]
                val p01 = pixelsArgb[y1 * srcW + x0]
                val p11 = pixelsArgb[y1 * srcW + x1]

                val r = w00 * ((p00 ushr 16) and 0xFF) +
                    w10 * ((p10 ushr 16) and 0xFF) +
                    w01 * ((p01 ushr 16) and 0xFF) +
                    w11 * ((p11 ushr 16) and 0xFF)
                val g = w00 * ((p00 ushr 8) and 0xFF) +
                    w10 * ((p10 ushr 8) and 0xFF) +
                    w01 * ((p01 ushr 8) and 0xFF) +
                    w11 * ((p11 ushr 8) and 0xFF)
                val bl = w00 * (p00 and 0xFF) +
                    w10 * (p10 and 0xFF) +
                    w01 * (p01 and 0xFF) +
                    w11 * (p11 and 0xFF)

                out[idx] = (r - 127.5f) / 127.5f
                out[hw + idx] = (g - 127.5f) / 127.5f
                out[2 * hw + idx] = (bl - 127.5f) / 127.5f
            }
        }
        return out
    }

    /**
     * Aligns directly from a software ARGB_8888 bitmap (e.g. 384x384 thumbnail) onto SFace's
     * canonical 112x112 NCHW RGB float32 tensor.
     */
    fun alignToSfaceNchw112(bitmap: Bitmap, srcLandmarks: Array<Point2f>): FloatArray? {
        val soft = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        try {
            val w = soft.width
            val h = soft.height
            val pixels = IntArray(w * h)
            soft.getPixels(pixels, 0, w, 0, 0, w, h)
            return warpRgb112(pixels, w, h, srcLandmarks)
        } finally {
            if (soft !== bitmap) soft.recycle()
        }
    }
}
