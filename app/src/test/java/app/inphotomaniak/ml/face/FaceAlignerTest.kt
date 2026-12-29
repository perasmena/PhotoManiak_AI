package app.inphotomaniak.ml.face

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class FaceAlignerTest {

    @Test
    fun identityLandmarksProduceIdentityTransformAndExactWarp() {
        val dst = FaceAligner.CANONICAL_SFACE_LANDMARKS_5
        val tf = FaceAligner.estimateSimilarityTransform4Dof(dst, dst)
        assertNotNull(tf)
        tf!!
        assertEquals(1.0, tf.a, 1e-5)
        assertEquals(0.0, tf.b, 1e-5)
        assertEquals(0.0, tf.tx, 1e-4)
        assertEquals(0.0, tf.ty, 1e-4)
        for (p in dst) {
            val mapped = tf.apply(p)
            assertEquals(p.x, mapped.x, 1e-4f)
            assertEquals(p.y, mapped.y, 1e-4f)
        }
    }

    @Test
    fun rotatedAndScaledLandmarksMapAccuratelyWithoutReflection() {
        val dst = FaceAligner.CANONICAL_SFACE_LANDMARKS_5
        val angleRad = Math.toRadians(23.0)
        val scale = 2.4
        val tx = 45.0
        val ty = 30.0
        val c = cos(angleRad)
        val s = sin(angleRad)

        // Generate source points by applying similarity transform to dst.
        val src = Array(dst.size) { i ->
            val x = scale * (c * dst[i].x - s * dst[i].y) + tx
            val y = scale * (s * dst[i].x + c * dst[i].y) + ty
            Point2f(x.toFloat(), y.toFloat())
        }

        val tf = FaceAligner.estimateSimilarityTransform4Dof(src, dst)
        assertNotNull(tf)
        tf!!
        assertTrue("Scale determinant must be positive", tf.determinant() > 0.0)
        for (i in dst.indices) {
            val mapped = tf.apply(src[i])
            assertEquals("x mismatch at $i", dst[i].x, mapped.x, 1e-3f)
            assertEquals("y mismatch at $i", dst[i].y, mapped.y, 1e-3f)
        }
    }

    @Test
    fun reflectedPointsStillEnforceProperRotationWithoutReflection() {
        val dst = FaceAligner.CANONICAL_SFACE_LANDMARKS_5
        // Mirror horizontally around x = 56
        val mirrored = Array(dst.size) { i ->
            Point2f(112f - dst[i].x, dst[i].y)
        }
        val tf = FaceAligner.estimateSimilarityTransform4Dof(mirrored, dst)
        assertNotNull(tf)
        tf!!
        // Proper 2D similarity matrix [[a, -b], [b, a]] always has det = a^2 + b^2 > 0.
        assertTrue(tf.determinant() > 0.0)
    }

    @Test
    fun degeneratePointsReturnNull() {
        val same = Array(5) { Point2f(10f, 10f) }
        assertNull(FaceAligner.estimateSimilarityTransform4Dof(same))
    }

    @Test
    fun warpRgb112AppliesZeroBorderAndNormalizesToMinusOnePlusOne() {
        val w = 112
        val h = 112
        val pixels = IntArray(w * h) { 0xFFFFFFFF.toInt() } // pure white (255,255,255)
        // Shift source landmarks right by 20px so left 20px of destination falls out of bounds.
        val shiftedSrc = Array(5) { i ->
            val p = FaceAligner.CANONICAL_SFACE_LANDMARKS_5[i]
            Point2f(p.x - 20f, p.y)
        }
        val out = FaceAligner.warpRgb112(pixels, w, h, shiftedSrc)
        assertNotNull(out)
        out!!
        assertEquals(3 * 112 * 112, out.size)

        val hw = 112 * 112
        // x=0, y=56 maps to sx=-20 -> zero border (0 -> -1.0f)
        val borderIdx = 56 * 112 + 0
        assertEquals(-1.0f, out[borderIdx], 1e-4f) // R
        assertEquals(-1.0f, out[hw + borderIdx], 1e-4f) // G
        assertEquals(-1.0f, out[2 * hw + borderIdx], 1e-4f) // B

        // x=56, y=56 maps to sx=36 -> white pixel (255 -> +1.0f)
        val insideIdx = 56 * 112 + 56
        assertEquals(1.0f, out[insideIdx], 1e-4f) // R
        assertEquals(1.0f, out[hw + insideIdx], 1e-4f) // G
        assertEquals(1.0f, out[2 * hw + insideIdx], 1e-4f) // B
    }

    @Test
    fun nonSquareBitmapBboxNormalizationIsExactInYuNetDecoder() {
        val srcW = 384
        val srcH = 240
        val dummyLms = Array(5) { Point2f(100f, 100f) }
        val raw = listOf(
            YuNetDecoder.RawFaceDetection(
                bboxX = 96f,
                bboxY = 60f,
                bboxW = 96f,
                bboxH = 60f,
                score = 0.92f,
                landmarks5 = dummyLms,
            ),
        )
        val normalized = YuNetDecoder.filterNmsAndNormalize(raw, srcWidth = srcW, srcHeight = srcH)
        assertEquals(1, normalized.size)
        val det = normalized[0]
        assertEquals(0.25f, det.bboxX, 1e-5f)
        assertEquals(0.25f, det.bboxY, 1e-5f)
        assertEquals(0.25f, det.bboxW, 1e-5f)
        assertEquals(0.25f, det.bboxH, 1e-5f)
    }

    @Test
    fun yuNetDecodeStridedInvertsTopLeftLetterboxOnNonSquareImage() {
        val srcW = 384
        val srcH = 192
        val scale = 320f / 384f
        val cols8 = 40
        val rows8 = 40
        val n8 = cols8 * rows8
        val cols16 = 20
        val n16 = cols16 * cols16
        val cols32 = 10
        val n32 = cols32 * cols32

        val outputs = linkedMapOf(
            "cls_8" to FloatArray(n8),
            "obj_8" to FloatArray(n8),
            "bbox_8" to FloatArray(n8 * 4),
            "kps_8" to FloatArray(n8 * 10),
            "cls_16" to FloatArray(n16),
            "obj_16" to FloatArray(n16),
            "bbox_16" to FloatArray(n16 * 4),
            "kps_16" to FloatArray(n16 * 10),
            "cls_32" to FloatArray(n32),
            "obj_32" to FloatArray(n32),
            "bbox_32" to FloatArray(n32 * 4),
            "kps_32" to FloatArray(n32 * 10),
        )

        // Place one strong face centered at letterbox (160, 80) with size 64x64.
        val r = 10
        val c = 20
        val idx = r * cols8 + c
        outputs["cls_8"]!![idx] = 0.81f
        outputs["obj_8"]!![idx] = 1.0f // sqrt(0.81) = 0.90
        outputs["bbox_8"]!![idx * 4 + 0] = 0f
        outputs["bbox_8"]!![idx * 4 + 1] = 0f
        outputs["bbox_8"]!![idx * 4 + 2] = kotlin.math.ln(64f / 8f)
        outputs["bbox_8"]!![idx * 4 + 3] = kotlin.math.ln(64f / 8f)
        for (k in 0 until 5) {
            outputs["kps_8"]!![idx * 10 + 2 * k] = (k - 2).toFloat()
            outputs["kps_8"]!![idx * 10 + 2 * k + 1] = 0f
        }

        val dets = YuNetDecoder.decodeStridedOutputs(outputs, srcWidth = srcW, srcHeight = srcH)
        assertEquals(1, dets.size)
        val d = dets[0]
        val expectedX1 = ((160f - 32f) / scale) / srcW
        val expectedY1 = ((80f - 32f) / scale) / srcH
        val expectedW = (64f / scale) / srcW
        val expectedH = (64f / scale) / srcH
        assertEquals(0.90f, d.score, 1e-4f)
        assertEquals(expectedX1, d.bboxX, 1e-3f)
        assertEquals(expectedY1, d.bboxY, 1e-3f)
        assertEquals(expectedW, d.bboxW, 1e-3f)
        assertEquals(expectedH, d.bboxH, 1e-3f)
    }
}
