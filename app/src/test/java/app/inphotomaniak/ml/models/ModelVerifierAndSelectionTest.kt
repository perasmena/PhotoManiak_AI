package app.inphotomaniak.ml.models

import app.inphotomaniak.ml.host.ModelArtifactId
import app.inphotomaniak.ml.host.ModelPackId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest

class ModelVerifierAndSelectionTest {

    @Test
    fun `manifest contains all 7 artifact IDs with HTTPS URLs and no forbidden tokens`() {
        val allIds = ModelArtifactId.entries.toSet()
        assertEquals(7, allIds.size)
        assertEquals(allIds, ModelManifest.artifacts.keys)

        val forbidden = listOf("insightface", "buffalo_", "scrfd_", "w600k_")
        for (id in allIds) {
            val spec = ModelManifest.specFor(id)
            assertEquals(id, spec.id)
            assertTrue("Expected https:// URL for $id: ${spec.httpsUrl}", spec.httpsUrl.startsWith("https://"))
            assertTrue("Invalid SHA-256 hex length/chars for $id: ${spec.sha256Hex}", ModelManifest.isValidSha256Hex(spec.sha256Hex))
            assertTrue("Invalid relativeFileName for $id: ${spec.relativeFileName}", ModelManifest.validateRelativeFileName(spec.relativeFileName))
            assertTrue("version must be non-blank for $id", spec.version.isNotBlank())
            assertTrue("compressedBytes must be > 0 for $id", spec.compressedBytes > 0L)
            assertTrue("uncompressedBytes must be > 0 for $id", spec.uncompressedBytes > 0L)
            val haystack = "${spec.httpsUrl} ${spec.relativeFileName} ${spec.version}".lowercase()
            for (token in forbidden) {
                assertFalse("Forbidden token '$token' found in manifest entry $id", haystack.contains(token))
            }
        }
        assertEquals(7L * 1024 * 1024 * 1024, ModelManifest.RAM_THRESHOLD_BYTES)
        assertEquals(500L * 1024 * 1024, ModelManifest.MAX_COMPRESSED_BYTES)
        assertEquals(true, ModelManifest.specFor(ModelArtifactId.GEONAMES_CITIES5000_DB).isGzipped)
        // Unified FACE_PACK version ensures active_face_model_ver matches both YuNet and SFace.
        assertEquals(
            ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR).version,
            ModelManifest.specFor(ModelArtifactId.SFACE_2021DEC_INT8).version,
        )
        assertEquals("face-v1", ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR).version)
    }

    @Test
    fun `selectSigLipTextArtifact enforces 7 GiB RAM arm64 and useQ4Text rules`() {
        val gib = 1024L * 1024 * 1024
        val sixGib = 6L * gib
        val sevenHalfGib = (7.5 * gib).toLong()

        // 7.5 GiB arm64 with useQ4Text = false -> INT8
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_INT8,
            ModelManifest.selectSigLipTextArtifact(sevenHalfGib, isArm64 = true, useQ4Text = false),
        )
        // 7.5 GiB arm64 with useQ4Text = true -> Q4
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_Q4,
            ModelManifest.selectSigLipTextArtifact(sevenHalfGib, isArm64 = true, useQ4Text = true),
        )
        // 6.0 GiB arm64 even with useQ4Text = false -> Q4
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_Q4,
            ModelManifest.selectSigLipTextArtifact(sixGib, isArm64 = true, useQ4Text = false),
        )
        // Non-arm64 (armeabi-v7a) always -> INT8 regardless of RAM or useQ4Text
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_INT8,
            ModelManifest.selectSigLipTextArtifact(sixGib, isArm64 = false, useQ4Text = true),
        )
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_INT8,
            ModelManifest.selectSigLipTextArtifact(sevenHalfGib, isArm64 = false, useQ4Text = true),
        )
        // Exact boundary 7 GiB with useQ4Text = false -> INT8
        assertEquals(
            ModelArtifactId.SIGLIP2_TEXT_INT8,
            ModelManifest.selectSigLipTextArtifact(ModelManifest.RAM_THRESHOLD_BYTES, isArm64 = true, useQ4Text = false),
        )
    }

    @Test
    fun `requiredPeakHeadroomBytes matches gzipped and raw formulas`() {
        val gzSpec = ModelArtifactSpec(
            id = ModelArtifactId.GEONAMES_CITIES5000_DB,
            packId = ModelPackId.GEONAMES_CITIES5000,
            version = "v1",
            httpsUrl = "https://example.invalid/geo.db.gz",
            sha256Hex = "0".repeat(64),
            isGzipped = true,
            compressedBytes = 10_000_000L,
            uncompressedBytes = 40_000_000L,
            relativeFileName = "geonames_cities5000.db",
        )
        assertEquals(50_000_000L, ModelManifest.requiredPeakHeadroomBytes(gzSpec, existingPartBytes = 0L))
        assertEquals(44_000_000L, ModelManifest.requiredPeakHeadroomBytes(gzSpec, existingPartBytes = 6_000_000L))
        // Oversized partial file clamps remaining compressed to 0
        assertEquals(40_000_000L, ModelManifest.requiredPeakHeadroomBytes(gzSpec, existingPartBytes = 12_000_000L))

        val rawSpec = gzSpec.copy(
            id = ModelArtifactId.YUNET_2023MAR,
            packId = ModelPackId.FACE_PACK,
            isGzipped = false,
            compressedBytes = 500_000L,
            uncompressedBytes = 500_000L,
            relativeFileName = "yunet.onnx",
        )
        val margin16MiB = 16L * 1024 * 1024
        assertEquals(500_000L + margin16MiB, ModelManifest.requiredPeakHeadroomBytes(rawSpec, existingPartBytes = 0L))
        assertEquals(200_000L + margin16MiB, ModelManifest.requiredPeakHeadroomBytes(rawSpec, existingPartBytes = 300_000L))
        assertEquals(margin16MiB, ModelManifest.requiredPeakHeadroomBytes(rawSpec, existingPartBytes = 900_000L))
    }

    @Test
    fun `validateRelativeFileName rejects path traversal and invalid names`() {
        assertTrue(ModelManifest.validateRelativeFileName("face_detection_yunet_2023mar.onnx"))
        assertTrue(ModelManifest.validateRelativeFileName("tokenizer.model"))
        assertTrue(ModelManifest.validateRelativeFileName("geonames_cities5000.db"))

        assertFalse(ModelManifest.validateRelativeFileName(""))
        assertFalse(ModelManifest.validateRelativeFileName("   "))
        assertFalse(ModelManifest.validateRelativeFileName("."))
        assertFalse(ModelManifest.validateRelativeFileName(".."))
        assertFalse(ModelManifest.validateRelativeFileName("../evil.onnx"))
        assertFalse(ModelManifest.validateRelativeFileName("a/../b.onnx"))
        assertFalse(ModelManifest.validateRelativeFileName("sub/file.onnx"))
        assertFalse(ModelManifest.validateRelativeFileName("sub\\file.onnx"))
        assertFalse(ModelManifest.validateRelativeFileName("file\u0000.onnx"))
        assertFalse(ModelManifest.validateRelativeFileName("file.onnx "))
        assertFalse(ModelManifest.validateRelativeFileName(" file.onnx"))
    }

    @Test
    fun `versionedArtifactPath isolates versions and blocks traversal`() {
        val root = Files.createTempDirectory("ml_models_test").toFile()
        try {
            val v1 = ModelManifest.specFor(ModelArtifactId.YUNET_2023MAR).copy(version = "v1")
            val v2 = v1.copy(version = "v2")
            val p1 = ModelManifest.versionedArtifactPath(root, v1)
            val p2 = ModelManifest.versionedArtifactPath(root, v2)

            assertTrue(p1.canonicalPath.startsWith(root.canonicalPath + File.separator))
            assertTrue(p2.canonicalPath.startsWith(root.canonicalPath + File.separator))
            assertTrue(p1.canonicalPath != p2.canonicalPath)
            assertTrue(p1.path.contains("yunet_2023mar${File.separator}v1${File.separator}${v1.relativeFileName}"))
            assertTrue(p2.path.contains("yunet_2023mar${File.separator}v2${File.separator}${v2.relativeFileName}"))

            val badFile = v1.copy(relativeFileName = "../escape.onnx")
            assertThrows(IllegalArgumentException::class.java) {
                ModelManifest.versionedArtifactPath(root, badFile)
            }
            val badVersion = v1.copy(version = "../../escape")
            assertThrows(IllegalArgumentException::class.java) {
                ModelManifest.versionedArtifactPath(root, badVersion)
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun `sha256 verification matches exact lowercase or uppercase digest and rejects mismatch`() {
        val tmp = Files.createTempFile("ml_sha_test", ".bin").toFile()
        try {
            val payload = "PhotoManiak local ML SHA-256 test payload".toByteArray(Charsets.UTF_8)
            tmp.writeBytes(payload)
            val expected = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }

            assertEquals(expected, ModelManifest.computeSha256Hex(tmp))
            assertTrue(ModelManifest.verifySha256(tmp, expected))
            assertTrue(ModelManifest.verifySha256(tmp, expected.uppercase()))
            assertFalse(ModelManifest.verifySha256(tmp, "0".repeat(64)))
            assertFalse(ModelManifest.verifySha256(tmp, "not-a-hash"))
            assertFalse(ModelManifest.verifySha256(File(tmp.parentFile, "missing.bin"), expected))
        } finally {
            tmp.delete()
        }
    }
}
