package app.inphotomaniak.ml.host

import app.inphotomaniak.Asset
import app.inphotomaniak.CaptureDate
import app.inphotomaniak.Collections
import app.inphotomaniak.GalleryState
import app.inphotomaniak.RemoteEntry
import app.inphotomaniak.collectionId
import app.inphotomaniak.visibleAssets
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HostBridgeCoilKeyTest {

    @Test
    fun `coilThumbnailCacheKey matches MediaComponents formula byte-for-byte`() {
        val driveId = "987654"
        val entry = RemoteEntry(
            path = "/1234~Vacation/42~IMG_0001+test.jpg",
            name = "IMG_0001+test.jpg",
            directory = false,
            mime = "image/jpeg",
            modified = 1700000000000L,
            etag = "1700000000000:4096:v2",
        )
        // MediaComponents.kt:32 with thumbnail = true
        val mediaComponentsKey = "$driveId:${entry.path}:${entry.etag}:${entry.modified}:true"
        assertEquals(mediaComponentsKey, buildCoilThumbnailCacheKey(driveId, entry))
    }

    @Test
    fun `ELIGIBLE_IMAGE_MIMES contains exactly the 6 supported image formats`() {
        assertEquals(
            setOf("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif", "image/avif"),
            ELIGIBLE_IMAGE_MIMES,
        )
    }

    @Test
    fun `toEligibleHostMediaAsset filters strictly to ELIGIBLE_IMAGE_MIMES and preserves collectionId`() {
        val jpeg = Asset(
            entry = RemoteEntry("/7~Photos/101~a.jpg", "a.jpg", false, "image/jpeg", 1000L, "e1"),
            date = CaptureDate(1700000001000L, "2023-11-14", "DateTimeOriginal"),
            metadataRead = true,
        )
        val gif = Asset(
            entry = RemoteEntry("/7~Photos/102~anim.gif", "anim.gif", false, "image/gif", 1000L, "e2"),
            date = CaptureDate(1700000002000L, "2023-11-14", "DateTimeOriginal"),
            metadataRead = true,
        )
        val video = Asset(
            entry = RemoteEntry("/7~Photos/103~clip.mp4", "clip.mp4", false, "video/mp4", 1000L, "e3"),
            date = CaptureDate(1700000003000L, "2023-11-14", "DateTimeOriginal"),
            metadataRead = true,
        )
        val dng = Asset(
            entry = RemoteEntry("/7~Photos/104~raw.dng", "raw.dng", false, "image/x-adobe-dng", 1000L, "e4"),
            date = CaptureDate(1700000004000L, "2023-11-14", "DateTimeOriginal"),
            metadataRead = true,
        )
        val unreadDate = Asset(
            entry = RemoteEntry("/7~Photos/105~b.heic", "b.heic", false, "image/heic", 1000L, "e5"),
            date = CaptureDate(1000L, "1970-01-01", "Remote modification"),
            metadataRead = false,
        )
        val dir = Asset(
            entry = RemoteEntry("/7~Photos/106~sub/", "sub", true, "image/jpeg", 1000L, "e6"),
            date = CaptureDate(1000L, "1970-01-01", "Remote modification"),
            metadataRead = true,
        )
        val upperCaseMime = Asset(
            entry = RemoteEntry("/7~Photos/107~c.WEBP", "c.WEBP", false, "IMAGE/WEBP", 1000L, "e7"),
            date = CaptureDate(0L, "", "Unknown date"),
            metadataRead = true,
        )

        val mappedJpeg = toEligibleHostMediaAsset(jpeg)
        assertNotNull(mappedJpeg)
        assertEquals(jpeg.entry.collectionId(), mappedJpeg!!.fileId)
        assertEquals("101", mappedJpeg.fileId)
        assertEquals("e1", mappedJpeg.etag)
        assertEquals(1700000001000L, mappedJpeg.capturedMs)
        assertNull(mappedJpeg.exifLat)
        assertNull(mappedJpeg.exifLon)
        assertEquals("image/jpeg", mappedJpeg.mimeType)

        assertNull(toEligibleHostMediaAsset(gif))
        assertNull(toEligibleHostMediaAsset(video))
        assertNull(toEligibleHostMediaAsset(dng))
        assertNull(toEligibleHostMediaAsset(dir))

        val mappedUnread = toEligibleHostMediaAsset(unreadDate)
        assertNotNull(mappedUnread)
        assertNull(mappedUnread!!.capturedMs)

        val mappedUpper = toEligibleHostMediaAsset(upperCaseMime)
        assertNotNull(mappedUpper)
        assertNull(mappedUpper!!.capturedMs)
    }

    @Test
    fun `archived file IDs match Collections collectionId semantics`() {
        val a1 = Asset(RemoteEntry("/1~Root/55~one.jpg", "one.jpg", false, "image/jpeg", 0L, "e1"), CaptureDate(0L, "", ""), true)
        val a2 = Asset(RemoteEntry("/1~Root/66~two.png", "two.png", false, "image/png", 0L, "e2"), CaptureDate(0L, "", ""), true)
        val state = GalleryState(
            assets = listOf(a1, a2),
            collections = Collections(archived = setOf("55")),
            collectionView = "all",
        )
        assertEquals(setOf("55"), state.collections.archived)
        val visible = state.visibleAssets().map { it.entry.collectionId() }
        assertEquals(listOf("66"), visible)
        assertTrue("55" in state.collections.archived)
    }
}
