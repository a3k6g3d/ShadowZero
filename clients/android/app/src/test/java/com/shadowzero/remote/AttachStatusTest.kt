package com.shadowzero.remote

import kotlinx.serialization.json.*
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The waiting line and attachments, checked against what the page does (ui.rs applyTelemetry,
 *  shrinkImage, withAttachments, renderSaved). */
class AttachStatusTest {

    @Test
    fun theWaitingLineSaysHowFarTheReadingIs() {
        assertEquals("Reading your message: 68,389 / 83,906 tokens (81%)", readingStatus(true, 68389, 83906, 0))
        assertEquals("Thinking...  (1 waiting in line)", readingStatus(true, 83906, 83906, 1))
        assertEquals("Waiting for the PC...", readingStatus(false, 0, 0, 0))
    }

    @Test
    fun picturesAreSizedLikeThePage() {
        // a 4000x3000 photo: sqrt(768*768/12e6) = 0.2217 -> 886.8 x 665.1 -> 896 x 672 (multiples of 32)
        assertEquals(896 to 672, pictureSize(4000, 3000))
        assertEquals(64 to 64, pictureSize(10, 10))
        val (w, h) = pictureSize(1080, 2340)
        assertTrue(w % 32 == 0 && h % 32 == 0 && w * h <= 800 * 800)
    }

    @Test
    fun filesGoBeforeTheTextAndPicturesAsParts() {
        val m = withAttachments("what is wrong here?", listOf(Attachment("a.kt", text = "fun x() = 1"), Attachment("p.jpg", image = "data:image/jpeg;base64,AA")))
        assertEquals("File: a.kt\n```\nfun x() = 1\n```\n\nwhat is wrong here?", m.content)
        assertEquals(listOf("data:image/jpeg;base64,AA"), m.images)
        val c = contentJson(m).jsonArray
        assertEquals("image_url", c[0].jsonObject["type"]!!.jsonPrimitive.content)
        assertEquals("text", c[1].jsonObject["type"]!!.jsonPrimitive.content)
        assertEquals("Describe the picture.", withAttachments("", listOf(Attachment("p.jpg", image = "data:x"))).content)
        assertEquals("Please read the attached file(s).", withAttachments(" ", listOf(Attachment("a.txt", text = "t"))).content.substringAfterLast("\n"))
        assertEquals(JsonPrimitive("plain"), contentJson(Msg("user", "plain")))
    }

    @Test
    fun aSavedPictureComesBackAndTheBubbleShowsTheTypedText() {
        val m = withAttachments("why?", listOf(Attachment("a.kt", text = "x"), Attachment("p.jpg", image = "data:img")))
        val back = historyToMsgs(buildJsonArray { add(msgToJson(m)) }).single()
        assertEquals(m.content, back.content)
        assertEquals(listOf("data:img"), back.images)
        assertEquals("why?\n📎 a.kt  🖼 1 picture(s)", userShown(back))
        assertEquals("just text", userShown(Msg("user", "just text")))
    }
}
