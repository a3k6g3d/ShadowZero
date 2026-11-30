package com.shadowzero.remote

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The PC's media in the phone's chat (the page's rules, ui.rs MD_MEDIA), the memory notes by category and the order of the projects. */
class MediaTest {
    private fun media(md: String) = parseMarkdown(md).filterIsInstance<MdBlock.Media>()
    private fun words(md: String) = parseMarkdown(md).filterIsInstance<MdBlock.Para>().map { p -> p.spans.joinToString("") { it.text } }

    @Test
    fun aPictureOnItsOwnLineIsABlock() {
        val blocks = parseMarkdown("Assembled:\n\n![assembled](/v1/media/part_assembly.png)\n\nnext")
        assertEquals(
            listOf(MdBlock.Para(inlineSpans("Assembled:")), MdBlock.Media("assembled", "/v1/media/part_assembly.png"), MdBlock.Para(inlineSpans("next"))),
            blocks
        )
    }

    @Test
    fun aLocalhostPrefixIsDroppedAndWordsAroundStay() {
        val md = "see ![a **b** c](http://localhost:8081/v1/media/x_1.jpg) here"
        assertEquals(listOf(MdBlock.Media("a **b** c", "/v1/media/x_1.jpg")), media(md))
        assertEquals(listOf("see", "here"), words(md))
    }

    @Test
    fun otherAddressesStayWords() {
        val md = "![x](https://evil.example/a.png) ![y](/v1/media/../secret.png) ![m](https://evil.example/a.stl)"
        assertTrue(media(md).isEmpty())
        assertEquals(listOf(md), words(md))
    }

    @Test
    fun aLinkInsideCodeStaysCode() {
        assertTrue(media("use `![alt](/v1/media/a.png)` to show one").isEmpty())
    }

    @Test
    fun modelsShowWithOrWithoutTheMarkButPictureLinksDoNot() {
        val md = "![wheel](/v1/media/wheel_v2.stl) and [knot](/v1/media/knot.OBJ) and [cad](/v1/media/c.step)"
        assertEquals(listOf("/v1/media/wheel_v2.stl", "/v1/media/knot.OBJ", "/v1/media/c.step"), media(md).map { it.path })
        assertTrue(media("[a picture link](/v1/media/a.png)").isEmpty())
        assertEquals(MediaKind.MODEL, mediaKind("/v1/media/knot.OBJ"))
        assertEquals(MediaKind.VIDEO, mediaKind("/v1/media/c.mp4"))
        assertEquals(MediaKind.IMAGE, mediaKind("/v1/media/c.jpeg"))
    }

    @Test
    fun separatorsBetweenAndAfterMediaGo() {
        val two = parseMarkdown("![a](/v1/media/a.step) · ![b](/v1/media/b.step).")
        assertEquals(listOf<MdBlock>(MdBlock.Media("a", "/v1/media/a.step"), MdBlock.Media("b", "/v1/media/b.step")), two)
        assertEquals(listOf(". Next"), words("![p](/v1/media/p.png). Next"))
        assertEquals(listOf(", and more"), words("![p](/v1/media/p.png), and more"))
        assertEquals(listOf("— a caption"), words("![a](/v1/media/a.png) — a caption"))
        assertEquals(listOf("[a](/v1/media/a.png)."), words("[a](/v1/media/a.png)."))
    }

    @Test
    fun mediaInAListItemFollowsItsWords() {
        val blocks = parseMarkdown("- item ![p](/v1/media/p.webp)\n1. ![q](/v1/media/q.png)")
        assertEquals(
            listOf(MdBlock.Bullet(inlineSpans("item")), MdBlock.Media("p", "/v1/media/p.webp"), MdBlock.Media("q", "/v1/media/q.png")),
            blocks
        )
    }

    @Test
    fun aToolResultNamesItsFilesOnce() {
        val out = "saved /v1/media/a.png (also /v1/media/a.png) and /v1/media/clip.mp4; notes in /v1/media/readme.txt and /v1/media/x.pngx"
        assertEquals(listOf("/v1/media/a.png", "/v1/media/clip.mp4"), mediaPathsIn(out))
    }

    @Test
    fun theViewerStepsThroughTheChatsPicturesInOrder() {
        val items = listOf(
            RenderItem.Text("You", "look", listOf("data:image/jpeg;base64,AAA")),
            RenderItem.Text("ShadowZero", "![m](/v1/media/m.stl)\n![p](/v1/media/p.png)"),
            RenderItem.ToolResult("made /v1/media/gen.png and /v1/media/p.png", false)
        )
        assertEquals(listOf("data:image/jpeg;base64,AAA", "/v1/media/p.png", "/v1/media/gen.png"), picturesIn(items))
    }

    @Test
    fun aSentPictureIsDrawnNotCounted() {
        val items = renderMessage(Msg("user", "what is this", images = listOf("data:image/jpeg;base64,AAA")))
        assertEquals(listOf(RenderItem.Text("You", "what is this", listOf("data:image/jpeg;base64,AAA"))), items)
    }

    @Test
    fun notesAreReadGroupedAndSearched() {
        val notes = notesOf(Json.parseToJsonElement(
            """[{"id":1,"kind":"project","text":"Build with cargo","at":100},{"id":2,"kind":"user","text":"Likes short answers","at":200},
                {"id":3,"kind":"project","text":"Docs in docs","at":300},{"id":4,"kind":"odd","text":"x","at":1},{"text":"no id"}]"""
        ).jsonArray)
        assertEquals(4, notes.size)
        assertEquals("user", notes.first { it.id == 4L }.kind)
        val all = groupNotes(notes, "all", "")
        assertEquals(listOf("user", "project"), all.map { it.first })
        assertEquals(listOf(3L, 1L), all[1].second.map { it.id })
        assertEquals(listOf(1L), groupNotes(notes, "project", " CARGO ").flatMap { it.second }.map { it.id })
        assertTrue(groupNotes(notes, "reference", "").isEmpty())
    }

    @Test
    fun noteDatesReadAsOnThePc() {
        val now = 1_795_000_000_000L
        val s = now / 1000.0
        assertEquals("Today", noteWhen(s, now))
        assertEquals("Yesterday", noteWhen(s - 86400, now))
        assertEquals("3 days ago", noteWhen(s - 3 * 86400, now))
        assertTrue(noteWhen(s - 40 * 86400, now).contains("20"))
        assertEquals("", noteWhen(0.0, now))
    }

    @Test
    fun projectsKeepTheUsersOrderAndNewOnesComeFirst() {
        val projects = listOf("a" to 1.0, "b" to 3.0, "c" to 2.0)
        assertEquals(listOf("b", "c", "a"), orderProjectIds(emptyList(), projects))
        assertEquals(listOf("a", "b", "c"), orderProjectIds(listOf("a", "b", "c"), projects))
        assertEquals(listOf("d", "a", "c"), orderProjectIds(listOf("a", "gone", "c"), listOf("a" to 1.0, "c" to 2.0, "d" to 9.0)))
    }

    @Test
    fun theViewerLoadsItsPageAndModelsOnly() {
        assertEquals(ViewerRoute.PAGE, viewerRoute("https", "shadow.invalid", "/viewer.html", "GET"))
        assertEquals(ViewerRoute.MODEL, viewerRoute("https", "shadow.invalid", "/v1/media/part_v2.stl", "GET"))
        assertEquals(ViewerRoute.MODEL, viewerRoute("https", "shadow.invalid", "/v1/media/a.STEP", "GET"))
        for (bad in listOf(
            listOf("https", "shadow.invalid", "/v1/media/photo.png", "GET"), listOf("https", "shadow.invalid", "/v1/media/../x.stl", "GET"),
            listOf("https", "shadow.invalid", "/favicon.ico", "GET"), listOf("https", "example.com", "/viewer.html", "GET"),
            listOf("http", "shadow.invalid", "/viewer.html", "GET"), listOf("https", "shadow.invalid", "/v1/media/a.stl", "POST"),
            listOf("data", null, null, "GET")
        )) assertEquals(bad.toString(), ViewerRoute.REFUSE, viewerRoute(bad[0], bad[1], bad[2], bad[3]!!))
    }

    @Test
    fun movingAndDraggingRows() {
        assertEquals(listOf("b", "c", "a"), moved(listOf("a", "b", "c"), 0, 2))
        assertEquals(listOf("c", "a", "b"), moved(listOf("a", "b", "c"), 2, 0))
        assertEquals(listOf("a", "b"), moved(listOf("a", "b"), 5, 0))
        assertEquals(1, dragTarget(0, 60f, 100f, 3))
        assertEquals(0, dragTarget(0, 40f, 100f, 3))
        assertEquals(2, dragTarget(0, 900f, 100f, 3))
        assertEquals(0, dragTarget(2, -900f, 100f, 3))
    }
}
