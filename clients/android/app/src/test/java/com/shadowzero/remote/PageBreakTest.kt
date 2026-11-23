package com.shadowzero.remote

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Context pages (STATUS 207/209): the PC page saves where each page of a chat began in the chat's
 *  snapshot, and the phone draws a divider there, as the page does. */
class PageBreakTest {

    private fun session(json: String) = Json.parseToJsonElement(json).jsonObject

    @Test
    fun pagesComeFromTheSnapshotAndStayInsideTheChat() {
        assertEquals(listOf(7, 11, 15), pagesOf(session("""{"snapshot":{"upto":15,"text":"x","pages":[15,7,11,7]}}"""), 19))
        // a snapshot saved before pages were kept: its upto is the one page
        assertEquals(listOf(838), pagesOf(session("""{"snapshot":{"upto":838,"text":"x"}}"""), 860))
        // positions outside the chat (an older, longer copy) are dropped; no snapshot, no pages
        assertEquals(listOf(5), pagesOf(session("""{"snapshot":{"upto":5,"text":"x","pages":[0,5,40]}}"""), 10))
        assertEquals(emptyList<Int>(), pagesOf(session("""{"history":[]}"""), 10))
        assertEquals(emptyList<Int>(), pagesOf(null, 10))
    }

    @Test
    fun aDividerIsDrawnBeforeTheMessageWhereAPageBeganAndEndsAToolGroup() {
        val call = { n: Int -> Msg("assistant", "step $n\n<tool_call>\n<function=read_file>\n<parameter=path>\nf$n\n</parameter>\n</function>\n</tool_call>") }
        val result = { n: Int -> Msg("tool", "<tool_response>\nresult $n\n</tool_response>") }
        val msgs = listOf(Msg("user", "task"), call(1), result(1), call(2), result(2), call(3), result(3))
        val plain = renderWithPages(msgs, emptyList())
        assertTrue(plain.none { it is RenderItem.PageBreak })
        val paged = renderWithPages(msgs, listOf(3))
        val at = paged.indexOfFirst { it is RenderItem.PageBreak }
        assertEquals(RenderItem.PageBreak(3), paged[at])
        // the steps before the divider and after it are drawn on their own sides of it
        assertTrue(paged.subList(0, at).any { it is RenderItem.ToolCall || it is RenderItem.ToolGroup })
        assertTrue(paged.subList(at + 1, paged.size).any { it is RenderItem.ToolCall || it is RenderItem.ToolGroup })
        // nothing else changes: the same prose bubbles, in the same order
        assertEquals(plain.filterIsInstance<RenderItem.Text>(), paged.filterIsInstance<RenderItem.Text>())
    }
}
