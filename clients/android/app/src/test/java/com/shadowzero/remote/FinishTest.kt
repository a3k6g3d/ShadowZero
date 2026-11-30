package com.shadowzero.remote

import org.junit.Assert.*
import org.junit.Test

/** The `finish` call drawn as the page's status card (STATUS 246). */
class FinishTest {
    private fun call(name: String, vararg params: Pair<String, String>) =
        "<tool_call>\n<function=$name>\n" + params.joinToString("") { (k, v) -> "<parameter=$k>\n$v\n</parameter>\n" } + "</function>\n</tool_call>"
    private fun result(text: String) = Msg("tool", "<tool_response>\n$text\n</tool_response>")
    private val asked = call(
        "finish",
        "done" to "- built the parser\n- ran the tests",
        "pending" to "1. not tried on a phone",
        "question" to "Ship it now?",
        "options" to "Ship it\nTest first"
    )

    @Test
    fun `a saved finish turn is a card, and its status result is not drawn`() {
        val items = renderWithPages(listOf(Msg("assistant", asked), result("Status recorded; waiting for the user's answer."), Msg("user", "Ship it")), emptyList())
        assertEquals(2, items.size)
        val card = items[0] as RenderItem.Finish
        assertEquals(listOf("built the parser", "ran the tests"), card.done)
        assertEquals(listOf("not tried on a phone"), card.pending)
        assertEquals("Ship it now?", card.question)
        assertEquals(listOf("Ship it", "Test first", "Not now"), card.options)
        assertTrue(items[1] is RenderItem.Text)
    }

    @Test
    fun `the card shows before its result has been saved`() {
        assertTrue(renderWithPages(listOf(Msg("assistant", asked)), emptyList()).single() is RenderItem.Finish)
    }

    @Test
    fun `a card ends the run of tool steps before it`() {
        val items = renderWithPages(
            listOf(Msg("assistant", call("cmd", "command" to "dir")), result("a.txt"), Msg("assistant", asked), result("Status recorded.")),
            emptyList()
        )
        assertEquals(2, items.size)
        assertEquals(1, (items[0] as RenderItem.ToolGroup).steps.size)
        assertTrue(items[1] is RenderItem.Finish)
    }

    @Test
    fun `a refused finish stays a tool step`() {
        val items = renderWithPages(listOf(Msg("assistant", asked), result("error: call finish alone")), emptyList())
        assertTrue(items.none { it is RenderItem.Finish })
        assertEquals("finish", (items.single() as RenderItem.ToolGroup).steps.single().name)
    }

    @Test
    fun `finish beside another call stays tool steps, and an empty finish too`() {
        val two = Msg("assistant", call("cmd", "command" to "dir") + "\n" + asked)
        assertTrue(renderWithPages(listOf(two), emptyList()).none { it is RenderItem.Finish })
        assertTrue(renderWithPages(listOf(Msg("assistant", call("finish"))), emptyList()).none { it is RenderItem.Finish })
    }

    @Test
    fun `prose and thinking come before the card`() {
        val items = renderWithPages(listOf(Msg("assistant", "All set.\n$asked", reasoning = "check")), emptyList())
        assertTrue(items[0] is RenderItem.Thinking)
        assertEquals("All set.", (items[1] as RenderItem.Text).text)
        assertTrue(items[2] is RenderItem.Finish)
    }

    @Test
    fun `a page break before the card or on its result is kept`() {
        val msgs = listOf(Msg("user", "go"), Msg("assistant", asked), result("Status recorded."))
        assertTrue(renderWithPages(msgs, listOf(1))[1] is RenderItem.PageBreak)
        assertEquals(RenderItem.PageBreak(2), renderWithPages(msgs, listOf(2)).last())
    }

    @Test
    fun `lists written as JSON are read, trailing commas and broken quoting included`() {
        assertEquals(listOf("one", "two"), finishItems("[\"one\", \"two\"]"))
        assertEquals(listOf("one", "two"), finishItems("[\n\"one\",\n\"two\",\n]"))
        assertEquals(listOf("say \"hi\" now", "two"), finishItems("[\n\"say \"hi\" now\",\n\"two\"\n]"))
        assertEquals(listOf("fix (done, 3)", "a - b"), finishItems("[{\"item\": \"fix\", \"status\": \"done\", \"n\": 3}, {\"x\": \"a\", \"y\": \"b\"}]"))
        assertEquals(12, finishItems((1..20).joinToString("\n") { "item $it" }).size)
    }

    @Test
    fun `not_done stands in for pending, and no Not now beside an answer that declines`() {
        val card = parseFinish(listOf("not_done" to "a", "question" to "Go?", "options" to "Yes\nLeave it"))!!
        assertEquals(listOf("a"), card.pending)
        assertEquals(listOf("Yes", "Leave it"), card.options)
        // answers only come with a question
        assertEquals(emptyList<String>(), parseFinish(listOf("done" to "a", "options" to "Yes"))!!.options)
        assertNull(parseFinish(listOf("options" to "Yes")))
    }
}
