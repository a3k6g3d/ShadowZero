package com.shadowzero.remote

import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The wire format the two windows share.  The PC page and this app read the same session from the
 * server, so a chat made in one must open in the other showing the same thing: the phone saves an
 * assistant turn that called tools exactly the way the page writes it (ui.rs:3739-3745 and 3748-3750,
 * the call blocks appended after the reply's text) and a tool result with the page's wrapper
 * (ui.rs:3886), and reads a message stored as parts the page's way (its messageText, ui.rs:4334).
 * The strings below are the page's own, byte for byte.
 */
class ChatWireTest {

    // the page's own form: one parameter tag per entry, the value on its own lines (ui.rs:3742)
    private val pageCall = "<tool_call>\n<function=read_file>\n<parameter=path>\nclients/android/Screens.kt\n</parameter>\n" +
        "<parameter=start>\n240\n</parameter>\n</function>\n</tool_call>"

    @Test
    fun callBlocksMatchThePageByteForByte() {
        assertEquals(pageCall, toolCallXml("read_file", """{"path":"clients/android/Screens.kt","start":240}"""))
        // the page re-serialises a value that is not a string (JSON.stringify), and keeps a
        // string's content without its quotes
        assertEquals(
            "<tool_call>\n<function=cmd>\n<parameter=command>\ngit status\n</parameter>\n<parameter=timeout_secs>\n60\n</parameter>\n</function>\n</tool_call>",
            toolCallXml("cmd", """{"command":"git status","timeout_secs":60}""")
        )
        assertEquals(
            "<tool_call>\n<function=glob>\n<parameter=pattern>\n*.kt\n</parameter>\n<parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>",
            toolCallXml("glob", """{"pattern":"*.kt","path":"src"}""")
        )
        // an argument that is an object or an array is stored as compact JSON text (the page's
        // JSON.stringify), on its own lines like every other value
        assertEquals(
            "<tool_call>\n<function=f>\n<parameter=fields>\n{\"a\":1}\n</parameter>\n</function>\n</tool_call>",
            toolCallXml("f", """{"fields":{"a":1}}""")
        )
        // no arguments: no parameter tags at all
        assertEquals(
            "<tool_call>\n<function=memory_list>\n</function>\n</tool_call>",
            toolCallXml("memory_list", "")
        )
        // arguments that will not parse are kept whole under _raw, and something that parses to
        // not-an-object (the page's { value: p }) under value
        assertEquals(
            "<tool_call>\n<function=f>\n<parameter=_raw>\nnot json\n</parameter>\n</function>\n</tool_call>",
            toolCallXml("f", "not json")
        )
        assertEquals(
            "<tool_call>\n<function=f>\n<parameter=value>\n[1,2]\n</parameter>\n</function>\n</tool_call>",
            toolCallXml("f", "[1,2]")
        )
    }

    @Test
    fun anAssistantTurnIsStoredThePagesWay() {
        val two = listOf("read_file" to """{"path":"a"}""", "cmd" to """{"command":"ls"}""")
        val saved = withCallXml("Let me look.", two)
        assertEquals("Let me look.\n" + toolCallXml("read_file", """{"path":"a"}""") + "\n" +
            toolCallXml("cmd", """{"command":"ls"}"""), saved)
        // a turn with no text is only the blocks (the page's rawContent empty case)
        assertEquals(toolCallXml("cmd", """{"command":"ls"}"""), withCallXml("", listOf("cmd" to """{"command":"ls"}""")))
        // a turn whose text already carries the model's own call block is saved as it came
        assertEquals(pageCall, withCallXml(pageCall, listOf("x" to "{}")))
        // a turn that called nothing keeps its text untouched
        assertEquals("An ordinary reply.", withCallXml("An ordinary reply.", emptyList()))
    }

    @Test
    fun aPhoneTurnSavedThisWayDrawsTheSameOnBothWindows() {
        // what the phone now stores for a tool turn: the page's own shape, so the page's parser
        // (renderSaved, ui.rs:4690-4711) finds the calls in the assistant message and shows the
        // tool cards it shows for its own chats - and the phone's renderer does the same here
        val saved = withCallXml("Let me read that.\n", listOf("read_file" to """{"path":"a","start":240}"""))
        val items = renderMessage(Msg("assistant", saved))
        assertEquals(2, items.size)
        assertEquals("Let me read that.", (items[0] as RenderItem.Text).text.trim())
        assertEquals("read_file", (items[1] as RenderItem.ToolCall).name)
        // the result card: the page's wrapper unwraps to its text, and the phone shows it too
        val wrapped = "<tool_response>\n(output #7) cargo test: 33 pass\n</tool_response>"
        assertEquals("cargo test: 33 pass", unwrapToolResponse(wrapped))
        assertFalse((renderMessage(Msg("tool", wrapped))[0] as RenderItem.ToolResult).error)
    }

    @Test
    fun theToolResultWrapperIsThePagesTagsNotDoubledBrackets() {
        // the wrapper's own constants must be the page's tags complete (ui.rs:3886) - exec() used
        // to write "<"+TOOL_OPEN+">" on top of a constant that already held the brackets, which
        // stored "<tool_response>" on disk and made the page's unwrapToolResponse (its regex is
        // ^<tool_response>) fail, so the page showed the raw wrapper instead of the output
        assertEquals("<tool_response>", ChatModel.TOOL_OPEN)
        assertEquals("</tool_response>", ChatModel.TOOL_CLOSE)
        assertEquals("<tool_response>\n(output #7) cargo test: 33 pass\n</tool_response>",
            ChatModel.TOOL_OPEN + "\n(output #7) cargo test: 33 pass\n" + ChatModel.TOOL_CLOSE)
        // and the page's own wrapper, byte for byte, unwraps the same here as there
        val pageWrapper = "<tool_response>\n(output #12) cargo test: 92 pass\n</tool_response>"
        assertEquals("cargo test: 92 pass", unwrapToolResponse(pageWrapper))
    }

    @Test
    fun aMessageStoredAsPartsReadsAsThePageDoes() {
        // a chat made on the PC with a picture in it stores its user turn as parts; the page
        // reads it as its text parts joined (messageText), and so does the phone now - it used
        // to fail reading such a chat, which is why the two windows showed different things
        val parts = Json.parseToJsonElement(
            """[{"type":"text","text":"look at this"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAA"}},{"type":"text","text":"and this"}]"""
        )
        assertEquals("look at this and this", contentText(parts))
        assertEquals("plain", contentText(Json.parseToJsonElement("\"plain\"")))
        assertEquals("", contentText(null))
        assertEquals("", contentText(Json.parseToJsonElement("""{"only":"a picture"}""")))
        // and such a turn is drawn as a bubble on the phone, not lost
        assertEquals(listOf(RenderItem.Text("You", "look at this and this")),
            renderMessage(Msg("user", contentText(parts))))
    }

    private fun assertFalse(b: Boolean) = org.junit.Assert.assertFalse(b)
}
