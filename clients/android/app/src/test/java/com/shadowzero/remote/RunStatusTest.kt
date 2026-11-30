package com.shadowzero.remote

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The failed step's reason, the line that says what the PC is doing, and the open question (the page's STATUS 252-254 on the phone). */
class RunStatusTest {
    private fun call(name: String, vararg params: Pair<String, String>) =
        "<tool_call>\n<function=$name>\n" + params.joinToString("") { (k, v) -> "<parameter=$k>\n$v\n</parameter>\n" } + "</function>\n</tool_call>"
    private fun result(text: String) = Msg("tool", "<tool_response>\n$text\n</tool_response>")

    // ---- why a step failed

    @Test
    fun `ShadowZero's own error message is the reason, without its lead`() {
        assertEquals("no such file: a.txt", errorLine("error: no such file: a.txt\nmore detail"))
        assertEquals("file not found", errorLine("<tool_response>\n(output #12)\nERROR: file not found\n</tool_response>"))
    }

    @Test
    fun `a traceback gives its exception line, the last one`() {
        val out = "running\nTraceback (most recent call last):\n  File \"a.py\", line 3\nKeyError: 'a'\nDuring handling:\n" +
            "Traceback (most recent call last):\n  File \"a.py\", line 9\nValueError: bad input\n(note: this exact call was already made)"
        assertEquals("ValueError: bad input", errorLine(out))
    }

    @Test
    fun `a timeout or a cancel beats an earlier line that mentions an error`() {
        assertEquals("command timed out after 30s and was terminated.",
            errorLine("0 errors so far\n\nerror: command timed out after 30s and was terminated."))
        assertEquals("Cancelled: command interrupted by user.", errorLine("step 1 failed\nCancelled: command interrupted by user."))
    }

    @Test
    fun `the line that names the trouble, else the last line`() {
        assertEquals("'foo' is not recognized as a command", errorLine("starting\n'foo' is not recognized as a command\ndone"))
        assertEquals("exit 3", errorLine("one\r\nexit 3\r\n[m12 4100 chars; context 61%]\r\n(note: kept short)"))
        assertEquals("", errorLine("(output #3)\n(note: nothing)"))
        assertEquals("", errorLine(""))
    }

    @Test
    fun `a long reason is cut to 220 characters`() {
        val cut = errorLine("error: " + "x".repeat(400))
        assertEquals(220, cut.length)
        assertTrue(cut.endsWith("…"))
    }

    @Test
    fun `a folded group names each failed step, four at most`() {
        val ok = RenderItem.ToolStep("cmd", "", "fine", false)
        val bad = RenderItem.ToolStep("read_file", "", "error: gone", true)
        assertEquals(listOf("read_file: gone"), failedLines(listOf(ok, bad)))
        assertEquals(listOf("gone"), failedLines(listOf(bad.copy(name = ""))))
        assertEquals(listOf("read_file: gone", "read_file: gone", "and 2 more"), failedLines(List(4) { bad }, max = 2))
        assertEquals(emptyList<String>(), failedLines(listOf(ok)))
    }

    @Test
    fun `a saved failed step reaches the group with its reason`() {
        val items = renderWithPages(listOf(Msg("assistant", call("cmd", "command" to "dir x")), result("error: no such folder")), emptyList())
        val group = items.single() as RenderItem.ToolGroup
        assertEquals(listOf("cmd: no such folder"), failedLines(group.steps))
    }

    // ---- what the PC is doing now

    private fun now(facts: RunFacts = RunFacts(), thinking: String = "", stream: String = "", last: String? = "user") =
        runNow(facts, thinking, stream, last)

    @Test
    fun `sending and stopping come first`() {
        assertEquals("Sending to the PC", now(RunFacts(sending = true), stream = "old words").label)
        assertEquals("Stopping", now(RunFacts(stopping = true), stream = "words").label)
    }

    @Test
    fun `with no words yet the engine says how far it has read`() {
        val reading = RunFacts(phase = ReplyPhase.WRITING, engine = EngineNow(true, 68_389, 83_906, 0))
        assertEquals(RunNow("Reading your message", "81%"), now(reading))
        assertEquals("Reading tool output", now(reading, last = "tool").label)
        assertEquals(RunNow("Reading your message", "50%, 1 in line"),
            now(RunFacts(engine = EngineNow(true, 750, 1_500, 1))))
        assertEquals(RunNow("Thinking", "2 in line"), now(RunFacts(engine = EngineNow(true, 900, 900, 2))))
        // a request has begun and the engine has not reported it yet
        assertEquals("Reading your message", now(RunFacts(phase = ReplyPhase.WRITING)).label)
    }

    @Test
    fun `between steps it is waiting for the PC, or on it`() {
        assertEquals("Waiting for the PC", now(RunFacts(engine = EngineNow(false, 0, 0, 0))).label)
        assertEquals("Running a tool or saving", now(last = "tool").label)
    }

    @Test
    fun `the words say whether it is thinking, writing or preparing a call`() {
        val writing = RunFacts(phase = ReplyPhase.WRITING)
        assertEquals("Thinking", now(writing, thinking = "hm").label)
        assertEquals("Writing the reply", now(writing, thinking = "hm", stream = "Here is").label)
        assertEquals("Preparing a tool call", now(writing, stream = "<tool_call>").label)
        assertEquals("Preparing a tool call: cmd", now(writing, stream = "Let me look.\n<tool_call>\n<function=cmd>\n<parameter=command>\ndir").label)
        assertEquals("Preparing a tool call: cmd", now(writing, stream = call("cmd", "command" to "dir")).label)
        // joined mid-way: no start was seen
        assertEquals("Writing the reply", now(stream = "words", last = "tool").label)
    }

    @Test
    fun `a reply that ended with a call means the PC is running it`() {
        val done = RunFacts(phase = ReplyPhase.DONE)
        assertEquals(RunNow("Running a command: Run the tests"),
            now(done, stream = call("cmd", "command" to "gradlew test", "description" to "Run the tests")))
        assertEquals(RunNow("Reading: ui.rs", "+1 more"),
            now(done, stream = call("read_file", "path" to "J:\\a\\ui.rs") + "\n" + call("cmd", "command" to "dir")))
        assertEquals("Saving the reply", now(done, stream = "All done.").label)
        assertEquals("Saving the reply", now(done, stream = call("finish", "done" to "a")).label)
        assertEquals("Saving the reply", now(done, thinking = "only thought").label)
        // the step was saved: the words are cleared
        assertEquals("Running a tool or saving", now(done, last = "tool").label)
    }

    @Test
    fun `tools are named with what they act on`() {
        fun said(name: String, vararg p: Pair<String, String>) = toolDoing(findToolCallSpans(call(name, *p)).single())
        assertEquals("Running a command: git status", said("cmd", "command" to "git   status"))
        assertEquals("Editing: Screens.kt", said("replace_lines", "path" to "app/src/Screens.kt"))
        assertEquals("Reading: notes.md", said("extract", "path" to "notes.md"))
        assertEquals("Searching: errorLine in ui.rs", said("grep", "pattern" to "errorLine", "path" to "src/ui.rs"))
        assertEquals("Searching the web: tailscale", said("web_search", "query" to "tailscale"))
        assertEquals("Fetching: https://example.com", said("web_fetch", "url" to "https://example.com"))
        assertEquals("Recalling: output #4", said("recall", "id" to "4"))
        assertEquals("Collapsing earlier messages: m2-m9", said("collapse", "start" to "2", "end" to "9"))
        assertEquals("Updating the notes", said("notes", "text" to "plan"))
        assertEquals("Using a tool: browser / open", said("mcp__browser__open"))
        assertTrue(said("cmd", "command" to "x".repeat(300)).length <= "Running a command: ".length + 110)
    }

    @Test
    fun `the step counts the calls since your message and the one being run`() {
        val msgs = listOf(
            Msg("assistant", call("cmd", "command" to "old")), Msg("user", "go"),
            Msg("assistant", call("cmd", "command" to "a") + "\n" + call("cmd", "command" to "b")), result("ok"), result("ok")
        )
        assertEquals(2, savedSteps(msgs))
        assertEquals(0, savedSteps(msgs + Msg("user", "next")))
        val stream = call("cmd", "command" to "c")
        assertEquals(3, stepNow(2, RunFacts(phase = ReplyPhase.DONE), stream))
        assertEquals(2, stepNow(2, RunFacts(phase = ReplyPhase.WRITING), stream))
        assertEquals(2, stepNow(2, RunFacts(phase = ReplyPhase.DONE), "words"))
    }

    @Test
    fun `the phase clock starts over only when the label changes, and an unseen run shows no run time`() {
        val a = nextRunLine(null, RunNow("Thinking"), 0, 1_000, 5_000)
        val b = nextRunLine(a, RunNow("Thinking", "1 in line"), 0, 1_000, 9_000)
        assertEquals(5_000L, b.since)
        assertEquals("1 in line · 0:07 · run 0:11", runMeta(b, 12_000))
        val c = nextRunLine(b, RunNow("Writing the reply"), 3, 0, 20_000)
        assertEquals(20_000L, c.since)
        assertEquals("step 3 · 0:00", runMeta(c, 19_500))
    }

    @Test
    fun `times read as the page writes them`() {
        assertEquals("0:00", clockText(-5))
        assertEquals("1:05", clockText(65_400))
        assertEquals("1:02:03", clockText(3_723_000))
    }

    // ---- the open question

    private val asked = call("finish", "done" to "a", "question" to "Ship it?", "options" to "Yes")

    @Test
    fun `a chat that ends with an asking card has an open question`() {
        val msgs = listOf(Msg("user", "go"), Msg("assistant", asked), result("Status recorded; waiting for the user's answer."))
        assertEquals(1, openQuestionAt(renderWithPages(msgs, emptyList())))
        // before the result is saved, and with a page divider after the card
        assertEquals(1, openQuestionAt(renderWithPages(msgs.take(2), emptyList())))
        assertEquals(1, openQuestionAt(renderWithPages(msgs, listOf(2))))
    }

    @Test
    fun `no open question once answered, refused or without a question`() {
        val card = listOf(Msg("assistant", asked), result("Status recorded."))
        assertNull(openQuestionAt(renderWithPages(card + Msg("user", "Yes"), emptyList())))
        assertNull(openQuestionAt(renderWithPages(listOf(Msg("assistant", asked), result("error: call finish alone")), emptyList())))
        assertNull(openQuestionAt(renderWithPages(listOf(Msg("assistant", call("finish", "done" to "a"))), emptyList())))
        assertNull(openQuestionAt(emptyList()))
    }

    @Test
    fun `a row counts as on screen when enough of it shows`() {
        assertTrue(rowShowing(top = 100, size = 300, viewStart = 0, viewEnd = 800, margin = 60))
        assertTrue(!rowShowing(top = 760, size = 300, viewStart = 0, viewEnd = 800, margin = 60))
        assertTrue(!rowShowing(top = -270, size = 300, viewStart = 0, viewEnd = 800, margin = 60))
        assertTrue(rowShowing(top = -500, size = 900, viewStart = 0, viewEnd = 800, margin = 60))
    }
}
