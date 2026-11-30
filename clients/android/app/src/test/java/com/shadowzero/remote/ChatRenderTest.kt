package com.shadowzero.remote

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The same shapes the desktop page's parser is tested for (tools/test_ui_logic.js): a tool
 * message without its wrapper, a genuine call block, and prose that only talks about the tags.
 * The samples are the real ones: a tool message as the server stores it, and a call block as the
 * model writes it.
 */
class ChatRenderTest {

    private val storedTool = "<tool_response>\nerror: no output #39 in this session's log " +
        "(it holds the outputs since the server started)\n</tool_response>"

    private val appTool = "tool_response\n" + "1| package com.shadowzero.remote\n" + "\n</tool_response>"

    @Test
    fun toolMessagesLoseTheirWrapper() {
        assertEquals(
            "error: no output #39 in this session's log (it holds the outputs since the server started)",
            unwrapToolResponse(storedTool)
        )
        assertEquals("1| package com.shadowzero.remote", unwrapToolResponse(appTool))
        // the "(output #12)" lead the page removes too
        assertEquals("cargo test: 92 pass", unwrapToolResponse("<tool_response>\n(output #12) cargo test: 92 pass\n</tool_response>"))
        // a tool message with nothing wrapped in it is not shown at all
        assertTrue(renderMessage(Msg("tool", "<tool_response>\n\n</tool_response>")).isEmpty())
    }

    @Test
    fun failedAndDeniedResultsAreMarked() {
        val err = renderMessage(Msg("tool", storedTool))[0] as RenderItem.ToolResult
        assertTrue(err.error)
        val denied = renderMessage(
            Msg("tool", "tool_response\nuser denied this tool; it did not run.\n</tool_response>")
        )[0] as RenderItem.ToolResult
        assertTrue(denied.error)
        val ok = renderMessage(Msg("tool", appTool))[0] as RenderItem.ToolResult
        assertFalse(ok.error)
    }

    private val realCall = "Let me read that.\n" +
        "<tool_call>\n<function=read_file>\n<parameter=path>clients/android/Screens.kt</parameter>\n" +
        "<parameter=start>240</parameter>\n</function>\n</tool_call>\n" +
        "and then I checked the rest."

    @Test
    fun aRealCallBlockBecomesACallLineAndItsProseStays() {
        val items = renderMessage(Msg("assistant", realCall))
        assertEquals(2, items.size)
        val prose = items[0] as RenderItem.Text
        assertEquals("ShadowZero", prose.who)
        // the prose keeps the blank line where the call block was, exactly as the page's stripToolCalls leaves it
        assertEquals("Let me read that.\n\nand then I checked the rest.", prose.text)
        val call = items[1] as RenderItem.ToolCall
        assertEquals("read_file", call.name)
        assertEquals("path=\"clients/android/Screens.kt\", start=\"240\"", call.args)
    }

    @Test
    fun severalCallsInOneTurnAreShownInOrder() {
        val two = realCall + "\n<tool_call>\n<function=cmd>\n<parameter=command>git status</parameter>\n</function>\n</tool_call>"
        val items = renderMessage(Msg("assistant", two))
        assertEquals(3, items.size)
        assertEquals("cmd", (items[2] as RenderItem.ToolCall).name)
        assertEquals("command=\"git status\"", (items[2] as RenderItem.ToolCall).args)
    }

    @Test
    fun proseThatTalksAboutTheTagsKeepsItsText() {
        val said = "Emit the <tool_call> tag again using <function=name>, or call finish."
        assertEquals(said, stripToolCalls(said))
        assertTrue(findToolCallSpans(said).isEmpty())
        assertEquals(listOf<RenderItem>(RenderItem.Text("ShadowZero", said)), renderMessage(Msg("assistant", said)))
        // a call block that ends without its parameters closed is the model still writing it,
        // and the name it has reached is what the live bubble shows
        val half = "Now: <tool_call>\n<function=cmd>\n<parameter=command>Run the unit tests"
        assertEquals("cmd", streamingCallName(half))
        assertEquals("Now:", stripToolCalls(half))
        // a tag with nothing after it (a turn that stopped mid-call) is dropped from the text
        assertEquals("I will do it now.", stripToolCalls("I will do it now.\n<tool_call>"))
        assertEquals("", streamingCallName("I will do it now.\n<tool_call>"))
        // nothing is being called in an ordinary reply
        assertEquals("", streamingCallName("An ordinary reply that mentions <tool_call>."))
    }

    @Test
    fun longArgumentsAreKeptShort() {
        val long = "<tool_call>\n<function=write_file>\n<parameter=content>" + "x".repeat(300) +
            "</parameter>\n</function>\n</tool_call>"
        val call = renderMessage(Msg("assistant", long))[0] as RenderItem.ToolCall
        assertEquals("write_file", call.name)
        assertTrue(call.args, call.args.length < 100 && call.args.endsWith("…\""))
    }

    @Test
    fun otherRolesArePlainBubbles() {
        assertEquals(listOf<RenderItem>(RenderItem.Text("You", "hi")), renderMessage(Msg("user", "hi")))
        assertTrue(renderMessage(Msg("user", "  ")).isEmpty())
    }

    @Test
    fun inlineCodeBoldAndItalicBecomeSpans() {
        val spans = inlineSpans("use `git status`, it is **fast** and *nice*")
        assertEquals("use ", spans[0].text); assertFalse(spans[0].code)
        assertEquals("git status", spans[1].text); assertTrue(spans[1].code)
        assertEquals(", it is ", spans[2].text)
        assertEquals("fast", spans[3].text); assertTrue(spans[3].bold); assertFalse(spans[3].italic)
        assertEquals(" and ", spans[4].text)
        assertEquals("nice", spans[5].text); assertTrue(spans[5].italic); assertFalse(spans[5].bold)
    }

    @Test
    fun mathsAsterisksAreNotItalic() {
        // 2*3*4 and a*b*c stay plain - the page guards the same way (ui.rs:2540)
        assertEquals(listOf(Span("2*3*4")), inlineSpans("2*3*4"))
        assertEquals(listOf(Span("a*b*c")), inlineSpans("a*b*c"))
        // a real *emphasis* at a word boundary still italicises
        assertEquals(listOf(Span("real "), Span("emphasis", italic = true)), inlineSpans("real *emphasis*"))
    }

    @Test
    fun boldAroundInlineCodeIsBoldCodeAndALoneMarkerStays() {
        // the model writes **`delta-net.cu`**; the phone showed the stars (STATUS 200)
        assertEquals(
            listOf(Span("with a "), Span("delta-net.cu", bold = true, code = true), Span(" kernel")),
            inlineSpans("with a **`delta-net.cu`** kernel")
        )
        assertEquals(
            listOf(Span("see "), Span("the ", bold = true), Span("x", bold = true, code = true), Span(" file", bold = true)),
            inlineSpans("see **the `x` file**")
        )
        assertEquals(listOf(Span("a ** b")), inlineSpans("a ** b"))
        assertEquals(listOf(Span("x", bold = true), Span(" and ** y")), inlineSpans("**x** and ** y"))
    }

    @Test
    fun inlineCodeKeepsAsterisksLiteral() {
        val spans = inlineSpans("do `rm -rf **` now")
        assertEquals("rm -rf **", spans[1].text); assertTrue(spans[1].code); assertFalse(spans[1].bold)
    }

    @Test
    fun markdownBlocksAreParsed() {
        val md = "# Title\n\nSome **bold** text\n\n- first\n- second\n\n1. one\n2. two\n\n```\ncode here\n```"
        val blocks = parseMarkdown(md)
        assertEquals(MdBlock.Heading(1, inlineSpans("Title")), blocks[0])
        val para = blocks[1] as MdBlock.Para
        assertEquals("Some ", para.spans[0].text); assertTrue(para.spans[1].bold)
        assertEquals(MdBlock.Bullet(inlineSpans("first")), blocks[2])
        assertEquals(MdBlock.Bullet(inlineSpans("second")), blocks[3])
        assertEquals(MdBlock.Numbered(1, inlineSpans("one")), blocks[4])
        assertEquals(MdBlock.Numbered(2, inlineSpans("two")), blocks[5])
        assertEquals(MdBlock.Code("code here"), blocks[6])
    }

    @Test
    fun codeFenceKeepsItsTextLiteral() {
        val md = "before\n\n```\n**not bold** and # not a heading\n```"
        val blocks = parseMarkdown(md)
        assertEquals(2, blocks.size)
        assertEquals(MdBlock.Code("**not bold** and # not a heading"), blocks[1])
    }

    @Test
    fun fencedCodeWithALanguageDropsTheLabel() {
        val blocks = parseMarkdown("```kotlin\nval x = 1\n```")
        assertEquals(MdBlock.Code("val x = 1"), blocks[0])
    }

    @Test
    fun aRunOfStepsFoldsIntoOneGroup() {
        val items = listOf(
            RenderItem.Text("ShadowZero", "hi"),
            RenderItem.ToolCall("cmd", "command=\"git status\""),
            RenderItem.ToolResult("clean", false),
            RenderItem.ToolCall("read_file", "path=\"a\""),
            RenderItem.ToolResult("1| x", false)
        )
        val g = groupToolSteps(items)
        assertEquals(2, g.size) // the prose stays, the four steps become one block
        val grp = g[1] as RenderItem.ToolGroup
        assertEquals("Ran 1 command, read 1 file", grp.header)
        assertEquals(2, grp.steps.size)
        assertEquals("cmd", grp.steps[0].name); assertEquals("clean", grp.steps[0].result)
        assertEquals("read_file", grp.steps[1].name); assertEquals("1| x", grp.steps[1].result)
    }

    @Test
    fun aLoneStepIsNotFolded() {
        val lone = listOf<RenderItem>(RenderItem.ToolCall("cmd", "x"))
        assertEquals(lone, groupToolSteps(lone))
        val loneResult = listOf<RenderItem>(RenderItem.ToolResult("out", false))
        assertEquals(loneResult, groupToolSteps(loneResult))
    }

    @Test
    fun proseSplitsTwoRunsIntoTwoGroups() {
        val items = listOf(
            RenderItem.ToolCall("cmd", "a"), RenderItem.ToolResult("ok", false),
            RenderItem.Text("ShadowZero", "mid"),
            RenderItem.ToolCall("cmd", "b"), RenderItem.ToolResult("ok", false)
        )
        val g = groupToolSteps(items)
        assertEquals(3, g.size)
        assertTrue(g[0] is RenderItem.ToolGroup)
        assertTrue(g[1] is RenderItem.Text)
        assertTrue(g[2] is RenderItem.ToolGroup)
    }

    @Test
    fun groupHeaderCountsFailuresAndRunning() {
        val failed = listOf(
            RenderItem.ToolStep("cmd", "a", "ok", false),
            RenderItem.ToolStep("cmd", "b", "err", true)
        )
        assertEquals("Ran 2 commands · 1 failed", toolGroupText(failed, 1, false))
        val running = listOf(RenderItem.ToolStep("read_file", "p", null, false))
        assertEquals("Read 1 file…", toolGroupText(running, 0, true))
        val web = listOf(RenderItem.ToolStep("web_search", "q", "r", false))
        assertEquals("Searched the web", toolGroupText(web, 0, false))
        val two = listOf(
            RenderItem.ToolStep("web_search", "q", "r", false),
            RenderItem.ToolStep("web_search", "q", "r", false)
        )
        assertEquals("Searched the web 2 times", toolGroupText(two, 0, false))
    }

    @Test
    fun aCallWithoutItsResultIsAStepStillRunning() {
        val items = listOf<RenderItem>(
            RenderItem.ToolCall("cmd", "a"),
            RenderItem.ToolCall("cmd", "b") // a second call, no result yet
        )
        val grp = groupToolSteps(items)[0] as RenderItem.ToolGroup
        assertEquals(2, grp.steps.size)
        assertEquals(null, grp.steps[1].result)
        assertTrue(grp.header.endsWith("…"))
    }

    // A tool_call the model mis-emitted: parameters but no <function= name.  The page nudges the
    // model to re-emit it; the phone draws it as a call with an unknown name and strips the markup.
    private val misEmitted = "Let me run it\n\n<tool_call>\n<parameter=cmd>\ndir\n</parameter>\n</tool_call>"

    @Test
    fun aCallWithoutAFunctionIsFoundAsUnknownWithItsParameters() {
        val spans = findUnknownCallSpans(misEmitted)
        assertEquals(1, spans.size)
        assertEquals("", spans[0].name)
        assertEquals(listOf("cmd" to "dir"), spans[0].params)
    }

    @Test
    fun aMisEmittedCallIsStrippedFromTheProse() {
        assertEquals("Let me run it", stripToolCalls(misEmitted))
    }

    @Test
    fun aMisEmittedCallRendersAsAnUnknownToolCallNotRawMarkup() {
        val items = renderMessage(Msg("assistant", misEmitted))
        assertEquals(2, items.size)
        assertEquals("Let me run it", (items[0] as RenderItem.Text).text)
        val call = items[1] as RenderItem.ToolCall
        assertEquals("unknown tool", call.name)
        assertTrue(call.args.contains("cmd") && call.args.contains("dir"))
        // the raw tag must never reach the bubble
        assertTrue(items.none { it is RenderItem.Text && it.text.contains("tool_call") })
    }

    @Test
    fun aProseMentionOfTheTagIsNotTreatedAsACall() {
        val said = "I will use the <tool_call> tag and <parameter=x> stays as text"
        assertTrue(findUnknownCallSpans(said).isEmpty())
        assertEquals(said, stripToolCalls(said))
    }

    @Test
    fun anUnclosedMisEmittedCallIsDroppedWhileStreaming() {
        val streaming = "Running now\n<tool_call>\n<parameter=cmd>\ndir\n</parameter>"
        assertEquals("Running now", stripToolCalls(streaming))
    }

    @Test
    fun anUnknownCallGroupsLikeAnyOtherStep() {
        val items = listOf<RenderItem>(
            RenderItem.ToolCall("unknown tool", "cmd=\"dir\""),
            RenderItem.ToolResult("a file", false)
        )
        val grp = groupToolSteps(items)[0] as RenderItem.ToolGroup
        assertEquals(1, grp.steps.size)
        assertEquals("unknown tool", grp.steps[0].name)
        assertEquals("Used 1 tool", grp.header)
    }

    // the real crasher (logcat 11-22 06:51, IndexOutOfBoundsException start 2338 end 112): a
    // genuine call whose content quotes the tool_call tag.  The quote used to be read as a
    // mis-emitted call reaching all the way to the block's close tag, so the unknown span
    // covered the genuine one and stripToolCalls appended with a start behind the cursor.
    @Test
    fun aCallWhoseContentQuotesTheTagIsNotSeenAsASecondCall() {
        val quoted = "<tool_call>\n<function=write_file>\n<parameter=content>\n" +
            "Write-Output \"the <tool_call> tag\"\n" +
            "</parameter>\n<parameter=path>\nscan.ps1\n</parameter>\n</function>\n</tool_call>"
        assertTrue(findUnknownCallSpans(quoted).isEmpty())
        assertEquals(1, findToolCallSpans(quoted).size)
        // the whole message is one call, so no prose is left, and nothing raw is shown
        val items = renderMessage(Msg("assistant", quoted))
        assertEquals(1, items.size)
        assertTrue(items[0] is RenderItem.ToolCall)
        assertEquals("write_file", (items[0] as RenderItem.ToolCall).name)
        assertTrue(items.none { it is RenderItem.Text && it.text.contains("tool_call") })
    }

    // two calls sharing one close tag: the mis-emitted one swallows the whole text, the
    // genuine span behind it must not make stripToolCalls append backwards
    @Test
    fun overlappingSpansAreSkippedInsteadOfThrowing() {
        val overlap = "<tool_call>\n<parameter=cmd>\ndir\n</parameter>\n" +
            "<tool_call>\n<function=cmd>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        assertEquals("", stripToolCalls(overlap))
        val items = renderMessage(Msg("assistant", overlap))
        assertTrue(items.none { it is RenderItem.Text && it.text.contains("tool_call") })
    }

    // ---- the thinking block (the page's think block, ui.rs:3524) ----

    @Test
    fun thinkingComesBeforeTheAnswerOfItsTurn() {
        val m = Msg("assistant", "The answer.", "", "I looked at the file first.", 3.2)
        val items = renderMessage(m)
        assertEquals(RenderItem.Thinking("I looked at the file first.", 3.2), items[0])
        assertEquals(RenderItem.Text("ShadowZero", "The answer."), items[1])
    }

    @Test
    fun aTurnThatOnlyThoughtStillShowsItsBlock() {
        val items = renderMessage(Msg("assistant", "", "", "Just thinking, no answer yet.", 0.0))
        assertEquals(listOf<RenderItem>(RenderItem.Thinking("Just thinking, no answer yet.", 0.0)), items)
    }

    @Test
    fun thinkingIsNeverFoldedIntoAToolGroup() {
        // the block sits above the steps it belongs to; groupToolSteps must not swallow it
        val items = renderMessage(
            Msg("assistant", "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", "",
                "Let me read that file.", 1.5)
        ) + listOf(RenderItem.ToolResult("the file", false))
        val grouped = groupToolSteps(items)
        assertEquals(RenderItem.Thinking("Let me read that file.", 1.5), grouped[0])
        val g = grouped[1] as RenderItem.ToolGroup
        // one step: the call paired with the result that followed it
        assertEquals(1, g.steps.size)
        val s = g.steps[0]
        assertEquals("read_file", s.name)
        assertEquals("the file", s.result)
    }

    @Test
    fun aTurnWithoutThinkingHasNoBlock() {
        assertTrue(renderMessage(Msg("assistant", "Plain reply.")).none { it is RenderItem.Thinking })
        assertTrue(renderMessage(Msg("user", "hi", "", "the user does not think")).none { it is RenderItem.Thinking })
    }

    // ---- what a long-press copies (the page's copy button, ui.rs:1890) ----

    @Test
    fun aToolCallCopiesItsNameAndArguments() {
        assertEquals("Called read_file\na.txt", callText("read_file", "a.txt"))
        assertEquals("Called ping", callText("ping", "   "))
    }

    @Test
    fun aToolRunCopiesEverythingItShowsWhenOpened() {
        val g = toolGroupText(
            "Ran 2 commands",
            listOf(
                RenderItem.ToolStep("cmd", "dir", "(output #12) 9 files", false),
                RenderItem.ToolStep("", "raw text", null, true)
            )
        )
        assertEquals(
            "Ran 2 commands\n\nCalled cmd\ndir\n(output #12) 9 files\n\ntool result (running)\nraw text",
            g
        )
    }

    // ---- following the newest answer (Screens.ChatScreen decides with this) ----

    @Test
    fun theChatFollowsOnlyWhileTheBottomOfTheNewestRowIsShown() {
        // an empty chat counts as being at the bottom, so the first message still pulls the view down
        assertTrue(atBottomOf(totalItems = 0, lastVisibleIndex = -1, lastBottom = 0, viewportHeight = 1000))
        // the newest row ends inside the visible area: keep following as a reply streams
        assertTrue(atBottomOf(totalItems = 5, lastVisibleIndex = 4, lastBottom = 1000, viewportHeight = 1000))
        assertTrue(atBottomOf(totalItems = 5, lastVisibleIndex = 4, lastBottom = 900, viewportHeight = 1000))
        // a row whose last line is just clipped past the viewport still counts (within the slack)
        assertTrue(atBottomOf(totalItems = 5, lastVisibleIndex = 4, lastBottom = 1020, viewportHeight = 1000))
        // a long reply taller than the screen: its bottom reaches below the viewport until the user
        // scrolls to its end - reading the middle of it is not the bottom, so the app stops following
        assertFalse(atBottomOf(totalItems = 1, lastVisibleIndex = 0, lastBottom = 2600, viewportHeight = 1000))
        // scrolled to the very end of that same long reply: follow again
        assertTrue(atBottomOf(totalItems = 1, lastVisibleIndex = 0, lastBottom = 1000, viewportHeight = 1000))
        // scrolled up so the newest row is off screen entirely: stop following
        assertFalse(atBottomOf(totalItems = 12, lastVisibleIndex = 3, lastBottom = 1000, viewportHeight = 1000))
        // returning to the bottom picks the follow-up back up
        assertTrue(atBottomOf(totalItems = 12, lastVisibleIndex = 11, lastBottom = 1000, viewportHeight = 1000))
        // nothing on screen at all with rows still there (mid fling): not at the bottom
        assertFalse(atBottomOf(totalItems = 12, lastVisibleIndex = -1, lastBottom = 0, viewportHeight = 1000))
    }
}
