package com.shadowzero.remote

/**
 * What the chat screen says beside the messages, worked out without any Android call so it can be tested: why a tool step failed
 * (the page's errorLine, STATUS 253), what the PC is doing while it runs the chat (its activity bar, STATUS 252) and whether a closing
 * card's question is still open (STATUS 254).
 */

// ---- why a step failed, in one line (ui.rs errorLine)

private val WRAPPER = Regex("</?tool_response>", RegexOption.IGNORE_CASE)
private val NOT_THE_REASON = Regex("""^\(output #\d+\)$|^\(note:|^\[m\d+ """)
private val ERROR_FIRST = Regex("""^error\b""", RegexOption.IGNORE_CASE)
private val EXCEPTION_LINE = Regex("""^[\w.]*(Error|Exception|Exit|Interrupt)\b""")
private val CUT_SHORT = Regex("""timed out after|^Cancelled:""")
private val TROUBLE = Regex("""error|exception|fail|fatal|denied|cannot|can't|not found|not recognized""", RegexOption.IGNORE_CASE)
private val ERROR_LEAD = Regex("""^error:\s*""", RegexOption.IGNORE_CASE)

/** ShadowZero's own "error: ..." message, else from a command's output the exception, the line that names the trouble, or the last line;
 *  without the output number, the context tag and the page's notes added to results.  "" when the output says nothing. */
fun errorLine(out: String): String {
    val lines = out.replace(WRAPPER, "").split('\n').map { it.trim() }.filter { it.isNotEmpty() && !NOT_THE_REASON.containsMatchIn(it) }
    if (lines.isEmpty()) return ""
    var line = ""
    if (ERROR_FIRST.containsMatchIn(lines[0])) line = lines[0]
    else if (lines.any { it.startsWith("Traceback (most recent call last)") }) line = lines.lastOrNull { EXCEPTION_LINE.containsMatchIn(it) } ?: ""
    if (line.isEmpty()) line = lines.firstOrNull { CUT_SHORT.containsMatchIn(it) }
        ?: lines.firstOrNull { TROUBLE.containsMatchIn(it) } ?: lines.last()
    line = line.replaceFirst(ERROR_LEAD, "")
    return if (line.length > 220) line.take(219) + "…" else line
}

/** The failed steps of a folded group, one line each ("cmd: why"), at most [max] and then how many more there are. */
fun failedLines(steps: List<RenderItem.ToolStep>, max: Int = 4): List<String> {
    val failed = steps.filter { it.error }
    val shown = failed.take(max).map { s ->
        val why = errorLine(s.result ?: "")
        if (s.name.isEmpty()) why else "${s.name}: $why"
    }
    return if (failed.size > max) shown + "and ${failed.size - max} more" else shown
}

// ---- what the PC is doing now (ui.rs activitySet / activityTool / activityDraw)

/** Where the reply of the step in hand is, from the `live` events: none begun since the last saved step (or the phone joined mid-way),
 *  being written, or written to its end - the PC then runs its tool calls, and saves the step only after them. */
enum class ReplyPhase { BETWEEN, WRITING, DONE }

/** The `process` part of `/v1/telemetry`: the engine's, so while another window's request is being read the counts are that one's. */
data class EngineNow(val busy: Boolean, val done: Long, val total: Long, val queued: Int)

/** What the phone knows of a run besides the words themselves.  [startedAt] is 0 when the phone did not see the run begin. */
data class RunFacts(
    val sending: Boolean = false,
    val stopping: Boolean = false,
    val phase: ReplyPhase = ReplyPhase.BETWEEN,
    val engine: EngineNow? = null,
    val startedAt: Long = 0
)

data class RunNow(val label: String, val detail: String = "")

/** The words the page's activity bar uses for each kind of tool (ui.rs toolKind, ACTIVITY_VERBS). */
private fun doingWords(name: String): String = when (name) {
    "cmd" -> "Running a command"
    "read_file", "extract" -> "Reading"
    "edit_file", "replace_lines" -> "Editing"
    "write_file" -> "Writing"
    "grep", "glob", "search" -> "Searching"
    "web_search" -> "Searching the web"
    "web_fetch" -> "Fetching"
    "recall" -> "Recalling"
    "collapse" -> "Collapsing earlier messages"
    "notes", "project_memory" -> "Updating the notes"
    "note_write", "note_read", "note_search" -> "Using the notes vault"
    else -> "Using a tool"
}

fun clipLine(s: String, n: Int): String {
    val one = s.replace(Regex("""\s+"""), " ").trim()
    return if (one.length > n) one.take(n - 1) + "…" else one
}

private fun baseName(path: String): String =
    path.trimEnd('/', '\\').substringAfterLast('/').substringAfterLast('\\').ifEmpty { path }

/** What a call acts on (the targets of the page's toolStep), "" when there is nothing to name. */
private fun actsOn(name: String, a: Map<String, String>): String {
    fun first(vararg keys: String) = keys.firstNotNullOfOrNull { k -> a[k]?.takeIf { it.isNotBlank() } } ?: ""
    return when (name) {
        "cmd" -> clipLine(first("description", "command"), 110)
        "read_file", "extract", "edit_file", "replace_lines", "write_file" -> baseName(first("path", "file"))
        "grep" -> {
            val path = first("path")
            clipLine(first("pattern", "query"), 70) + if (path.isEmpty()) "" else " in " + baseName(path)
        }
        "glob" -> clipLine(first("pattern", "path"), 70)
        "search", "web_search" -> clipLine(first("query"), 70)
        "web_fetch" -> clipLine(first("url"), 90)
        "recall" -> clipLine(
            first("query").ifEmpty { a["message"]?.let { "message $it" } ?: a["id"]?.let { "output #$it" } ?: "" }, 70
        )
        "collapse" -> if (a["start"] != null && a["end"] != null) "m${a["start"]}-m${a["end"]}" else ""
        "notes", "project_memory" -> ""
        "note_write", "note_read" -> clipLine(first("path", "name", "title"), 80)
        "note_search" -> clipLine(first("query", "q"), 70)
        "mcp__media__generate_photo", "mcp__media__generate_video" -> clipLine(first("prompt"), 70)
        "mcp__media__upscale_media" -> baseName(first("media_path"))
        else -> clipLine(name.removePrefix("mcp__").replace("__", " / "), 60)
    }
}

/** "Running a command: Run the tests", "Reading: ui.rs". */
fun toolDoing(call: ParsedCall): String {
    val words = doingWords(call.name)
    val what = actsOn(call.name, call.params.toMap())
    return if (what.isEmpty()) words else "$words: $what"
}

/** The calls of a reply that the PC runs as tools (a `finish` only records the status). */
private fun toolsIn(reply: String): List<ParsedCall> = findToolCallSpans(reply).filter { it.name != "finish" }

/** What is happening, in the order the phone can be sure of it: its own send and stop, the words that are arriving (or the tool calls of a
 *  reply that has ended, which the PC is then running - which of several it cannot tell, so the first is named), and with no words the
 *  engine's state.  [lastRole] is the speaker of the last saved message. */
fun runNow(facts: RunFacts, thinking: String, stream: String, lastRole: String?): RunNow {
    if (facts.sending) return RunNow("Sending to the PC")
    if (facts.stopping) return RunNow("Stopping")
    if (stream.isNotEmpty() || thinking.isNotEmpty()) {
        if (facts.phase == ReplyPhase.DONE) {
            val calls = toolsIn(stream)
            if (calls.isEmpty()) return RunNow("Saving the reply")
            return RunNow(toolDoing(calls[0]), if (calls.size > 1) "+${calls.size - 1} more" else "")
        }
        if (stream.isEmpty()) return RunNow("Thinking")
        val calling = streamingCallName(stream).ifEmpty { findToolCallSpans(stream).lastOrNull()?.name ?: "" }
        return when {
            calling.isNotEmpty() -> RunNow("Preparing a tool call: $calling")
            // only the opening of a call so far: nothing of it is shown as words
            stream.isNotBlank() && stripToolCalls(stream).isEmpty() -> RunNow("Preparing a tool call")
            else -> RunNow("Writing the reply")
        }
    }
    val reading = if (lastRole == "tool") "Reading tool output" else "Reading your message"
    val engine = facts.engine
    val queue = if (engine != null && engine.queued > 0) "${engine.queued} in line" else ""
    return when {
        engine != null && engine.busy && engine.total > 0 && engine.done < engine.total -> {
            // the percentage alone: the line has little room on a phone
            val read = "${engine.done * 100 / engine.total}%"
            RunNow(reading, listOf(read, queue).filter { it.isNotEmpty() }.joinToString(", "))
        }
        engine != null && engine.busy -> RunNow("Thinking", queue)
        facts.phase == ReplyPhase.WRITING -> RunNow(reading, queue)
        lastRole == "tool" || lastRole == "assistant" -> RunNow("Running a tool or saving", queue)
        else -> RunNow("Waiting for the PC", queue)
    }
}

/** The tool calls made since your last message, as saved. */
fun savedSteps(msgs: List<Msg>): Int =
    msgs.takeLastWhile { it.role != "user" }.filter { it.role == "assistant" }.sumOf { toolsIn(it.content).size }

/** The step the run is at: the saved calls, and the one being run of a reply that is not saved yet. */
fun stepNow(saved: Int, facts: RunFacts, stream: String): Int =
    saved + if (facts.phase == ReplyPhase.DONE && toolsIn(stream).isNotEmpty()) 1 else 0

/** The line above the input box.  [since] is when its label began, [runStart] when the run did (0: not seen). */
data class RunLine(val label: String, val detail: String, val step: Int, val since: Long, val runStart: Long)

/** The next line after [prev]: the label's clock starts over only when the label changes. */
fun nextRunLine(prev: RunLine?, now: RunNow, step: Int, runStart: Long, at: Long): RunLine =
    RunLine(now.label, now.detail, step, if (prev != null && prev.label == now.label) prev.since else at, runStart)

/** m:ss, or h:mm:ss (ui.rs clockText). */
fun clockText(ms: Long): String {
    val t = maxOf(0L, ms / 1000)
    val h = t / 3600
    val m = t / 60 % 60
    val s = (t % 60).toString().padStart(2, '0')
    return if (h > 0) "$h:${m.toString().padStart(2, '0')}:$s" else "$m:$s"
}

/** The right side of the line: the detail, the step, the time in this phase and the run's time. */
fun runMeta(line: RunLine, at: Long): String = listOf(
    line.detail,
    if (line.step > 0) "step ${line.step}" else "",
    clockText(at - line.since),
    if (line.runStart > 0) "run ${clockText(at - line.runStart)}" else ""
).filter { it.isNotEmpty() }.joinToString(" · ")

// ---- the closing card's open question (ui.rs openQuestionOf, drawPinned)

/** One pinned question: in which opening of a chat, where in it, and what it asks. */
data class AskKey(val epoch: Int, val at: Int, val card: RenderItem.Finish)

/** Where in the drawn chat the question still waiting for an answer is: the closing card the chat ends with (a page divider may follow
 *  it), when it asks something.  Null once anything else comes after it. */
fun openQuestionAt(items: List<RenderItem>): Int? {
    val at = items.indexOfLast { it !is RenderItem.PageBreak }
    val card = items.getOrNull(at) as? RenderItem.Finish ?: return null
    return if (card.question.isEmpty()) null else at
}

/** Is at least [margin] pixels of a list row on screen: [top] and [size] of the row, [viewStart] and [viewEnd] of the list. */
fun rowShowing(top: Int, size: Int, viewStart: Int, viewEnd: Int, margin: Int): Boolean =
    top < viewEnd - margin && top + size > viewStart + margin
