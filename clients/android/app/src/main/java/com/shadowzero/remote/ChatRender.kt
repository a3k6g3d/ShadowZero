package com.shadowzero.remote

import kotlinx.serialization.json.*

/**
 * How a message is drawn.  The desktop page does the same thing (ui.rs: unwrapToolResponse,
 * findToolCallSpans/parseToolCallsFromText, stripToolCalls): a tool message is a result card
 * without its wire wrapper, an assistant turn that called tools shows its prose plus a line per
 * call, and a prose mention of `tool_call` inside a normal reply is never mistaken for a call.
 *
 * The tags are plain on the wire (checked against the bytes of a saved session, of ui.rs's own
 * parser and of this app's TOOL_CLOSE), so plain is what is accepted here.
 */
sealed class RenderItem {
    /** [images]: the pictures sent with the message, as data URLs. */
    data class Text(val who: String, val text: String, val images: List<String> = emptyList()) : RenderItem()
    data class ToolCall(val name: String, val args: String) : RenderItem()
    data class ToolResult(val text: String, val error: Boolean) : RenderItem()

    /** What the model thought before answering, as its own collapsible block (the page's think
     *  block, ui.rs:3524): "Thought for 3.2s" once done, tap to read the reasoning.  For how long
     *  the thinking ran (0 when it came from a saved session that did not store the time). */
    data class Thinking(val text: String, val forSecs: Double) : RenderItem()

    /** One call with the result that followed it (null while the call is still running). */
    data class ToolStep(val name: String, val args: String, val result: String?, val error: Boolean)

    /** Several calls and their results together, the way the page folds a run of steps into one
     *  expandable group ("Ran 2 commands, read 3 files", ui.rs:2798). */
    data class ToolGroup(val steps: List<ToolStep>, val header: String, val failed: Int) : RenderItem()

    /** Where a new context page of the chat began (STATUS 207): the messages before it are summed up
     *  for the model by a snapshot; the page draws the same divider. */
    data class PageBreak(val at: Int) : RenderItem()

    /** The closing status of an agent task (the `finish` call), drawn as a card with its answer buttons like the page's (Finish.kt). */
    data class Finish(val done: List<String>, val pending: List<String>, val question: String, val options: List<String>) : RenderItem()
}

/** Where each context page of a saved chat began: the snapshot's `pages` (the page saves them,
 *  ui.rs `validSnapshot`), or its `upto` alone for a snapshot saved before pages were kept; only
 *  positions inside the chat. */
fun pagesOf(session: JsonObject?, n: Int): List<Int> {
    val snap = session?.get("snapshot") as? JsonObject ?: return emptyList()
    val pages = (snap["pages"] as? JsonArray)?.mapNotNull { it.jsonPrimitive.intOrNull }
        ?: listOfNotNull(snap["upto"]?.jsonPrimitive?.intOrNull)
    return pages.filter { it in 1 until n }.distinct().sorted()
}

/** The chat as drawn: each message's items, a divider before the message where a page began, and
 *  runs of tool steps folded into groups (a divider ends a group, so it is never hidden in one). */
fun renderWithPages(msgs: List<Msg>, pages: List<Int>): List<RenderItem> {
    val at = pages.toSet()
    var statusResult = -1 // the result message of a finish drawn as its card: not a step of its own
    return groupToolSteps(msgs.flatMapIndexed { i, m ->
        val next = msgs.getOrNull(i + 1)
        val finish = finishTurn(m, next)
        if (finish != null && next?.role == "tool") statusResult = i + 1
        val items = finish ?: if (i == statusResult) emptyList() else renderMessage(m)
        if (i in at) listOf(RenderItem.PageBreak(i)) + items else items
    })
}

private const val OPEN_RESP = "tool_response>"
private const val OPEN_RESP_BARE = "tool_response\n"
private const val CLOSE_RESP = "</tool_response>"

/** The inside of a tool message, as the page shows it: without the wrapper and the "(output #12)" lead. */
fun unwrapToolResponse(raw: String): String {
    var t = raw.trim()
    t = when {
        t.startsWith("<$OPEN_RESP") -> t.substring(1 + OPEN_RESP.length)
        t.startsWith(OPEN_RESP_BARE) -> t.substring(OPEN_RESP_BARE.length)
        else -> t
    }
    if (t.endsWith(CLOSE_RESP)) t = t.substring(0, t.length - CLOSE_RESP.length)
    return t.trim().replace(Regex("""^\(output #\d+\)\s*"""), "").trim()
}

fun toolResultIsError(body: String): Boolean =
    body.startsWith("error:") || body.contains("user denied this tool")

private val ARGS_JSON = Json

/** The call block as the desktop page writes it into the saved assistant turn (ui.rs:3739-3745):
 *  the arguments JSON becomes one parameter tag per entry (a non-string value re-serialised),
 *  arguments that will not parse kept whole under `_raw`, and something that parses to a
 *  non-object under `value`; no arguments means no parameter tags.  The phone saves its turns in
 *  this shape so the PC page can draw a chat made on the phone with the parser it uses for its own. */
fun toolCallXml(name: String, argsJson: String): String {
    val s = argsJson.trim()
    val params = if (s.isEmpty()) "" else try {
        val parsed = ARGS_JSON.parseToJsonElement(s)
        if (parsed is JsonObject)
            parsed.entries.joinToString("\n") { (key, value) ->
                // a string value loses its quotes (the page's typeof check, ui.rs:3741), anything
                // else is re-serialised compact (its JSON.stringify) - not the text as parsed, so
                // arguments the model streamed pretty-printed still store the page's way
                val shown = if (value is JsonPrimitive && value.isString) value.content
                            else ARGS_JSON.encodeToString(JsonElement.serializer(), value)
                "<parameter=$key>\n$shown\n</parameter>"
            }
        // a value that is a string loses its quotes (the page's typeof check, ui.rs:3741),
        // anything else is re-serialised as compact JSON (its JSON.stringify)
        else if (parsed is JsonPrimitive && parsed.isString) "<parameter=value>\n${parsed.content}\n</parameter>"
        else "<parameter=value>\n${ARGS_JSON.encodeToString(JsonElement.serializer(), parsed)}\n</parameter>"
    } catch (e: Exception) {
        "<parameter=_raw>\n$s\n</parameter>"
    }
    return "<tool_call>\n<function=$name>\n" + (if (params.isNotEmpty()) "$params\n" else "") +
        "</function>\n</tool_call>"
}

/** An assistant turn that called tools, stored the page's way (its historyRawContent,
 *  ui.rs:3748-3750): the reply's text with the call blocks appended after it, and only when the
 *  text carries no call block of its own (the model already wrote them inline). */
fun withCallXml(content: String, calls: List<Pair<String, String>>): String {
    if (calls.isEmpty() || findToolCallSpans(content).isNotEmpty()) return content
    val xml = calls.joinToString("\n") { (name, args) -> toolCallXml(name, args) }
    return (if (content.isEmpty()) "" else "$content\n") + xml
}

/** A saved message's text, the page's way (its `messageText`, ui.rs:4334): a plain string stays
 *  one, and a message stored as parts (a chat made on the PC with a picture in it) reads as its
 *  text parts joined.  The phone cannot draw the pictures yet, but it reads such a chat instead
 *  of failing on it - which is what made the two windows disagree about the same conversation. */
fun contentText(content: JsonElement?): String = when (content) {
    null -> ""
    is JsonPrimitive -> content.contentOrNull ?: ""
    is JsonArray -> content.mapNotNull { p ->
        val o = p as? JsonObject
        if (o?.get("type")?.jsonPrimitive?.contentOrNull == "text") o["text"]?.jsonPrimitive?.contentOrNull else null
    }.joinToString(" ")
    else -> ""
}

private const val OPEN_CALL = "tool_call>"
private const val CLOSE_CALL = "</tool_call>"
private const val FN_OPEN = "<function="
private const val FN_CLOSE = "</function>"
private const val P_OPEN = "<parameter="
private const val P_CLOSE = "</parameter>"

private fun skipWs(s: String, from: Int): Int {
    var i = from
    while (i < s.length && s[i].isWhitespace()) i++
    return i
}

/** Where `<tool_call>` occurs (with its bracket), and how long that tag is, or (-1, 0). */
private fun findOpenCall(s: String, from: Int): Pair<Int, Int> {
    val at = s.indexOf(OPEN_CALL, from)
    return if (at == -1) -1 to 0 else (at - 1) to (OPEN_CALL.length + 1)
}

private fun findCloseCall(s: String, from: Int): Pair<Int, Int> {
    val at = s.indexOf(CLOSE_CALL, from)
    return if (at == -1) -1 to 0 else at to CLOSE_CALL.length
}

class ParsedCall(val name: String, val params: List<Pair<String, String>>, val start: Int, val end: Int)

/** Genuine `<tool_call><function=name>…</function></tool_call>` spans (the page's findToolCallSpans):
 *  a tag with nothing but whitespace, or prose, after it is not a call, so a reply that *talks
 *  about* the tag keeps its text.  A body whose last parameter is not closed is the model still
 *  writing the call (the page takes such a span as a fallback too). */
fun findToolCallSpans(text: String): List<ParsedCall> {
    val s = text
    val out = ArrayList<ParsedCall>()
    var pos = 0
    while (pos < s.length) {
        val (openIdx, openLen) = findOpenCall(s, pos)
        if (openIdx == -1) break
        val i = skipWs(s, openIdx + openLen)
        if (!s.startsWith(FN_OPEN, i)) { pos = openIdx + openLen; continue }
        val nameStart = i + FN_OPEN.length
        val gt = s.indexOf('>', nameStart)
        if (gt == -1) break
        val fn = s.substring(nameStart, gt).trim()
        if (fn.isEmpty() || fn.contains('<') || fn.any { it.isWhitespace() }) { pos = openIdx + openLen; continue }
        val bodyStart = gt + 1
        var search = bodyStart
        var matched: ParsedCall? = null
        var fallback: ParsedCall? = null
        while (search < s.length) {
            val ef = s.indexOf(FN_CLOSE, search)
            if (ef == -1) break
            val j = skipWs(s, ef + FN_CLOSE.length)
            val (cj, closeLen) = findCloseCall(s, j)
            if (cj != -1 && cj == j) {
                val endIdx = cj + closeLen
                val before = s.substring(bodyStart, ef).trimEnd()
                val hit = ParsedCall(fn, parseParams(s.substring(bodyStart, ef)), openIdx, endIdx)
                if (before.isEmpty() || before.endsWith(P_CLOSE)) { matched = hit; break }
                if (fallback == null) fallback = hit
            }
            search = ef + FN_CLOSE.length
        }
        val hit = matched ?: fallback ?: break
        out.add(hit)
        pos = hit.end
    }
    return out
}

/** A mis-emitted call: a tool_call block that has parameters but no genuine function tag that
 *  page's parser accepts (the model wrote `<parameter=cmd>` straight after the open tag, leaving
 *  the tool unnamed).  The page nudges the model to re-emit such a block; the phone cannot nudge
 *  a finished reply, so it draws it as a call with an unknown name and strips the raw markup.
 *  A block whose body has no `<parameter=` and no `<function=` is prose talking about the tag, so
 *  it is left alone (the same guard the genuine parser uses). */
fun findUnknownCallSpans(text: String): List<ParsedCall> {
    val genuine = findToolCallSpans(text)
    val s = text
    val out = ArrayList<ParsedCall>()
    var pos = 0
    while (pos < s.length) {
        val (openIdx, openLen) = findOpenCall(s, pos)
        if (openIdx == -1) break
        // an open tag that sits inside an accepted call (the model quoting the tag in a file it
        // writes) belongs to that call, so it is never a call of its own
        val covering = genuine.firstOrNull { it.start <= openIdx && it.end >= openIdx + openLen }
        if (covering != null) { pos = covering.end; continue }
        val (closeIdx, closeLen) = findCloseCall(s, openIdx + openLen)
        if (closeIdx == -1) break
        val body = s.substring(openIdx + openLen, closeIdx)
        // only a block that actually looks like a call (has parameters) is a mis-emitted call;
        // a bare or prose block is left in the bubble like the page leaves a mention of the tag
        if (body.contains(P_OPEN)) {
            val params = parseParams(body)
            out.add(ParsedCall("", params, openIdx, closeIdx + closeLen))
            pos = closeIdx + closeLen
        } else pos = openIdx + openLen
    }
    return out
}

private fun unclosedNextParam(body: String, vStart: Int): Pair<Int, String>? {
    val nextPos = skipWs(body, vStart)
    if (!body.startsWith(P_OPEN, nextPos)) return null
    val kStart = nextPos + P_OPEN.length
    val nl = body.indexOf('\n', kStart)
    val lineEnd = if (nl == -1) body.length else nl
    val gt = body.indexOf('>', kStart)
    if (gt == -1 || gt >= lineEnd) return null
    val nextKey = body.substring(kStart, gt).trim()
    if (nextKey.isEmpty() || nextKey.contains('<') || nextKey.any { it.isWhitespace() }) return null
    val pe = body.indexOf(P_CLOSE, gt + 1)
    if (pe == -1) return null
    val afterPe = body.substring(pe + P_CLOSE.length).trimStart()
    return if (afterPe.isEmpty() || afterPe.startsWith(P_OPEN)) nextPos to nextKey else null
}

private fun parseParams(body: String): List<Pair<String, String>> {
    val args = ArrayList<Pair<String, String>>()
    var pos = 0
    while (pos < body.length) {
        val po = body.indexOf(P_OPEN, pos)
        if (po == -1) break
        val gt = body.indexOf('>', po + P_OPEN.length)
        if (gt == -1) break
        val key = body.substring(po + P_OPEN.length, gt).trim()
        val vStart = gt + 1
        val unclosed = unclosedNextParam(body, vStart)
        if (unclosed != null) {
            if (unclosed.second != key) args.add(key to "")
            pos = unclosed.first
            continue
        }
        var search = vStart
        var pe = -1
        while (search < body.length) {
            val idx = body.indexOf(P_CLOSE, search)
            if (idx == -1) break
            val after = body.substring(idx + P_CLOSE.length).trimStart()
            if (after.isEmpty() || after.startsWith(P_OPEN)) { pe = idx; break }
            search = idx + P_CLOSE.length
        }
        if (pe == -1) pe = body.indexOf(P_CLOSE, vStart)
        if (pe == -1) break
        var value = body.substring(vStart, pe).trim()
        if (value.startsWith(P_OPEN)) {
            val nl = value.indexOf('\n')
            val firstLine = if (nl == -1) value.substring(P_OPEN.length) else value.substring(P_OPEN.length, nl)
            if (!firstLine.contains('>')) value = value.substring(P_OPEN.length).trimStart()
        }
        args.add(key to value)
        pos = pe + P_CLOSE.length
    }
    return args
}

/** The call's arguments as one short line (`path="Screens.kt", start=240`) for the card. */
fun argsSummary(params: List<Pair<String, String>>): String =
    params.joinToString(", ") { (k, v) ->
        val one = v.replace(Regex("\\s+"), " ").trim()
        val shown = if (one.length > 60) one.substring(0, 60) + "…" else one
        "$k=\"$shown\""
    }

/** Prose with the genuine call blocks removed, plus an unclosed call still being streamed (the page's stripToolCalls). */
fun stripToolCalls(text: String): String {
    if (text.isEmpty()) return ""
    val spans = (findToolCallSpans(text) + findUnknownCallSpans(text)).sortedBy { it.start }
    val sb = StringBuilder()
    var cursor = 0
    // the spans may overlap (an unknown call found inside a genuine one), so they are taken in
    // order and any that already lies behind the cursor is skipped - appending with a start
    // before the cursor threw IndexOutOfBoundsException and killed the app on such a session
    for (sp in spans) {
        if (sp.end <= cursor) continue
        if (sp.start > cursor) sb.append(text, cursor, sp.start)
        cursor = maxOf(cursor, sp.end)
    }
    var tail = text.substring(cursor)
    val (open, len) = findOpenCall(tail, 0)
    if (open != -1) {
        val after = skipWs(tail, open + len)
        // an unclosed call still being written: a genuine one (a function tag right after the
        // open), a mis-emitted one (a parameter tag right after the open, no function), or one
        // whose tag has only just opened - all are dropped.  A mention of the tag in prose
        // ("the <tool_call> tag") is left in, the same guard the genuine parser uses.
        if (tail.startsWith(FN_OPEN, after) || tail.startsWith(P_OPEN, after) || tail.substring(open + len).isBlank())
            tail = tail.substring(0, open)
    }
    return (sb.toString() + tail).trim()
}

/** The tool being called right now, while its call block is still incomplete (the page's
 *  hasPendingToolCall + pendingToolCallName together): the text after the last complete call
 *  opens another one.  "" when nothing is being called. */
fun streamingCallName(text: String): String {
    val spans = findToolCallSpans(text)
    val tail = if (spans.isNotEmpty()) text.substring(spans.last().end) else text
    val (open, len) = findOpenCall(tail, 0)
    if (open == -1) return ""
    val i = skipWs(tail, open + len)
    if (!tail.startsWith(FN_OPEN, i)) return ""
    val m = Regex("""<function=([^>\s]+)""").find(tail.substring(i)) ?: return ""
    return m.groupValues[1].trim()
}

/** A message as it should be drawn, in order. */
fun renderMessage(m: Msg): List<RenderItem> = when (m.role) {
    "tool" -> {
        val body = unwrapToolResponse(m.content)
        if (body.isBlank()) emptyList() else listOf(RenderItem.ToolResult(body, toolResultIsError(body)))
    }
    "assistant" -> {
        // genuine calls plus any the model mis-emitted (a <tool_call> with parameters but no
        // <function=): both are drawn as a call line, so raw markup never reaches the bubble
        val calls = (findToolCallSpans(m.content) + findUnknownCallSpans(m.content)).sortedBy { it.start }
        val prose = stripToolCalls(m.content)
        val out = ArrayList<RenderItem>()
        // the model's thinking comes first as its own collapsible block, the way the page folds
        // its think block above the answer (ui.rs:3524)
        if (m.reasoning.isNotBlank()) out.add(RenderItem.Thinking(m.reasoning, m.thinkingFor))
        if (prose.isNotBlank()) out.add(RenderItem.Text("ShadowZero", prose))
        calls.forEach { out.add(RenderItem.ToolCall(if (it.name.isEmpty()) "unknown tool" else it.name, argsSummary(it.params))) }
        if (prose.isBlank() && calls.isEmpty() && m.content.isNotBlank()) out.add(RenderItem.Text("ShadowZero", m.content.trim()))
        out
    }
    // the pictures are drawn in the bubble, so its words do not also count them
    "user" -> if (m.content.isBlank() && m.images.isEmpty()) emptyList()
    else listOf(RenderItem.Text("You", userShown(m.copy(images = emptyList())), m.images))
    else -> if (m.content.isBlank()) emptyList() else listOf(RenderItem.Text(m.role, m.content))
}

/** A run of adjacent calls and their results folds into one group, the way the page shows a tool
 *  loop as a single expandable "Ran 2 commands, read 3 files" block (ui.rs:2798).  A lone call or
 *  result is left as it was, so a single step is still drawn on its own.  A call whose result has
 *  not arrived yet is a step still running (its result is null). */
fun groupToolSteps(items: List<RenderItem>): List<RenderItem> {
    val out = ArrayList<RenderItem>()
    var i = 0
    while (i < items.size) {
        val it = items[i]
        if (it is RenderItem.ToolCall || it is RenderItem.ToolResult) {
            val run = ArrayList<RenderItem>()
            while (i < items.size && (items[i] is RenderItem.ToolCall || items[i] is RenderItem.ToolResult)) {
                run.add(items[i]); i++
            }
            if (run.size < 2) { out.addAll(run); continue }
            val steps = ArrayList<RenderItem.ToolStep>()
            var call: RenderItem.ToolCall? = null
            for (r in run) {
                if (r is RenderItem.ToolCall) {
                    call?.let { steps.add(RenderItem.ToolStep(it.name, it.args, null, false)) }
                    call = r
                } else if (r is RenderItem.ToolResult) {
                    val c = call
                    if (c != null) { steps.add(RenderItem.ToolStep(c.name, c.args, r.text, r.error)); call = null }
                    else steps.add(RenderItem.ToolStep("", "", r.text, r.error))
                }
            }
            call?.let { steps.add(RenderItem.ToolStep(it.name, it.args, null, false)) }
            val failed = steps.count { it.error }
            val running = steps.any { it.result == null }
            out.add(RenderItem.ToolGroup(steps, toolGroupText(steps, failed, running), failed))
        } else { out.add(it); i++ }
    }
    return out
}

private fun plural(c: Int, one: String, many: String) = "$c " + if (c == 1) one else many

/** What kind of step a tool is, for the group's wording (the page groups by kind, ui.rs:2802). */
private fun kindOf(name: String): String = when {
    name == "cmd" -> "cmd"
    name == "read_file" -> "read"
    name == "edit_file" || name == "replace_lines" -> "edit"
    name == "write_file" -> "write"
    name == "glob" || name == "grep" || name == "search" -> "search"
    name == "web_search" -> "web"
    name == "web_fetch" -> "fetch"
    name == "recall" -> "recall"
    name == "notes" || name.startsWith("note_") -> "vault"
    name.startsWith("memory_") -> "other"
    else -> "other"
}

/** "Ran 2 commands, read 3 files" for a group of steps (the page's toolGroupText, ui.rs:2798):
 *  one phrase per kind of tool used, then how many failed, then an ellipsis while still running. */
fun toolGroupText(steps: List<RenderItem.ToolStep>, failed: Int, running: Boolean): String {
    val counts = LinkedHashMap<String, Int>()
    steps.forEach { val k = kindOf(it.name); counts[k] = (counts[k] ?: 0) + 1 }
    var t = counts.entries.joinToString(", ") { (k, c) ->
        when (k) {
            "cmd" -> "ran " + plural(c, "command", "commands")
            "read" -> "read " + plural(c, "file", "files")
            "edit" -> "edited " + plural(c, "file", "files")
            "write" -> "wrote " + plural(c, "file", "files")
            "search" -> "searched " + plural(c, "time", "times")
            "web" -> if (c == 1) "searched the web" else "searched the web $c times"
            "fetch" -> "fetched " + plural(c, "page", "pages")
            "recall" -> "recalled earlier output"
            "vault" -> if (c == 1) "used the notes vault" else "used the notes vault $c times"
            else -> "used " + plural(c, "tool", "tools")
        }
    }
    t = t.replaceFirstChar { it.uppercase() }
    if (failed > 0) t += " · $failed failed"
    if (running) t += "…"
    return t
}

/* ---------- Markdown
   italic, headings, bullet and numbered lists.  Everything is plain text plus styling flags,
   so the model's words can never inject markup, only formatting. ---------- */

data class Span(
    val text: String,
    val bold: Boolean = false,
    val italic: Boolean = false,
    val code: Boolean = false,
)

sealed class MdBlock {
    data class Heading(val level: Int, val spans: List<Span>) : MdBlock()
    data class Para(val spans: List<Span>) : MdBlock()
    data class Bullet(val spans: List<Span>) : MdBlock()
    data class Numbered(val n: Int, val spans: List<Span>) : MdBlock()
    data class Code(val text: String) : MdBlock()
    /** A picture, video or 3-D model of the PC's outputs folder: [path] is `/v1/media/<file>`. */
    data class Media(val alt: String, val path: String) : MdBlock()
}

enum class MediaKind { IMAGE, VIDEO, MODEL }

fun mediaKind(path: String): MediaKind = when (path.substringAfterLast('.').lowercase()) {
    "mp4", "webm" -> MediaKind.VIDEO
    "stl", "obj", "step", "stp" -> MediaKind.MODEL
    else -> MediaKind.IMAGE
}

private const val MEDIA_HOST = """(?:https?://(?:localhost|127\.0\.0\.1)(?::\d+)?)?"""
private const val MEDIA_EXT = """(?:png|jpe?g|webp|gif|mp4|webm|stl|obj|step|stp)"""

/** `![name](/v1/media/file)` as the page reads it (ui.rs MD_MEDIA): the PC's own media files only, a localhost prefix allowed (it is dropped:
 *  on the phone the file is asked from the paired PC), and a separator left between two such links or after the last one goes with it. */
private val MD_MEDIA = Regex(
    """(!?)\[([^\]\n]*)\]\($MEDIA_HOST(/v1/media/[A-Za-z0-9_.-]+\.$MEDIA_EXT)\)""" +
        """(?:[ \t]*[.,;|·•–—]+(?=[ \t]*(?:$|!?\[[^\]\n]*\]\($MEDIA_HOST/v1/media/)))?""",
    RegexOption.IGNORE_CASE
)
private val MEDIA_PATH = Regex("""/v1/media/[A-Za-z0-9_.-]+\.$MEDIA_EXT(?![A-Za-z0-9])""", RegexOption.IGNORE_CASE)

/** The media files a text (a tool's result) names, each once. */
fun mediaPathsIn(text: String): List<String> = MEDIA_PATH.findAll(text).map { it.value }.distinct().toList()

/** A line cut at its media links: (words, null) and (alt, path) pieces in order.  A link inside `code` stays words, as does a plain
 *  `[link](...)` to a picture or video (without the `!`); a model file shows either way. */
private fun splitMedia(line: String): List<Pair<String, String?>> {
    val out = ArrayList<Pair<String, String?>>()
    var pos = 0
    for (m in MD_MEDIA.findAll(line)) {
        if (line.substring(0, m.range.first).count { it == '`' } % 2 == 1) continue
        val path = m.groupValues[3]
        if (m.groupValues[1].isEmpty() && mediaKind(path) != MediaKind.MODEL) continue
        out.add(line.substring(pos, m.range.first) to null)
        out.add(m.groupValues[2] to path)
        pos = m.range.last + 1
    }
    out.add(line.substring(pos) to null)
    return out
}

/** A line as styling runs: inline `code` first, then **bold**, then *italic* - the page's order. */
fun inlineSpans(line: String): List<Span> {
    val parts = ArrayList<Pair<Boolean, String>>()
    var code = false
    var cur = StringBuilder()
    for (ch in line) {
        if (ch == '`') {
            parts.add(code to cur.toString()); cur = StringBuilder(); code = !code
        } else cur.append(ch)
    }
    parts.add(code to cur.toString())
    // `**` pairs outside code toggle bold, and a pair may wrap code (**`delta-net.cu`** - the page
    // bolds it because its bold pass runs over the HTML after code is replaced); an odd last one
    // stays as written.  Pieces: a code run, a text run, or null for a `**` marker.
    val pieces = ArrayList<Pair<Boolean, String>?>()
    for ((isCode, seg) in parts) {
        if (isCode) { if (seg.isNotEmpty()) pieces.add(true to seg); continue }
        val bits = seg.split("**")
        bits.forEachIndexed { i, b ->
            if (i > 0) pieces.add(null)
            if (b.isNotEmpty()) pieces.add(false to b)
        }
    }
    val pairs = pieces.count { it == null } / 2 * 2
    val out = ArrayList<Span>()
    var bold = false
    var seen = 0
    for (p in pieces) {
        if (p == null) {
            if (seen < pairs) bold = !bold else out.addAll(italicSeg("**"))
            seen++
        } else if (p.first) out.add(Span(p.second, bold = bold, code = true))
        else if (bold) out.add(Span(p.second, bold = true))
        else out.addAll(italicSeg(p.second))
    }
    // adjacent plain runs (an unpaired `**` beside its text) read as one
    val merged = ArrayList<Span>()
    for (s in out) {
        val last = merged.lastOrNull()
        if (last != null && last.copy(text = "") == s.copy(text = "")) merged[merged.size - 1] = last.copy(text = last.text + s.text)
        else merged.add(s)
    }
    return merged
}

private val ITALIC_RE = Regex("""(?<![A-Za-z0-9*])\*([^*\s][^*]*?)\*(?![A-Za-z0-9])""")

private fun italicSeg(s: String): List<Span> {
    if (s.isEmpty()) return emptyList()
    val out = ArrayList<Span>()
    var pos = 0
    while (pos < s.length) {
        val m = ITALIC_RE.find(s, pos) ?: break
        if (m.range.first > pos) out.add(Span(s.substring(pos, m.range.first)))
        out.add(Span(m.groupValues[1], italic = true))
        pos = m.range.last + 1
    }
    if (pos < s.length) out.add(Span(s.substring(pos)))
    return out
}

/** The page's Markdown subset, block by block: fenced ```code```, # headings, - bullets,
 *  1. numbered and blank-separated paragraphs.  A fenced block becomes one Code run. */
fun parseMarkdown(raw: String): List<MdBlock> {
    val fences = ArrayList<String>()
    val text = Regex("""```(\w*)\n?([\s\S]*?)(```|$)""").replace(raw) { m ->
        fences.add(m.groupValues[2].removeSuffix("\n"))
        "\u0000${fences.size - 1}\u0000"
    }
    val out = ArrayList<MdBlock>()
    val ph = Regex("""^\u0000(\d+)\u0000$""")
    val head = Regex("""^(#{1,4})\s+(.*)$""")
    val bullet = Regex("""^\s*[-*]\s+(.*)$""")
    val number = Regex("""^\s*(\d+)[.)]\s+(.*)$""")
    for (line in text.split("\n")) {
        val phm = ph.matchEntire(line)
        if (phm != null) { out.add(MdBlock.Code(fences[phm.groupValues[1].toInt()])); continue }
        // a line's words become its block; the media it links to follow as blocks of their own, and words after them as paragraphs
        fun add(words: String, block: (List<Span>) -> MdBlock) {
            splitMedia(words).forEachIndexed { i, (text, path) ->
                if (path != null) out.add(MdBlock.Media(text, path))
                else if (i == 0) { if (text.isNotBlank() || words.isBlank()) out.add(block(inlineSpans(text.trimEnd()))) }
                else if (text.isNotBlank()) out.add(MdBlock.Para(inlineSpans(text.trim())))
            }
        }
        val hm = head.matchEntire(line)
        if (hm != null) { add(hm.groupValues[2]) { MdBlock.Heading(hm.groupValues[1].length, it) }; continue }
        val bm = bullet.matchEntire(line)
        if (bm != null) { add(bm.groupValues[1]) { MdBlock.Bullet(it) }; continue }
        val nm = number.matchEntire(line)
        if (nm != null) { add(nm.groupValues[2]) { MdBlock.Numbered(nm.groupValues[1].toInt(), it) }; continue }
        if (line.isBlank()) continue
        add(line) { MdBlock.Para(it) }
    }
    return out
}

/** What long-pressing a tool call line copies: the call's name and the arguments it was given. */
fun callText(name: String, args: String): String =
    if (args.isBlank()) "Called $name" else "Called $name\n$args"

/** What long-pressing a folded tool run copies: the header line, then each call with its
 *  arguments and the result that followed it - everything the group shows when opened.  The
 *  page's copy button (ui.rs:1890) copies what is visible in the bubble; on a phone the whole
 *  run is the useful thing to have on the clipboard. */
fun toolGroupText(header: String, steps: List<RenderItem.ToolStep>): String = buildString {
    append(header)
    for (s in steps) {
        append("\n\n")
        append(if (s.name.isEmpty()) "tool result" else "Called ${s.name}")
        if (s.result == null) append(" (running)")
        if (s.args.isNotBlank()) append("\n").append(s.args)
        s.result?.let { append("\n").append(it) }
    }
}

/** The five thinking levels the desktop page offers (ui.rs:1596-1649), in the page's own order. */
val EFFORT_LEVELS = listOf("off", "low", "medium", "high", "xhigh")

/** The caption for a level - the page shows the same words beside its own control (ui.rs:2430),
 *  so phone and desktop read alike.  Anything the server does not know is treated as X-High
 *  (lib.rs:1038), so an unknown level reads as X-High here too. */
fun effortLabel(level: String): String = when (level) {
    "off" -> "Thinking: Off"
    "low" -> "Thinking: Low"
    "medium" -> "Thinking: Medium"
    "high" -> "Thinking: High"
    else -> "Thinking: X-High"
}

/** The dropdown's item title for a level, the page's item-title text word for word. */
fun effortTitle(level: String): String = when (level) {
    "off" -> "Off (Direct)"
    "low" -> "Low"
    "medium" -> "Medium (Default)"
    "high" -> "High"
    else -> "X-High (Maximum)"
}

/** The dropdown's second line for a level, the page's item-desc text (ui.rs:1601, 1612, 1623,
 *  1634, 1645) word for word, so the same choice says the same thing on both. */
fun effortDesc(level: String): String = when (level) {
    "off" -> "Skip reasoning; instant conclusion"
    "low" -> "Brief & concise thoughts (~1k tokens)"
    "medium" -> "Balanced thought process (~4k tokens)"
    "high" -> "Deep, thorough analysis (~8k tokens)"
    else -> "Exhaustive rigor, validates all assumptions"
}

/** Is the chat showing the very bottom of its newest row?  The list follows the answer as it
 *  streams only while this is true, so scrolling up to read earlier messages - or up INSIDE one
 *  long reply taller than the screen - is not yanked back down halfway through it (the way every
 *  chat app behaves).  `lastBottom` is the bottom edge of the last row on screen measured from the
 *  top of the visible area (that row's offset plus its height), `viewportHeight` the height of the
 *  visible area: a row taller than the screen reaches below it until the user scrolls to its end,
 *  so being at the bottom means that edge has come back up to the viewport - which is why this
 *  reads the newest row's bottom edge and not just its index (a long answer is ONE row, so its
 *  index never changes while the user scrolls inside it).  `slack` lets a row whose last line is a
 *  little clipped still count as the bottom.  An empty chat counts as being at the bottom, so the
 *  very first message still pulls the view down. */
fun atBottomOf(
    totalItems: Int, lastVisibleIndex: Int, lastBottom: Int, viewportHeight: Int, slack: Int = 24
): Boolean =
    totalItems == 0 || (lastVisibleIndex >= totalItems - 1 && lastBottom <= viewportHeight + slack)

/** Read a saved session's "history" array (the server's copy, or the phone's own save) into
 *  messages the way both windows do: skip the system turn, read a message stored as parts through
 *  contentText so a chat made on the PC with a picture in it opens here too, and keep the thinking
 *  saved with the turn.  openSession, loadHistory and persist all read a history this way, so the
 *  conversion lives in one place instead of three. */
fun historyToMsgs(hist: JsonArray): List<Msg> = hist.mapNotNull { el ->
    val o = el.jsonObject
    val role = o["role"]?.jsonPrimitive?.contentOrNull ?: return@mapNotNull null
    if (role == "system") return@mapNotNull null
    Msg(role, contentText(o["content"]), "",
        o["reasoning_content"]?.jsonPrimitive?.contentOrNull ?: "", images = imagesOf(o["content"]))
}

/** Do two saved turns mean the same thing: same speaker, same text.  The thinking is NOT compared:
 *  the phone keeps it but the PC page drops it (it does not store reasoning_content), so when the
 *  page re-saves a turn the phone wrote the page's copy has the same text without the thinking -
 *  comparing the thinking would call that a divergence, and the merge would then write the phone's
 *  copy of the turn again, duplicating it.  A chat made on the PC with a picture is already
 *  flattened to its text by historyToMsgs on both sides, so the strings compare equal here. */
fun turnEquals(a: Msg, b: Msg): Boolean =
    a.role == b.role && a.content == b.content

/** How many leading messages the server's copy and the phone's copy share - the conversation both
 *  windows last had in common.  Both only ever append, so the first place they differ is where one
 *  window wrote a turn the other has not, and everything before it is shared history. */
fun commonPrefixOf(server: List<Msg>, phone: List<Msg>): Int {
    var k = 0
    while (k < server.size && k < phone.size && turnEquals(server[k], phone[k])) k++
    return k
}

/** Serialize one of the phone's turns the way both windows store it: the role, the text (a turn
 *  that called tools already carries its call blocks inline in the text, the page's way), and the
 *  thinking saved with the turn (the page drops it, the phone keeps it so reopening shows it). */
fun msgToJson(m: Msg): JsonObject = buildJsonObject {
    put("role", m.role); put("content", contentJson(m))
    if (m.reasoning.isNotEmpty()) put("reasoning_content", m.reasoning)
}

/** Serialize a whole history the way both windows store it (the inverse of historyToMsgs), used
 *  when the phone has nothing to merge against: a brand-new chat, or an existing one whose GET
 *  failed (then this is the old full-post behaviour). */
fun historyJson(msgs: List<Msg>): JsonArray = buildJsonArray { msgs.forEach { add(msgToJson(it)) } }

/** Merge the phone's turns into the server's RAW copy of the same session, so both windows can
 *  chat in one conversation without overwriting each other (what the user asked for): keep every
 *  turn the server holds exactly as it was saved - including the ones the PC page wrote since the
 *  phone last saved, and a turn the page made with a picture in it keeps its parts - and append
 *  only the phone's turns past the point the two copies share (commonPrefixOf), so nothing already
 *  saved is written twice and the phone no longer clobbers the page's turns the way posting its
 *  whole history used to.  Returns the merged history and how many turns the two copies shared;
 *  when that number is below the server's size the server held turns the phone never saw (the page
 *  chatted here while the phone was quiet) and the phone adopts the merged view.  (The page still
 *  posts its whole history each turn, so a turn the page wrote before it ever loaded the phone's
 *  is still lost on the page's side - that half needs the same merge in the Rust page, not here.) */
fun mergeHistories(serverRaw: JsonArray, phone: List<Msg>): Pair<JsonArray, Int> {
    val k = commonPrefixOf(historyToMsgs(serverRaw), phone)
    return buildJsonArray {
        serverRaw.forEach { add(it) }
        phone.drop(k).forEach { m -> add(msgToJson(m)) }
    } to k
}

// ---- what the phone shows while a reply is on its way, and files attached to a message

/** The line under the chat while a step waits for its first word, from `/v1/telemetry`'s
 *  `process` (the page writes the same "Reading your message: x / y tokens", ui.rs applyTelemetry):
 *  a long chat is read for a minute or more before anything streams, and without this the phone
 *  looked frozen.  The counts are the engine's, not this request's alone: while another window's
 *  request is being read they are that one's, which is why the queue is named too. */
fun readingStatus(busy: Boolean, done: Long, total: Long, queued: Int): String {
    val line = when {
        busy && total > 0 && done < total ->
            "Reading your message: %,d / %,d tokens (%d%%)".format(done, total, (done * 100 / total).toInt())
        busy && total > 0 -> "Thinking..."
        else -> "Waiting for the PC..."
    }
    return if (queued > 0) "$line  ($queued waiting in line)" else line
}

/** The page's limits for attachments (ui.rs MAX_FILE_BYTES, MAX_ATTACH_CHARS, MAX_PICTURE_PIXELS). */
const val MAX_FILE_BYTES = 256 * 1024
const val MAX_ATTACH_CHARS = 150_000
const val MAX_PICTURE_PIXELS = 768 * 768

/** A file picked to go with the next message: a picture as a JPEG data URL, or a text file. */
data class Attachment(val name: String, val image: String = "", val text: String = "")

/** The size a picture is sent at, the page's shrinkImage: at most MAX_PICTURE_PIXELS, each side a
 *  multiple of 32 and at least 64 (the vision encoder's patch grid). */
fun pictureSize(w: Int, h: Int): Pair<Int, Int> {
    val s = minOf(1.0, Math.sqrt(MAX_PICTURE_PIXELS.toDouble() / (w.toDouble() * h)))
    return maxOf(64, Math.round(w * s / 32).toInt() * 32) to maxOf(64, Math.round(h * s / 32).toInt() * 32)
}

/** A user message with attachments, built the page's way (withAttachments / fileBlocks): every
 *  text file as `File: name` and a fenced block before the typed text (a default line when nothing
 *  was typed), and the pictures as data URLs that go out as image_url parts before the text. */
fun withAttachments(text: String, atts: List<Attachment>): Msg {
    val pics = atts.filter { it.image.isNotEmpty() }.map { it.image }
    val files = atts.filter { it.image.isEmpty() && it.text.isNotEmpty() }
    val body = when {
        files.isNotEmpty() -> files.joinToString("\n\n") { "File: ${it.name}\n```\n${it.text}\n```" } +
            "\n\n" + text.ifBlank { "Please read the attached file(s)." }
        pics.isNotEmpty() -> text.ifBlank { "Describe the picture." }
        else -> text
    }
    return Msg("user", body, images = pics)
}

/** The image_url parts of a stored message (a picture sent from the page or the phone). */
fun imagesOf(content: JsonElement?): List<String> = (content as? JsonArray)?.mapNotNull { p ->
    val o = p as? JsonObject
    if (o?.get("type")?.jsonPrimitive?.contentOrNull == "image_url")
        (o["image_url"] as? JsonObject)?.get("url")?.jsonPrimitive?.contentOrNull
    else null
} ?: emptyList()

/** A message's content as both windows store it: plain text, or the pictures as image_url parts
 *  followed by the text (the page's form, ui.rs withAttachments). */
fun contentJson(m: Msg): JsonElement =
    if (m.images.isEmpty()) JsonPrimitive(m.content)
    else buildJsonArray {
        m.images.forEach { u -> add(buildJsonObject { put("type", "image_url"); put("image_url", buildJsonObject { put("url", u) }) }) }
        add(buildJsonObject { put("type", "text"); put("text", m.content) })
    }

/** What a user bubble shows for a message with files in it, the page's renderSaved: the typed text
 *  after the last fence (the file contents are for the model) and the names of the files and
 *  pictures; a message without attachments shows as it is. */
fun userShown(m: Msg): String {
    val names = Regex("^File: (.+)$", RegexOption.MULTILINE).findAll(m.content).map { it.groupValues[1] }.toList()
    val typed = if (names.isEmpty()) m.content else m.content.substring(m.content.lastIndexOf("```") + 3).trim()
    val tags = names.map { "📎 $it" } + (if (m.images.isEmpty()) emptyList() else listOf("🖼 ${m.images.size} picture(s)"))
    return if (tags.isEmpty()) typed else typed + "\n" + tags.joinToString("  ")
}
