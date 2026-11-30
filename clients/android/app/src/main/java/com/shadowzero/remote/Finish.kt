package com.shadowzero.remote

import kotlinx.serialization.json.*

/**
 * The closing status of an agent task (the `finish` tool), read the way the PC page reads it so the phone draws the same card (ui.rs
 * parseFinish, finishItems, finishItemText, finishHasDecline; docs/STATUS.md 246).
 */
private val ITEM_TEXT_KEYS = listOf("text", "item", "description", "what", "summary", "title", "task", "step", "detail", "details", "name", "content", "message")
private val BULLET = Regex("""^\s*(?:[-*•]|\d+[.)])\s+""")
private val DECLINE = Regex("""^\s*(no\b|nope|not now|not yet|later\b|skip|stop|cancel|leave it|keep (it )?as (it )?is|do nothing|nothing\b|none\b|don'?t\b)""", RegexOption.IGNORE_CASE)
private val TRAILING_COMMA = Regex(""",\s*(?=[\]}])""")
const val DECLINE_LABEL = "Not now"

/** One item of a status list as text: an object (a model that sends {"item": ..., "status": ...}) as its main text field and the other
 *  plain fields in brackets. */
private fun finishItemText(x: JsonElement): String = when (x) {
    is JsonNull -> ""
    is JsonPrimitive -> x.content
    is JsonArray -> x.map(::finishItemText).filter { it.isNotEmpty() }.joinToString("; ")
    is JsonObject -> {
        fun plain(v: JsonElement) = v is JsonPrimitive && v !is JsonNull && v.content.isNotBlank()
        val key = ITEM_TEXT_KEYS.firstOrNull { k -> (x[k] as? JsonPrimitive)?.let { it.isString && it.content.isNotBlank() } == true }
        if (key != null) {
            val main = (x[key] as JsonPrimitive).content
            val rest = x.entries.filter { it.key != key && plain(it.value) }.map { (it.value as JsonPrimitive).content }
            if (rest.isEmpty()) main else "$main (${rest.joinToString(", ")})"
        } else x.values.map(::finishItemText).filter { it.isNotEmpty() }.joinToString(" - ").ifEmpty { x.toString() }
    }
}

private fun jsonArrayOrNull(t: String): JsonArray? {
    for (s in listOf(t, t.replace(TRAILING_COMMA, ""))) {
        val parsed = try { Json.parseToJsonElement(s) } catch (_: Exception) { null }
        if (parsed is JsonArray) return parsed
    }
    return null
}

/** One line of a list that only looks like JSON: its brackets, wrapping quotes and trailing comma off. */
private fun looseLine(s: String): String {
    var x = s.trim().replace(Regex("""^\[\s*"""), "").replace(Regex("""\s*]$"""), "").replace(Regex(""",\s*$"""), "").trim()
    if (x.length >= 2 && ((x.first() == '"' && x.last() == '"') || (x.first() == '\'' && x.last() == '\'')))
        x = x.substring(1, x.length - 1).replace("\\\"", "\"").replace("\\n", " ")
    return x.trim()
}

/** A status field as a list: a JSON array or lines (bullets and numbers stripped), at most 12 items of 400 characters. */
fun finishItems(v: String?): List<String> {
    if (v == null) return emptyList()
    val t = v.trim()
    val looksJson = t.startsWith("[") && t.endsWith("]")
    // the JSON strings of a parsed array: read as elements, so quotes the model wrote are not shown
    val items = (if (looksJson) jsonArrayOrNull(t)?.map(::finishItemText) else null)
        ?: t.split(Regex("\r?\n")).let { lines -> if (looksJson) lines.map(::looseLine) else lines }
    return items.map { it.replaceFirst(BULLET, "").trim() }.filter { it.isNotEmpty() }.take(12).map { it.take(400) }
}

/** The card of a `finish` call's arguments, or null when it says nothing (the page refuses such a call).  [RenderItem.Finish.options]
 *  are the answer buttons, the Not now one included. */
fun parseFinish(params: List<Pair<String, String>>): RenderItem.Finish? {
    val a = params.toMap()
    val done = finishItems(a["done"])
    val pending = finishItems(a["pending"] ?: a["not_done"])
    val question = (a["question"] ?: "").trim().take(600)
    if (done.isEmpty() && pending.isEmpty() && question.isEmpty()) return null
    var options = if (question.isEmpty()) emptyList() else finishItems(a["options"]).take(6)
    if (options.isNotEmpty() && options.none { DECLINE.containsMatchIn(it) }) options = options + DECLINE_LABEL
    return RenderItem.Finish(done, pending, question, options)
}

/** The card as plain text, for copying. */
fun finishText(f: RenderItem.Finish): String = buildString {
    fun section(title: String, items: List<String>) {
        if (items.isEmpty()) return
        appendLine(title)
        items.forEach { appendLine("- $it") }
    }
    section("Done", f.done)
    section("Not done / not verified", f.pending)
    if (f.question.isNotEmpty()) { appendLine("Needs your answer"); appendLine(f.question) }
}.trim()

/** The items of an assistant turn whose one call is an accepted `finish` ([next]: the message after it, its result), as the page
 *  draws it (ui.rs renderSaved): the thinking, any prose, then the card.  Null for every other turn, a refused finish included. */
fun finishTurn(m: Msg, next: Msg?): List<RenderItem>? {
    if (m.role != "assistant") return null
    val call = findToolCallSpans(m.content).singleOrNull() ?: return null
    if (call.name != "finish") return null
    if (next?.role == "tool" && unwrapToolResponse(next.content).startsWith("error:", ignoreCase = true)) return null
    val card = parseFinish(call.params) ?: return null
    val prose = stripToolCalls(m.content)
    return listOfNotNull(
        if (m.reasoning.isNotBlank()) RenderItem.Thinking(m.reasoning, m.thinkingFor) else null,
        if (prose.isNotBlank()) RenderItem.Text("ShadowZero", prose) else null,
        card
    )
}
