package com.shadowzero.remote

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/* Plain logic behind the screens (unit tested): the pictures of a chat, the memory notes and the order of the projects. */

/** Every picture of the chat as drawn, in reading order: what swiping in the full-screen viewer steps through. */
fun picturesIn(items: List<RenderItem>): List<String> {
    val out = LinkedHashSet<String>()
    fun media(text: String) = mediaPathsIn(text).filter { mediaKind(it) == MediaKind.IMAGE }
    for (item in items) when (item) {
        is RenderItem.Text -> {
            out.addAll(item.images)
            if (item.who != "You") parseMarkdown(item.text).forEach { if (it is MdBlock.Media && mediaKind(it.path) == MediaKind.IMAGE) out.add(it.path) }
        }
        is RenderItem.ToolResult -> out.addAll(media(item.text))
        is RenderItem.ToolGroup -> item.steps.forEach { s -> s.result?.let { out.addAll(media(it)) } }
        else -> {}
    }
    return out.toList()
}

data class Note(val id: Long, val kind: String, val text: String, val at: Double)

/** The categories of the memory notes, in the order they are shown (memory.rs KINDS, ui.rs MEM_KINDS). */
val NOTE_KINDS = listOf("user" to "About you", "preference" to "Preferences", "project" to "Projects", "reference" to "Reference")

const val MAX_NOTE_CHARS = 400

fun notesOf(list: JsonArray): List<Note> = list.mapNotNull { el ->
    val o = el as? JsonObject ?: return@mapNotNull null
    val id = o["id"]?.jsonPrimitive?.longOrNull ?: return@mapNotNull null
    val kind = o["kind"]?.jsonPrimitive?.contentOrNull ?: "user"
    Note(id, if (NOTE_KINDS.any { it.first == kind }) kind else "user", o["text"]?.jsonPrimitive?.contentOrNull ?: "",
        o["at"]?.jsonPrimitive?.doubleOrNull ?: 0.0)
}

/** The notes shown for a category filter ("all" or a kind) and a search, grouped by kind, newest first; empty groups are left out. */
fun groupNotes(notes: List<Note>, filter: String, query: String): List<Pair<String, List<Note>>> {
    val q = query.trim().lowercase()
    val shown = notes.filter { (filter == "all" || it.kind == filter) && (q.isEmpty() || it.text.lowercase().contains(q)) }
        .sortedByDescending { it.at }
    return NOTE_KINDS.mapNotNull { (kind, _) -> shown.filter { it.kind == kind }.takeIf { it.isNotEmpty() }?.let { kind to it } }
}

/** "Today", "Yesterday", "3 days ago", else the date; [at] in Unix seconds, [now] in milliseconds. */
fun noteWhen(at: Double, now: Long = System.currentTimeMillis()): String {
    if (at <= 0) return ""
    fun day(ms: Long): Long = Calendar.getInstance().apply {
        timeInMillis = ms; set(Calendar.HOUR_OF_DAY, 12); set(Calendar.MINUTE, 0); set(Calendar.SECOND, 0); set(Calendar.MILLISECOND, 0)
    }.timeInMillis
    val ms = (at * 1000).toLong()
    val n = ((day(now) - day(ms)) / 864e5).roundToInt()
    return when {
        n <= 0 -> "Today"
        n == 1 -> "Yesterday"
        n < 7 -> "$n days ago"
        else -> SimpleDateFormat("MMM d, yyyy", Locale.getDefault()).format(Date(ms))
    }
}

/** The order the projects are listed in, as on the PC (ui.rs orderProjects): the saved order once a project has been moved, projects it does not
 *  know (new ones, or all of them before any move) first, the most recently used on top; ids of deleted projects are dropped.
 *  [projects] is (id, last used). */
fun orderProjectIds(saved: List<String>, projects: List<Pair<String, Double>>): List<String> {
    val known = projects.map { it.first }.toSet()
    val kept = saved.filter { it in known }.distinct()
    val fresh = projects.filter { it.first !in kept }.sortedByDescending { it.second }.map { it.first }
    return fresh + kept
}

/** The 3-D viewer's web view has one origin of its own; it reaches nothing else. */
const val VIEWER_ORIGIN = "shadow.invalid"
const val VIEWER_PAGE = "/viewer.html"

enum class ViewerRoute { PAGE, MODEL, REFUSE }

/** What the viewer's web view may load: its page, and a model of the outputs folder (fetched by the app with the token); nothing else. */
fun viewerRoute(scheme: String?, host: String?, path: String?, method: String): ViewerRoute {
    if (scheme != "https" || host != VIEWER_ORIGIN || method != "GET" || path == null) return ViewerRoute.REFUSE
    if (path == VIEWER_PAGE) return ViewerRoute.PAGE
    return if (mediaPathsIn(path) == listOf(path) && mediaKind(path) == MediaKind.MODEL) ViewerRoute.MODEL else ViewerRoute.REFUSE
}

/** [list] with the element at [from] moved to [to] (both clamped). */
fun <T> moved(list: List<T>, from: Int, to: Int): List<T> {
    if (from !in list.indices) return list
    val out = list.toMutableList()
    val item = out.removeAt(from)
    out.add(to.coerceIn(0, out.size), item)
    return out
}

/** The place a row dragged [offset] pixels from [from] lands on, rows being [row] pixels apart. */
fun dragTarget(from: Int, offset: Float, row: Float, count: Int): Int =
    if (row <= 0f || count <= 0) from else (from + (offset / row).roundToInt()).coerceIn(0, count - 1)
