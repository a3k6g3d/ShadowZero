package com.shadowzero.remote

import android.app.Application
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.*

data class Msg(
    val role: String, val content: String, val tools: String = "",
    /** What the model thought before this turn (the server keeps it as reasoning_content,
     *  lib.rs:1590); shown as a collapsible block, the way the page shows its think block. */
    val reasoning: String = "",
    /** How long the thinking took, in seconds (0 when it was read back from a saved session,
     *  which does not store the time). */
    val thinkingFor: Double = 0.0,
    /** Pictures sent with a user message, as data URLs (stored as image_url parts, the page's way). */
    val images: List<String> = emptyList()
)

/**
 * The phone as a remote for the ShadowZero window on the PC (remote.rs, STATUS 198).
 *
 * The phone used to run the agent loop itself, with its own short system prompt and none of the
 * page's pinned notes, recall, rollover or project handling, so a chat behaved differently here.
 * Now a message goes to the server (`POST /v1/remote/send`), which hands it to the chat window
 * open on the PC; that window runs it exactly as if it had been typed there and saves every step.
 * The phone shows the chat by following the events (live reply pieces, saved turns, the run's
 * start and end, whether a window is open) and asks the PC's status for the line that says what
 * it is doing.  With no window open on the PC the phone says so and keeps what was typed.
 */
class ChatModel(private val api: Api, private val app: Application, private val settings: Settings) : ViewModel() {

    private val _msgs = MutableStateFlow<List<Msg>>(emptyList())
    val msgs: StateFlow<List<Msg>> = _msgs

    /** Where each context page of the open chat began (dividers, as on the PC page). */
    private val _pages = MutableStateFlow<List<Int>>(emptyList())
    val pages: StateFlow<List<Int>> = _pages
    /** The reply being written now on the PC (its `live` pieces), and its thinking. */
    private val _stream = MutableStateFlow("")
    val stream: StateFlow<String> = _stream
    private val _thinking = MutableStateFlow("")
    val thinking: StateFlow<String> = _thinking
    private val _thinkingStart = MutableStateFlow(0L)
    val thinkingStart: StateFlow<Long> = _thinkingStart
    /** The PC is running this chat now (from the `run` events): the Stop button and the line that
     *  says what it is doing show while it is. */
    private val _busy = MutableStateFlow(false)
    val busy: StateFlow<Boolean> = _busy
    private val _error = MutableStateFlow<String?>(null)
    val error: StateFlow<String?> = _error
    private val _title = MutableStateFlow("New chat")
    val title: StateFlow<String> = _title
    /** Which chat is open right now.  Changes only when a chat is OPENED (a new one, a saved
     *  session, a history handed over, a rollover followed), so the screen can scroll to the
     *  newest message on opening a chat without yanking the view when a turn is saved. */
    private val _epoch = MutableStateFlow(0)
    val epoch: StateFlow<Int> = _epoch
    /** What the phone knows of the run besides the words (sending, stopping, where the reply is,
     *  the engine's reading progress, when the run began). */
    private val _facts = MutableStateFlow(RunFacts())
    /** The line above the input box while the PC runs this chat (or a message is on its way to
     *  it): null otherwise. */
    private val _run = MutableStateFlow<RunLine?>(null)
    val runLine: StateFlow<RunLine?> = _run
    /** The closing card whose pinned question the user hid. */
    private val _hiddenAsk = MutableStateFlow<AskKey?>(null)
    val hiddenAsk: StateFlow<AskKey?> = _hiddenAsk
    fun hideAsk(key: AskKey) { _hiddenAsk.value = key }
    /** Is a ShadowZero window open on the PC (null until known): without one nothing can run. */
    private val _pcOpen = MutableStateFlow<Boolean?>(null)
    val pcOpen: StateFlow<Boolean?> = _pcOpen
    /** Text to put back in the input box after a send that did not go through. */
    private val _restore = MutableStateFlow<String?>(null)
    val restore: StateFlow<String?> = _restore
    fun restored() { _restore.value = null }
    /** Files picked with the attach button, sent with the next message. */
    private val _attachments = MutableStateFlow<List<Attachment>>(emptyList())
    val attachments: StateFlow<List<Attachment>> = _attachments
    /** The thinking effort sent with a message: the PC window switches to it for that message
     *  (and keeps it, as picking it there would). */
    private val _effort = MutableStateFlow("medium")
    val effort: StateFlow<String> = _effort
    fun setEffort(level: String) {
        _effort.value = level
        viewModelScope.launch { settings.setEffort(level) }
    }
    init {
        viewModelScope.launch { settings.effort.collect { _effort.value = it } }
    }

    private var sessionId: String? = null
    private var projectId: String? = null
    private var sending = false

    private fun now() = android.os.SystemClock.elapsedRealtime()

    init {
        // one place turns what is known into the line above the input box
        viewModelScope.launch {
            val saved = _msgs.map { it.lastOrNull()?.role to savedSteps(it) }.distinctUntilChanged()
            combine(_busy, saved, _stream, _thinking, _facts) { busy, (lastRole, steps), stream, thinking, facts ->
                if (!busy && !facts.sending) null
                else Triple(runNow(facts, thinking, stream, lastRole), if (facts.sending) 0 else stepNow(steps, facts, stream), facts.startedAt)
            }.collect { next ->
                _run.value = next?.let { (doing, step, start) -> nextRunLine(_run.value, doing, step, start, now()) }
            }
        }
    }

    /** Send a message (with the picked files) through the PC window.  An empty message with no
     *  files asks the PC to continue the chat from where it stands. */
    fun send(text: String) {
        if (sending) return
        val atts = _attachments.value
        val isNew = sessionId == null
        val sid = sessionId ?: newChatId()
        val msg = withAttachments(text, atts)
        val body = buildJsonObject {
            put("session", sid)
            if (isNew) {
                put("new", true)
                projectId?.let { put("project_id", it) }
            }
            put("text", text)
            put("effort", _effort.value)
            val files = atts.filter { it.image.isEmpty() }
            if (files.isNotEmpty()) put("files", buildJsonArray { files.forEach { f -> add(buildJsonObject { put("name", f.name); put("text", f.text) }) } })
            val pics = atts.filter { it.image.isNotEmpty() }
            if (pics.isNotEmpty()) put("images", buildJsonArray { pics.forEach { add(it.image) } })
        }
        sending = true
        _error.value = null
        // a message sent while no run is going begins one
        _facts.update { it.copy(sending = true, startedAt = if (_busy.value) it.startedAt else now()) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val ack = api.remoteSend(body)
                sessionId = ack["session"]?.jsonPrimitive?.contentOrNull ?: sid
                _attachments.value = emptyList()
                _pcOpen.value = true
                // shown at once; the PC's save of the question replaces it moments later
                if (text.isNotBlank() || atts.isNotEmpty()) _msgs.value = _msgs.value + msg
                // busy: the PC steers like typing there does (stop the step, message goes next),
                // or joins a paused queue when one is waiting there
                val steer = ack["steering"]?.jsonPrimitive?.booleanOrNull == true
                val que = ack["queued"]?.jsonPrimitive?.booleanOrNull == true
                if (steer) _error.value = "The PC is stopping its current step; your message goes next."
                else if (que) _error.value = "The PC is still answering; your message is queued and goes next."
                _facts.update { it.copy(sending = false) }
                watchStatus()
            } catch (e: ApiException) {
                if (e.code == 409 && e.message.contains("closed")) _pcOpen.value = false
                _error.value = serverMessage(e)
                _restore.value = text
                sendFailed()
            } catch (e: Exception) {
                _error.value = explain(e)
                _restore.value = text
                sendFailed()
            } finally {
                sending = false
                _facts.update { it.copy(sending = false) }
            }
        }
    }

    private fun sendFailed() {
        if (!_busy.value) _facts.update { it.copy(startedAt = 0) }
    }

    /** Stop the run on the PC (the window's own Stop). */
    fun stop() {
        val sid = sessionId ?: return
        _facts.update { it.copy(stopping = true) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                api.remoteStop(sid)
            } catch (e: ApiException) {
                _facts.update { it.copy(stopping = false) }
                _error.value = serverMessage(e)
            } catch (e: Exception) {
                _facts.update { it.copy(stopping = false) }
                _error.value = explain(e)
            }
        }
    }

    /** A failed call as a sentence (a connection that did not work says what to do about it). */
    private fun explain(e: Exception): String = explainFailure(api.baseUrl, e, vpnActive(app))

    /** The server's own sentence out of its JSON error (`{"error": {"message": ...}}`) or an ack
     *  (`{"ok": false, "error": "..."}`). */
    private fun serverMessage(e: ApiException): String = try {
        val o = JSON.parseToJsonElement(e.message).jsonObject
        val err = o["error"]
        (err as? JsonPrimitive)?.contentOrNull ?: (err as? JsonObject)?.get("message")?.jsonPrimitive?.contentOrNull ?: e.message
    } catch (_: Exception) {
        e.message
    }

    fun newChat(project: String? = null) {
        _msgs.value = emptyList()
        _pages.value = emptyList()
        clearLive()
        _busy.value = false
        sessionId = null; projectId = project; _title.value = "New chat"
        _epoch.value = _epoch.value + 1
    }

    /** Open an existing saved session (from the Projects tab) so the user can keep it going. */
    suspend fun openSession(id: String, title: String?, project: String?) {
        try {
            val full = api.sessionGet(id).jsonObject
            _msgs.value = historyToMsgs(full["history"]?.jsonArray ?: buildJsonArray {})
            _pages.value = pagesOf(full, _msgs.value.size)
            clearLive()
            _title.value = title ?: "Chat"
            sessionId = id
            projectId = project
            _epoch.value = _epoch.value + 1
            refreshState()
        } catch (e: Exception) {
            _error.value = explain(e)
        }
    }

    fun loadHistory(history: JsonArray) {
        _msgs.value = historyToMsgs(history)
        _pages.value = emptyList()
        clearLive()
        _epoch.value = _epoch.value + 1
    }

    fun setSession(id: String?, title: String?) {
        sessionId = id
        if (!title.isNullOrBlank()) _title.value = title
    }

    private fun clearLive() {
        _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L; _facts.value = RunFacts()
    }

    /** A new chat's id, chosen here so the phone knows the chat before the PC first saves it (the
     *  server keeps an id it is given when it names no chat yet: sessions.rs save_in). */
    private fun newChatId(): String =
        "c" + java.lang.Long.toHexString(System.currentTimeMillis()) + java.lang.Integer.toHexString((Math.random() * 4096).toInt())

    // ---- following the PC: how far it has read while it runs this chat

    private var statusJob: Job? = null

    /** While the PC runs this chat and no words are streaming, ask its status once a second: how
     *  far it has read the chat, whether the engine is busy, how many requests wait in line. */
    private fun watchStatus() {
        if (statusJob?.isActive == true) return
        statusJob = viewModelScope.launch(Dispatchers.IO) {
            while (isActive && (_busy.value || sending)) {
                if (_stream.value.isEmpty() && _thinking.value.isEmpty()) {
                    try {
                        val p = api.telemetry().jsonObject["process"]?.jsonObject
                        if (p != null) {
                            fun n(k: String) = p[k]?.jsonPrimitive?.longOrNull ?: 0L
                            val engine = EngineNow(
                                p["busy"]?.jsonPrimitive?.booleanOrNull == true,
                                n("prefill_done"), n("prefill_total"), n("queued").toInt()
                            )
                            _facts.update { it.copy(engine = engine) }
                        }
                    } catch (e: kotlinx.coroutines.CancellationException) {
                        throw e
                    } catch (_: Exception) {
                    }
                }
                delay(1000)
            }
            _facts.update { it.copy(engine = null) }
        }
    }

    /** Ask whether a PC window is open and whether this chat runs in it (on connecting, opening). */
    private suspend fun refreshState() {
        try {
            val st = api.remoteState(sessionId).jsonObject
            _pcOpen.value = st["host"]?.jsonPrimitive?.booleanOrNull == true
            val running = st["running"]?.jsonPrimitive?.booleanOrNull == true
            _busy.value = running
            if (running) watchStatus() else if (!sending) _facts.value = RunFacts()
        } catch (_: Exception) {
        }
    }

    // ---- attachments: the files picked with the attach button, read the page's way (ui.rs addFiles)

    fun removeAttachment(i: Int) {
        _attachments.value = _attachments.value.filterIndexed { j, _ -> j != i }
    }

    fun addFiles(uris: List<android.net.Uri>) {
        if (uris.isEmpty()) return
        viewModelScope.launch(Dispatchers.IO) {
            val notes = ArrayList<String>()
            for (u in uris) {
                val (name, size) = nameAndSize(u)
                val mime = app.contentResolver.getType(u) ?: ""
                try {
                    if (mime.startsWith("image/")) {
                        _attachments.value = _attachments.value + Attachment(name, image = pictureDataUrl(u))
                        continue
                    }
                    if (size > MAX_FILE_BYTES) { notes.add("$name is ${size / 1024} KB: files over ${MAX_FILE_BYTES / 1024} KB are not attached."); continue }
                    val bytes = app.contentResolver.openInputStream(u)?.use { it.readNBytesCompat(MAX_FILE_BYTES + 1) }
                    if (bytes == null) { notes.add("Could not read $name."); continue }
                    if (bytes.size > MAX_FILE_BYTES) { notes.add("$name is over ${MAX_FILE_BYTES / 1024} KB: not attached."); continue }
                    val text = String(bytes, Charsets.UTF_8)
                    if (text.contains('\u0000')) { notes.add("$name is a binary file: only pictures, text and code can be attached."); continue }
                    val total = _attachments.value.sumOf { it.text.length } + text.length
                    if (total > MAX_ATTACH_CHARS) { notes.add("$name would make the attachments over ${MAX_ATTACH_CHARS / 1000}k characters: not attached."); continue }
                    _attachments.value = _attachments.value + Attachment(name, text = text)
                } catch (e: Exception) {
                    notes.add("Could not read $name: ${e.message}")
                }
            }
            _error.value = if (notes.isEmpty()) null else notes.joinToString(" ")
        }
    }

    private fun nameAndSize(u: android.net.Uri): Pair<String, Long> {
        var name = u.lastPathSegment ?: "file"
        var size = -1L
        try {
            app.contentResolver.query(u, null, null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val ni = c.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME)
                    val si = c.getColumnIndex(android.provider.OpenableColumns.SIZE)
                    if (ni >= 0 && !c.isNull(ni)) name = c.getString(ni)
                    if (si >= 0 && !c.isNull(si)) size = c.getLong(si)
                }
            }
        } catch (_: Exception) {
        }
        return name to size
    }

    private fun java.io.InputStream.readNBytesCompat(max: Int): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        val buf = ByteArray(16 * 1024)
        while (out.size() < max) {
            val n = read(buf, 0, minOf(buf.size, max - out.size()))
            if (n < 0) break
            out.write(buf, 0, n)
        }
        return out.toByteArray()
    }

    /** A picked picture as the page sends one (shrinkImage): decoded at a reduced sample size first
     *  (a phone photo can be 50-200 megapixels), turned upright from its EXIF orientation, scaled
     *  to pictureSize over white, JPEG at 92. */
    private fun pictureDataUrl(u: android.net.Uri): String {
        val cr = app.contentResolver
        val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        cr.openInputStream(u)?.use { android.graphics.BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth.toLong() * bounds.outHeight / (sample.toLong() * sample) > 4L * MAX_PICTURE_PIXELS) sample *= 2
        val raw = cr.openInputStream(u)?.use {
            android.graphics.BitmapFactory.decodeStream(it, null, android.graphics.BitmapFactory.Options().apply { inSampleSize = sample })
        } ?: throw IllegalArgumentException("not a picture this phone can read")
        val rot = try {
            cr.openInputStream(u)?.use {
                when (android.media.ExifInterface(it).getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 1)) {
                    android.media.ExifInterface.ORIENTATION_ROTATE_90 -> 90
                    android.media.ExifInterface.ORIENTATION_ROTATE_180 -> 180
                    android.media.ExifInterface.ORIENTATION_ROTATE_270 -> 270
                    else -> 0
                }
            } ?: 0
        } catch (_: Exception) { 0 }
        val upright = if (rot == 0) raw else android.graphics.Bitmap.createBitmap(
            raw, 0, 0, raw.width, raw.height, android.graphics.Matrix().apply { postRotate(rot.toFloat()) }, true)
        val (w, h) = pictureSize(upright.width, upright.height)
        val out = android.graphics.Bitmap.createBitmap(w, h, android.graphics.Bitmap.Config.ARGB_8888)
        android.graphics.Canvas(out).apply {
            drawColor(android.graphics.Color.WHITE)
            drawBitmap(upright, null, android.graphics.Rect(0, 0, w, h), android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG))
        }
        val bytes = java.io.ByteArrayOutputStream().use { o -> out.compress(android.graphics.Bitmap.CompressFormat.JPEG, 92, o); o.toByteArray() }
        return "data:image/jpeg;base64," + android.util.Base64.encodeToString(bytes, android.util.Base64.NO_WRAP)
    }

    // ---- live sync: the chat as the PC runs and saves it (events.rs, remote.rs)

    private var syncJob: Job? = null
    @Volatile private var syncGen = 0
    private val reloadLock = Mutex()
    /** Counts the live replies that started, so a reload that was already on its way does not wipe
     *  the beginning of a reply that began streaming meanwhile. */
    @Volatile private var liveSeq = 0

    /** Follow the server's events while the app is on screen (MainScreen starts and stops this
     *  with the app's lifecycle); reconnects after a dropped stream and catches up on connecting. */
    fun startSync() {
        if (syncJob?.isActive == true) return
        // only the newest watcher's events count, even if an older one were still reading (each one appended the live
        // deltas again: the thinking showed every word two or three times)
        val gen = ++syncGen
        syncJob = viewModelScope.launch(Dispatchers.IO) {
            while (isActive) {
                try {
                    refreshState()
                    reloadOpen() // what happened while the app was away or the stream was down
                    api.watchEvents { if (gen == syncGen) onEvent(it) }
                } catch (e: kotlinx.coroutines.CancellationException) {
                    throw e
                } catch (_: Exception) {
                }
                delay(3000)
            }
        }
    }

    fun stopSync() {
        syncGen++
        syncJob?.cancel()
        syncJob = null
        // what happens while nothing is watched is not known: the run seen so far may have ended and another begun
        _facts.update { RunFacts(sending = it.sending) }
    }

    private fun JsonObject.str(k: String): String? = (this[k] as? JsonPrimitive)?.contentOrNull

    private fun onEvent(ev: JsonObject) {
        when (ev.str("kind")) {
            "host" -> _pcOpen.value = (ev["present"] as? JsonPrimitive)?.booleanOrNull == true
            "lagged" -> viewModelScope.launch(Dispatchers.IO) { refreshState(); reloadOpen() }
        }
        if (ev.str("client") == api.clientId) return
        val sid = sessionId ?: return
        when (ev.str("kind")) {
            "session" -> if (ev.str("id") == sid && ev["deleted"] == null) viewModelScope.launch(Dispatchers.IO) { reloadOpen() }
            "run" -> if (ev.str("session") == sid) {
                val moved = ev.str("moved_to")
                if (moved != null) {
                    // the PC rolled the chat over into a new one (its context was full): follow it
                    sessionId = moved
                    _title.value = "Continued chat"
                    _epoch.value = _epoch.value + 1
                    viewModelScope.launch(Dispatchers.IO) { refreshState(); reloadOpen() }
                } else {
                    val running = (ev["running"] as? JsonPrimitive)?.booleanOrNull == true
                    if (running) {
                        _facts.update { if (it.startedAt == 0L) it.copy(startedAt = now()) else it }
                        _busy.value = true
                        watchStatus()
                    } else {
                        _busy.value = false
                        _facts.update { RunFacts(sending = it.sending) }
                        viewModelScope.launch(Dispatchers.IO) { reloadOpen() }
                    }
                }
            }
            "live" -> {
                if (ev.str("session") != sid) return
                when (ev.str("phase")) {
                    "start" -> {
                        liveSeq++
                        _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L
                        _facts.update { it.copy(phase = ReplyPhase.WRITING, engine = null, stopping = false) }
                        _busy.value = true
                        watchStatus()
                    }
                    // the saved turn replaces the live row when the PC saves it, after it has run the reply's tools
                    "end" -> _facts.update { it.copy(phase = ReplyPhase.DONE, engine = null) }
                    else -> {
                        ev.str("reasoning")?.let {
                            if (_thinkingStart.value == 0L) _thinkingStart.value = android.os.SystemClock.elapsedRealtime()
                            _thinking.value = _thinking.value + it
                        }
                        ev.str("content")?.let { _stream.value = _stream.value + it }
                    }
                }
            }
        }
    }

    /** Read the open chat back from the server and show it when it changed (the PC saved a turn). */
    private suspend fun reloadOpen() {
        reloadLock.withLock {
            val sid = sessionId ?: return
            val seq = liveSeq
            val full = try { api.sessionGet(sid).jsonObject } catch (e: Exception) { null } ?: return
            val hist = full["history"]?.jsonArray ?: return
            if (sessionId != sid) return
            val msgs = historyToMsgs(hist)
            val now = _msgs.value
            val same = msgs.size == now.size && msgs.indices.all { turnEquals(msgs[it], now[it]) }
            if (!same) _msgs.value = msgs
            // a page break on the PC saves a new snapshot: its divider shows here too
            val pages = pagesOf(full, msgs.size)
            if (pages != _pages.value) _pages.value = pages
            if (seq == liveSeq) {
                _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L
                _facts.update { if (it.phase == ReplyPhase.DONE) it.copy(phase = ReplyPhase.BETWEEN) else it }
            }
        }
    }

    override fun onCleared() {
        stopSync()
        super.onCleared()
    }

    companion object {
        // The wrapper a tool result is stored with, exactly as the desktop page writes it
        // (ui.rs:3886): the opening tag, the output, the closing tag, each on its own line.
        const val TOOL_OPEN = "<tool_response>"
        const val TOOL_CLOSE = "</tool_response>"
    }
}

class ChatModelFactory(private val api: Api, private val app: Application, private val settings: Settings) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T = ChatModel(api, app, settings) as T
}
