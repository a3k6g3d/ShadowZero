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

data class ToolCard(val name: String, val args: String, var state: String = "waiting", var output: String = "")

/** Drives one client-side tool loop against shadowzero-serve, the way the embedded UI does. */
class ChatModel(private val api: Api, private val app: Application, private val settings: Settings) : ViewModel() {

    private val _msgs = MutableStateFlow<List<Msg>>(emptyList())
    val msgs: StateFlow<List<Msg>> = _msgs
    private val _stream = MutableStateFlow("")
    val stream: StateFlow<String> = _stream
    /** The model's live thinking for the step being generated now (the reasoning_content
     *  deltas), and when it began - the live "Thinking..." card reads these, the way the page's
     *  think block follows rawThinking (ui.rs:3635). */
    private val _thinking = MutableStateFlow("")
    val thinking: StateFlow<String> = _thinking
    private val _thinkingStart = MutableStateFlow(0L)
    val thinkingStart: StateFlow<Long> = _thinkingStart
    private val _cards = MutableStateFlow<List<ToolCard>>(emptyList())
    val cards: StateFlow<List<ToolCard>> = _cards
    private val _busy = MutableStateFlow(false)
    val busy: StateFlow<Boolean> = _busy
    private val _awaiting = MutableStateFlow(false)
    val awaiting: StateFlow<Boolean> = _awaiting
    private val _error = MutableStateFlow<String?>(null)
    val error: StateFlow<String?> = _error
    private val _title = MutableStateFlow("New chat")
    val title: StateFlow<String> = _title
    /** Which chat is open right now.  Changes only when a chat is OPENED (a new one, a saved
     *  session, a history handed over), never when the first reply is saved and gives the chat
     *  its real title - so the screen can scroll to the newest message on opening a chat without
     *  yanking the view down out of what the user is reading when a run finishes. */
    private val _epoch = MutableStateFlow(0)
    val epoch: StateFlow<Int> = _epoch
    /** The thinking effort sent with every request: off / low / medium / high / xhigh, read back
     *  from Settings - the page keeps the same choice in localStorage 'shadow_effort' (ui.rs:1779)
     *  and defaults to medium, so the phone starts on medium too. */
    /** What a run is doing right now when nothing is streaming: sending, reading the chat (with
     *  the PC's progress), running a tool, saving.  Empty while words stream or nothing runs. */
    private val _status = MutableStateFlow("")
    val status: StateFlow<String> = _status
    /** Files picked with the attach button, sent with the next message. */
    private val _attachments = MutableStateFlow<List<Attachment>>(emptyList())
    val attachments: StateFlow<List<Attachment>> = _attachments
    private val _effort = MutableStateFlow("medium")
    val effort: StateFlow<String> = _effort
    /** Change the effort for the next step and remember it for the next start of the app. */
    fun setEffort(level: String) {
        _effort.value = level
        viewModelScope.launch { settings.setEffort(level) }
    }
    init {
        viewModelScope.launch { settings.effort.collect { _effort.value = it } }
    }

    private var sessionId: String? = null
    private var projectId: String? = null
    private var runJob: Job? = null
    private var pending: List<ToolCard> = emptyList()
    private var lastRaw = ""
    private var lastReasoning = ""
    private var lastThinkingFor = 0.0
    private var approved: MutableSet<String> = mutableSetOf()

    fun send(text: String) {
        if (_busy.value) return
        val atts = _attachments.value
        if (text.isNotBlank() || atts.isNotEmpty()) {
            _msgs.value = _msgs.value + withAttachments(text, atts)
            _attachments.value = emptyList()
        }
        _error.value = null
        _awaiting.value = false
        startRun()
    }

    /** Run the tool cards the user approved or denied, then let the model continue.  Every card
     *  the model asked for must get a tool message back (the reply's tool_calls need their
     *  answers), so this runs the whole pending set: exec denies the ones the user denied and
     *  executes the rest (the auto-approved and the ones the user approved). */
    fun runTools() {
        if (_busy.value) return
        val all = pending
        if (all.isEmpty()) return
        _error.value = null
        _awaiting.value = false
        _busy.value = true
        ChatRunService.start(app)
        runJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                // the thinking this turn spent is kept with it (the page folds its own think
                // block into the turn); the manual approve path uses what loop() recorded
                _msgs.value = _msgs.value + Msg("assistant", withCallXml(lastRaw, pending.map { it.name to it.args }), sig(pending), lastReasoning, lastThinkingFor)
                val outs = all.map { exec(it) }
                _msgs.value = _msgs.value + outs
                persist()
                loop()
                persist()
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                _error.value = explain(e)
            } finally {
                _busy.value = false; _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L
                _status.value = ""
                ChatRunService.stop(app)
            }
        }
    }

    /** True when every tool the model asked for has been decided (approved, denied, auto or
     *  already approved) - the Run button is enabled only then, so the user cannot run a set
     *  they have not finished with. */
    fun canRunTools(): Boolean = pending.isNotEmpty() &&
        pending.all { it.state != "waiting" || approved.contains(it.name) || it.name in AUTO_TOOLS }

    fun approve(card: ToolCard) {
        approved.add(card.name)
        _cards.value = _cards.value.map { if (it === card) it.copy(state = "approved") else it }
        pending = _cards.value
    }

    fun deny(card: ToolCard) {
        _cards.value = _cards.value.map { if (it === card) it.copy(state = "denied") else it }
        pending = _cards.value
    }

    fun approveAll() {
        pending.forEach { approved.add(it.name) }
        _cards.value = _cards.value.map { if (it.state == "waiting") it.copy(state = "approved") else it }
        pending = _cards.value
    }

    fun stop() {
        runJob?.cancel()
        _busy.value = false; _awaiting.value = false; _stream.value = ""; _status.value = ""
        _thinking.value = ""; _thinkingStart.value = 0L
        ChatRunService.stop(app)
    }

    /** A failed call as a sentence (a connection that did not work says what to do about it). */
    private fun explain(e: Exception): String = explainFailure(api.baseUrl, e, vpnActive(app))

    fun newChat(project: String? = null) {
        stop()
        _msgs.value = emptyList(); _cards.value = emptyList(); pending = emptyList()
        _thinking.value = ""; _thinkingStart.value = 0L
        sessionId = null; projectId = project; _title.value = "New chat"
        _epoch.value = _epoch.value + 1
    }

    /** Open an existing saved session (from the Projects tab) so the user can keep it going. */
    suspend fun openSession(id: String, title: String?, project: String?) {
        stop()
        try {
            val full = api.sessionGet(id).jsonObject
            val hist = full["history"]?.jsonArray ?: buildJsonArray {}
            _msgs.value = historyToMsgs(hist)
            _cards.value = emptyList(); pending = emptyList()
            _title.value = title ?: "Chat"
            _epoch.value = _epoch.value + 1
            // the id and the project go with the opened chat: without them the next persist()
            // (line 329) posts the history with no id, the server gives it a new one, and the
            // phone has forked a copy - the PC page keeps talking to its own, and the two
            // windows show two conversations that used to be one (the user saw exactly that:
            // this conversation saved as c1a205c03b2f4 and c1a205ed117f7, same 127 messages
            // then different tails)
            sessionId = id
            projectId = project
        } catch (e: Exception) {
            _error.value = explain(e)
        }
    }

    fun loadHistory(history: JsonArray) {
        stop()
        _msgs.value = historyToMsgs(history)
        _cards.value = emptyList(); pending = emptyList()
        _epoch.value = _epoch.value + 1
    }

    fun setSession(id: String?, title: String?) {
        sessionId = id
        if (!title.isNullOrBlank()) _title.value = title
    }

    private fun startRun() {
        _busy.value = true
        ChatRunService.start(app)
        runJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                // save the question first: a new chat gets its id (the reply's live events carry
                // it) and the PC page showing this chat sees the question at once
                persist()
                loop()
                persist()
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                _error.value = explain(e)
            } finally {
                _busy.value = false; _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L
                _status.value = ""
                ChatRunService.stop(app)
            }
        }
    }

    private suspend fun loop() {
        val tools = try { api.tools().jsonArray } catch (e: Exception) { buildJsonArray {} }
        var steps = 0
        while (steps < 12) {
            steps++
            _stream.value = ""
            // a fresh step starts fresh thinking; the live card follows the reasoning_content
            // deltas the server sends (lib.rs:805), the way the page collects rawThinking
            _thinking.value = ""; _thinkingStart.value = 0L
            _cards.value = emptyList()
            var thinkStart = 0L
            var thinkEnd = 0L
            // until the first word arrives, say what the PC is doing (a long chat is read for a
            // minute or more first, and the phone used to show nothing at all meanwhile)
            var started = false
            _status.value = "Sending..."
            val watch = viewModelScope.launch(Dispatchers.IO) {
                while (isActive && !started) {
                    delay(1000)
                    try {
                        val p = api.telemetry().jsonObject["process"]?.jsonObject ?: continue
                        fun n(k: String) = p[k]?.jsonPrimitive?.longOrNull ?: 0L
                        val busy = p["busy"]?.jsonPrimitive?.booleanOrNull == true
                        if (!started) _status.value = readingStatus(busy, n("prefill_done"), n("prefill_total"), n("queued").toInt())
                    } catch (e: kotlinx.coroutines.CancellationException) {
                        throw e
                    } catch (_: Exception) {
                    }
                }
            }
            val step = try { api.chatStep(historyForModel(), tools, _effort.value, session = sessionId,
                onText = { c ->
                    if (!started) { started = true; _status.value = "" }
                    _stream.value = _stream.value + c
                    if (thinkStart != 0L && thinkEnd == 0L) thinkEnd = android.os.SystemClock.elapsedRealtime()
                },
                onReasoning = { r ->
                    if (!started) { started = true; _status.value = "" }
                    if (thinkStart == 0L) {
                        thinkStart = android.os.SystemClock.elapsedRealtime()
                        _thinkingStart.value = thinkStart
                    }
                    _thinking.value = _thinking.value + r
                }) } finally { started = true; watch.cancel(); _status.value = "" }
            _stream.value = ""
            _thinking.value = ""
            _thinkingStart.value = 0L
            val thinkFor = if (thinkStart != 0L)
                ((if (thinkEnd != 0L) thinkEnd else android.os.SystemClock.elapsedRealtime()) - thinkStart) / 1000.0
            else 0.0
            lastRaw = step.content
            lastReasoning = step.reasoning
            lastThinkingFor = thinkFor
            val calls = step.toolCalls
            if (calls.isEmpty()) {
                if (step.content.isNotBlank() || step.reasoning.isNotBlank())
                    _msgs.value = _msgs.value + Msg("assistant", withCallXml(step.content, calls.map { it.name to it.arguments }), "", step.reasoning, thinkFor)
                return
            }
            pending = calls.map { ToolCard(it.name, it.arguments) }
            _cards.value = pending
            val auto = pending.filter { approved.contains(it.name) || it.name in AUTO_TOOLS }
            if (auto.size != pending.size) {
                _awaiting.value = true
                _error.value = "Shadow wants to run ${pending.size - auto.size} tool(s); approve or deny them, then press Run."
                _busy.value = false
                ChatRunService.stop(app)
                return
            }
            _msgs.value = _msgs.value + Msg("assistant", withCallXml(step.content, calls.map { it.name to it.arguments }), sig(pending), step.reasoning, thinkFor)
            val outs = pending.map { exec(it) }
            _msgs.value = _msgs.value + outs
            // each step is saved as it lands, so the PC page following this chat shows the tool
            // results now rather than when the whole run ends
            persist()
        }
        _error.value = "stopped after 12 tool steps"
    }

    private suspend fun exec(card: ToolCard): Msg {
        _status.value = "Running ${card.name}..."
        _cards.value = _cards.value.map { if (it === card) it.copy(state = "running") else it }
        pending = _cards.value
        val out = if (card.state == "denied") {
            "$TOOL_OPEN\nuser denied this tool; it did not run.\n$TOOL_CLOSE"
        } else {
            try {
                val r = api.executeTool(card.name, card.args, projectId)
                val txt = r["output"]?.jsonPrimitive?.contentOrNull ?: ""
                val isErr = r["is_error"]?.jsonPrimitive?.booleanOrNull == true
                card.state = if (isErr) "error" else "done"
                card.output = txt.take(4000)
                "$TOOL_OPEN\n$txt\n$TOOL_CLOSE"
            } catch (e: Exception) {
                card.state = "error"; card.output = "${e.message}"
                "$TOOL_OPEN\nerror: ${e.message}\n$TOOL_CLOSE"
            }
        }
        _cards.value = _cards.value.map { if (it === card) it.copy(state = card.state, output = card.output) else it }
        pending = _cards.value
        _status.value = ""
        return Msg("tool", out)
    }

    private fun sig(cards: List<ToolCard>): String =
        cards.joinToString("\n") { "${it.state} ${it.name} ${it.args}" }

    private suspend fun historyForModel(): JsonArray = buildJsonArray {
        add(buildJsonObject { put("role", "system"); put("content", systemPrompt()) })
        _msgs.value.forEach { m ->
            add(buildJsonObject { put("role", m.role); put("content", contentJson(m)) })
        }
    }

    private suspend fun systemPrompt(): String = buildString {
        appendLine("You are Shadow, a direct, accurate AI assistant running locally on Windows. " +
            "Keep answers as concise as the question allows, state clearly when unsure, and adopt any task role the user requests.")
        appendLine("## Action & Tool Rules")
        appendLine("- Act, don't describe: when asked to inspect, test or modify files, execute the tools directly rather than explaining what you would do.")
        appendLine("- Local tools: read_file, glob, grep, search, edit_file, write_file, cmd (PowerShell) and any mcp__ tools given.")
        appendLine("- Web access: use web_search and web_fetch for anything current or uncertain (and cite the page).")
        append("When asked to look at, test or change code, use the tools instead of just describing them. Work in small steps and give a clear final answer.")
        try {
            val mem = api.memoryList().jsonArray
            if (mem.isNotEmpty()) {
                appendLine("\n\nWhat you remember about the user (use it naturally, ignore what does not apply):")
                mem.forEach { n ->
                    val o = n.jsonObject
                    val kind = o["kind"]?.jsonPrimitive?.contentOrNull ?: "user"
                    val text = o["text"]?.jsonPrimitive?.contentOrNull ?: ""
                    appendLine("- [$kind] $text")
                }
            }
        } catch (_: Exception) {
        }
    }

    private suspend fun persist() {
        val phone = _msgs.value
        if (phone.isEmpty()) return
        val shown = _busy.value
        if (shown) _status.value = "Saving the chat..."
        try { persistNow(phone) } finally { if (shown) _status.value = "" }
    }

    private suspend fun persistNow(phone: List<Msg>) {
        val sid = sessionId
        // refetch the server's copy of this session so the phone merges its own new turns INTO it
        // instead of overwriting it with its in-memory history (what made the two windows clobber
        // each other).  A GET that fails - a brand-new chat has no id yet, or the network dropped -
        // falls back to posting the phone's whole history, the old behaviour.
        val serverRaw = sid?.let {
            try { api.sessionGet(it).jsonObject["history"]?.jsonArray } catch (e: Exception) { null }
        }
        val (hist, k) = if (serverRaw != null) mergeHistories(serverRaw, phone)
                        else historyJson(phone) to phone.size
        try {
            // the server held turns past what the phone had (the PC page chatted in this session
            // while the phone was quiet): adopt the merged conversation so the phone's view matches
            // what is now saved, rather than carrying a shorter one forward and re-adding turns
            if (serverRaw != null && k < serverRaw.size) {
                _msgs.value = historyToMsgs(hist)
                _epoch.value = _epoch.value + 1
            }
            val body = buildJsonObject {
                put("history", hist)
                sid?.let { put("id", it) }
                projectId?.let { put("project_id", it) }
            }
            val resp = api.sessionSave(body).jsonObject
            sessionId = resp["id"]?.jsonPrimitive?.contentOrNull ?: sessionId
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
                        ?: run { notes.add("Could not read $name."); null } ?: continue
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

    // ---- live sync: the chat the PC page (or another phone) is talking in shows here as it happens.
    // The server pushes {"kind":"session"} when a saved chat is written and {"kind":"live"} pieces
    // of a reply while it is generated (events.rs); the page does the same with this phone's turns.

    private var syncJob: Job? = null
    private val reloadLock = Mutex()
    /** Counts the live replies that started, so a reload that was already on its way does not wipe
     *  the beginning of a reply that began streaming meanwhile. */
    @Volatile private var liveSeq = 0

    /** Follow the server's events while the app is on screen (MainScreen starts and stops this
     *  with the app's lifecycle); reconnects after a dropped stream and catches up on connecting. */
    fun startSync() {
        if (syncJob?.isActive == true) return
        syncJob = viewModelScope.launch(Dispatchers.IO) {
            while (isActive) {
                try {
                    reloadOpen() // what happened while the app was away or the stream was down
                    api.watchEvents { onEvent(it) }
                } catch (e: kotlinx.coroutines.CancellationException) {
                    throw e
                } catch (_: Exception) {
                }
                delay(3000)
            }
        }
    }

    fun stopSync() {
        syncJob?.cancel()
        syncJob = null
    }

    private fun JsonObject.str(k: String): String? = (this[k] as? JsonPrimitive)?.contentOrNull

    private fun onEvent(ev: JsonObject) {
        if (ev.str("client") == api.clientId) return
        val sid = sessionId ?: return
        when (ev.str("kind")) {
            "session" -> if (ev.str("id") == sid && ev["deleted"] == null) viewModelScope.launch(Dispatchers.IO) { reloadOpen() }
            "lagged" -> viewModelScope.launch(Dispatchers.IO) { reloadOpen() }
            "live" -> {
                // the phone's own run draws its own reply; only another window's is drawn here
                if (ev.str("session") != sid || _busy.value || _awaiting.value) return
                when (ev.str("phase")) {
                    "start" -> {
                        liveSeq++
                        _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L
                    }
                    "end" -> {} // the saved turn replaces the live row when that window saves it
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

    /** Read the open chat back from the server and show it when it changed (another window saved a
     *  turn in it).  Never while this phone is running or waiting on a tool approval: then its own
     *  merge-on-save (persist) brings the other window's turns in. */
    private suspend fun reloadOpen() {
        reloadLock.withLock {
            val sid = sessionId ?: return
            if (_busy.value || _awaiting.value) return
            val seq = liveSeq
            val hist = try { api.sessionGet(sid).jsonObject["history"]?.jsonArray } catch (e: Exception) { null } ?: return
            if (sessionId != sid || _busy.value || _awaiting.value) return
            val msgs = historyToMsgs(hist)
            val now = _msgs.value
            val same = msgs.size == now.size && msgs.indices.all { turnEquals(msgs[it], now[it]) }
            if (!same) _msgs.value = msgs
            if (seq == liveSeq) { _stream.value = ""; _thinking.value = ""; _thinkingStart.value = 0L }
        }
    }

    override fun onCleared() {
        stopSync()
        super.onCleared()
    }

    companion object {
        val AUTO_TOOLS = setOf(
            "web_search", "web_fetch", "read_file", "glob", "grep", "search", "recall",
            "memory_list", "memory_save", "memory_forget", "notes", "finish"
        )
        // The wrapper a tool result is stored with, exactly as the desktop page writes it
        // (ui.rs:3886): the opening tag, the output, the closing tag, each on its own line.
        // These tags are plain bytes - the wire format has no zero-width characters in it.
        const val TOOL_OPEN = "<tool_response>"
        const val TOOL_CLOSE = "</tool_response>"
    }
}

class ChatModelFactory(private val api: Api, private val app: Application, private val settings: Settings) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T = ChatModel(api, app, settings) as T
}
