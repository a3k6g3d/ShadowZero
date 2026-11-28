package com.shadowzero.remote

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.*
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import java.util.concurrent.TimeUnit

val JSON = Json { ignoreUnknownKeys = true }
val MEDIA_TYPE = "application/json".toMediaType()
val OK = OkHttpClient.Builder()
    .connectTimeout(10, TimeUnit.SECONDS)
    .readTimeout(0, TimeUnit.MILLISECONDS)
    .build()

/** A short-timeout client to ask "can I reach the PC?" (the chat's client never times out a read). */
private val PROBE = OK.newBuilder()
    .connectTimeout(5, TimeUnit.SECONDS)
    .readTimeout(5, TimeUnit.SECONDS)
    .callTimeout(8, TimeUnit.SECONDS)
    .build()

/**
 * Can the PC be reached, and is it ShadowZero?  GET /pair/status answers 200 to every peer whenever the server runs (/health is 503 while the model loads and 500 after
 * an engine error: the PC is reachable then too), and its JSON has `paired`.  Then /health says what the engine is doing.
 */
suspend fun probeServer(base: String): Probe = withContext(Dispatchers.IO) {
    try {
        val seen = PROBE.newCall(Request.Builder().url("$base/pair/status").get().build()).execute().use { resp ->
            val text = resp.body?.string() ?: ""
            when {
                !resp.isSuccessful -> Probe.Http(resp.code)
                !text.contains("\"paired\"") -> Probe.Other("something answered at that address, but it isn't ShadowZero")
                else -> null
            }
        }
        if (seen != null) return@withContext seen
        val engine = try {
            PROBE.newCall(Request.Builder().url("$base/health").get().build()).execute().use { resp ->
                (JSON.parseToJsonElement(resp.body?.string() ?: "{}") as? JsonObject)?.get("status")?.jsonPrimitive?.contentOrNull
            }
        } catch (e: Exception) {
            null
        }
        Probe.Up(engine)
    } catch (e: Exception) {
        classify(e)
    }
}

/** The live-sync events stream: no read timeout of its own beyond this - the server sends a
 *  `: ping` comment every 15 s on a filtered stream (lib.rs sse_events), so 45 s of silence means
 *  the connection died (Tailscale or a NAT dropped it) and the watcher reconnects. */
private val EVENTS = OK.newBuilder().readTimeout(45, TimeUnit.SECONDS).build()

/** Run a streaming call and read its response with [read] so that cancelling the coroutine closes the connection at once.  A blocking
 *  read never sees the cancellation, and `Job.invokeOnCompletion` only runs once the job has finished - which it cannot while the read
 *  blocks - so before 0.2.3 a stopped events watcher kept reading (the server pings every 15 s) and kept handing events on: each time
 *  the app came back to the screen one more watcher appended every live delta, and the PC's thinking showed as "make make make".  Here
 *  a sibling coroutine waits for the cancellation and cancels the call, which makes the read throw. */
internal suspend fun <T> Call.readCancellable(read: (Response) -> T): T = coroutineScope {
    val call = this@readCancellable
    val closer = launch { try { awaitCancellation() } finally { call.cancel() } }
    try {
        withContext(Dispatchers.IO) { call.execute().use(read) }
    } finally {
        closer.cancel()
    }
}

class Api(var baseUrl: String, var token: String) {

    /** This phone's name in the live-sync events (events.rs): every request carries it as
     *  `X-Shadow-Client`, the server tags the "session" and "live" events it causes with it, and
     *  the event watcher skips its own. */
    val clientId: String = "phone-" + java.lang.Long.toString(System.nanoTime() and 0xffffffffL, 36)

    private fun build(method: String, path: String, body: String? = null, session: String? = null): Request {
        val url = baseUrl.trimEnd('/') + path
        val rb = Request.Builder().url(url)
        if (token.isNotEmpty()) rb.header("Authorization", "Bearer $token")
        rb.header("X-Shadow-Client", clientId)
        // a reply for a saved chat is streamed to the other windows too (lib.rs tee_live)
        session?.let { rb.header("X-Shadow-Session", it) }
        when (method) {
            "GET" -> rb.get()
            "DELETE" -> rb.delete(if (body != null) body.toRequestBody(MEDIA_TYPE) else null)
            "PUT" -> rb.put((body ?: "{}").toRequestBody(MEDIA_TYPE))
            else -> rb.post((body ?: "{}").toRequestBody(MEDIA_TYPE))
        }
        return rb.build()
    }

    suspend fun json(method: String, path: String, body: String? = null): JsonElement =
        withContext(Dispatchers.IO) {
            OK.newCall(build(method, path, body)).execute().use { resp ->
                val text = resp.body!!.string()
                if (!resp.isSuccessful) throw ApiException(resp.code, text)
                if (text.isBlank()) JsonNull else JSON.parseToJsonElement(text)
            }
        }

    suspend fun pair(url: String, pin: String): String {
        baseUrl = url.trimEnd('/')
        val obj = withContext(Dispatchers.IO) {
            OK.newCall(build("POST", "/pair", JSON.encodeToString(JsonObject.serializer(), buildJsonObject { put("pin", pin) })))
                .execute().use { resp ->
                    val text = resp.body!!.string()
                    if (!resp.isSuccessful) throw ApiException(resp.code, text)
                    JSON.parseToJsonElement(text).jsonObject
                }
        }
        token = obj["token"]?.jsonPrimitive?.content ?: throw ApiException(500, "no token in response")
        return token
    }

    suspend fun tools(): JsonElement = json("GET", "/v1/tools")

    suspend fun memoryList(): JsonElement = json("GET", "/v1/memory")

    suspend fun memoryAdd(kind: String, text: String) =
        json("POST", "/v1/memory", JSON.encodeToString(JsonObject.serializer(), buildJsonObject {
            put("kind", kind); put("text", text)
        }))

    /** The server takes the note's id in the path (lib.rs memory_api); `?id=` was refused, so Forget did nothing. */
    suspend fun memoryDelete(id: Long) = json("DELETE", "/v1/memory/$id")

    suspend fun memoryUpdate(id: Long, text: String) =
        json("PUT", "/v1/memory/$id", JSON.encodeToString(JsonObject.serializer(), buildJsonObject { put("text", text) }))

    /** The request for a media file of the PC (`/v1/media/<file>`), with the pairing token. */
    fun mediaRequest(path: String): Request = build("GET", path)

    /** The bytes of a media file, refused above [limit] (a phone cannot hold anything much bigger). */
    suspend fun mediaBytes(path: String, limit: Long = 64L shl 20): ByteArray = withContext(Dispatchers.IO) {
        OK.newCall(mediaRequest(path)).execute().use { resp ->
            if (!resp.isSuccessful) throw ApiException(resp.code, if (resp.code == 404) "the file is not on the PC any more" else "the PC answered ${resp.code}")
            val body = resp.body!!
            if (body.contentLength() > limit) throw ApiException(413, "the file is too large for the phone")
            body.bytes()
        }
    }

    suspend fun enginePark(): JsonElement = json("POST", "/v1/engine/park")
    suspend fun engineResume(): JsonElement = json("POST", "/v1/engine/resume")

    suspend fun sessionsList(): JsonElement = json("GET", "/v1/sessions")
    suspend fun sessionGet(id: String): JsonElement = json("GET", "/v1/sessions/$id")
    suspend fun sessionSave(body: JsonObject): JsonElement =
        json("POST", "/v1/sessions", JSON.encodeToString(JsonObject.serializer(), body))
    suspend fun sessionDelete(id: String) = json("DELETE", "/v1/sessions/$id")
    suspend fun status(): JsonElement = json("GET", "/v1/status")
    suspend fun telemetry(): JsonElement = json("GET", "/v1/telemetry")

    /** The phone as a remote (remote.rs): a message goes to the ShadowZero window open on the PC,
     *  which runs it; the answer is that window's ack ({ok, session, queued?}).  A 409 says the
     *  window is closed or busy with another chat, a 504 that it did not answer. */
    suspend fun remoteSend(body: JsonObject): JsonObject =
        json("POST", "/v1/remote/send", JSON.encodeToString(JsonObject.serializer(), body)).jsonObject
    suspend fun remoteStop(session: String): JsonElement =
        json("POST", "/v1/remote/stop", JSON.encodeToString(JsonObject.serializer(), buildJsonObject { put("session", session) }))
    /** Is a window open on the PC, and is this chat running in it. */
    suspend fun remoteState(session: String?): JsonElement =
        json("GET", "/v1/remote/state" + (session?.let { "?session=$it" } ?: ""))
    suspend fun models(): JsonElement = json("GET", "/v1/models")

    suspend fun projectsList(): JsonElement = json("GET", "/v1/projects")
    suspend fun projectCreate(name: String, description: String): JsonElement =
        json("POST", "/v1/projects", JSON.encodeToString(JsonObject.serializer(), buildJsonObject {
            put("name", name); put("description", description)
        }))
    suspend fun projectDelete(id: String) = json("DELETE", "/v1/projects/$id")

    suspend fun executeTool(name: String, arguments: String, project: String? = null): JsonObject =
        json("POST", "/v1/tools/execute", JSON.encodeToString(JsonObject.serializer(), toolExecuteBody(name, arguments, project))).jsonObject

    /** The body of POST /v1/tools/execute, the same shape the page sends (ui.rs:2943): the call's
     *  name, its arguments as the JSON OBJECT the server hands straight to the tool (lib.rs:1254),
     *  and the chat's project when there is one (the folder the note tools work in).  Sending the
     *  arguments as a string instead - what this app did at first - hides every parameter from the
     *  tool: the server looks `command` up inside that value and finds a string, so the run dies
     *  with "missing required argument 'command'" even though the card showed the right arguments.
     *  Arguments that are not a JSON object go over as null, which the tool reports as its own
     *  missing-argument error instead of silently mis-reading a string. */
    fun toolExecuteBody(name: String, arguments: String, project: String?): JsonObject =
        buildJsonObject {
            put("name", name)
            put(
                "arguments",
                try { JSON.parseToJsonElement(arguments).jsonObject } catch (e: Exception) { JsonNull }
            )
            project?.let { put("project_id", it) }
        }

    /** The body of POST /v1/chat/completions for one agentic step: the messages, the tools when
     *  there are any, and the thinking effort.  Mirrors the page (ui.rs:2980, ui.rs:3557), which
     *  ALWAYS sends both effort keys together - `reasoning_effort` and `chat_template_kwargs.
     *  enable_thinking` - because the server reads the first as a level (lib.rs:1028) and the
     *  second as a plain switch (lib.rs:1023); sending only one of them leaves the other at the
     *  engine's own default, so "off" on its own still lets the model think.  An unknown level
     *  goes over unchanged: the server maps anything it does not know to X-High (lib.rs:1038). */
    fun chatStepBody(messages: JsonArray, tools: JsonElement, effort: String): JsonObject =
        buildJsonObject {
            put("messages", messages)
            put("stream", true)
            if (tools.jsonArray.isNotEmpty()) put("tools", tools)
            put("reasoning_effort", effort)
            put("chat_template_kwargs", buildJsonObject { put("enable_thinking", effort != "off") })
        }

    /** OpenAI-style agentic single step: streams SSE, returns content + reasoning + tool calls +
     *  finish reason.  The engine sends the model's thinking on its own channel as
     *  `reasoning_content` deltas (lib.rs:805), the way the page collects rawThinking (ui.rs:3635)
     *  - and stops sending them at all when the effort is off. */
    suspend fun chatStep(
        messages: JsonArray, tools: JsonElement, effort: String = "medium",
        onText: (String) -> Unit, onReasoning: (String) -> Unit = {}, session: String? = null
    ): ChatStep =
        run {
            val payload = chatStepBody(messages, tools, effort)
            val req = build("POST", "/v1/chat/completions", JSON.encodeToString(JsonObject.serializer(), payload), session)
            // Stop cancels the coroutine: the connection closes then, and the server stops generating
            OK.newCall(req).readCancellable { resp ->
                if (!resp.isSuccessful) throw ApiException(resp.code, resp.body!!.string())
                val content = StringBuilder()
                val reasoning = StringBuilder()
                val calls = mutableMapOf<Int, ArrayBuilder>()
                var finish: String? = null
                val reader = resp.body!!.source()
                while (true) {
                    val line = reader.readUtf8Line() ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.substring(5).trim()
                    if (data == "[DONE]") break
                    val ev = JSON.parseToJsonElement(data).jsonObject
                    val choice = ev["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: continue
                    val delta = choice["delta"]?.jsonObject ?: continue
                    delta["content"]?.jsonPrimitive?.contentOrNull?.let {
                        content.append(it)
                        onText(it)
                    }
                    delta["reasoning_content"]?.jsonPrimitive?.contentOrNull?.let {
                        reasoning.append(it)
                        onReasoning(it)
                    }
                    delta["tool_calls"]?.jsonArray?.forEach { tc ->
                        val t = tc.jsonObject
                        val idx = t["index"]?.jsonPrimitive?.int ?: 0
                        val b = calls.getOrPut(idx) { ArrayBuilder() }
                        t["id"]?.jsonPrimitive?.contentOrNull?.let { b.id = it }
                        t["function"]?.jsonObject?.let { f ->
                            f["name"]?.jsonPrimitive?.contentOrNull?.let { b.name += it }
                            f["arguments"]?.jsonPrimitive?.contentOrNull?.let { b.args += it }
                        }
                    }
                    choice["finish_reason"]?.jsonPrimitive?.contentOrNull?.let { finish = it }
                }
                ChatStep(content.toString(), reasoning.toString(),
                    calls.values.map { ToolCallOut(it.id, it.name, it.args) }, finish)
            }
        }

    /** Follow `/v1/events?kinds=session,live` until the stream ends, fails or the coroutine is
     *  cancelled, handing each event to [onEvent]; the caller reconnects. */
    suspend fun watchEvents(onEvent: (JsonObject) -> Unit) = watchEventsOf(EVENTS.newCall(build("GET", "/v1/events?kinds=session,live,run,host")), onEvent)

    class ArrayBuilder { var id: String = "call_" + System.nanoTime(); var name: String = ""; var args: String = "" }
}

private val DONE_EVENT = JsonObject(emptyMap())

/** Read an events stream until it ends, fails or the coroutine is cancelled (the connection closes then: [readCancellable]). */
internal suspend fun watchEventsOf(call: Call, onEvent: (JsonObject) -> Unit) = call.readCancellable { resp ->
    if (!resp.isSuccessful) throw ApiException(resp.code, resp.body?.string() ?: "")
    val src = resp.body!!.source()
    while (true) {
        val line = src.readUtf8Line() ?: break
        val ev = parseEventLine(line) ?: continue
        if (ev === DONE_EVENT) break
        onEvent(ev)
    }
}

/** One line of the events stream as an event: null for a comment (`: ping`), a blank line or
 *  junk; [DONE_EVENT] for the end marker. */
internal fun parseEventLine(line: String): JsonObject? {
    if (!line.startsWith("data:")) return null
    val d = line.substring(5).trim()
    if (d == "[DONE]") return DONE_EVENT
    return try { JSON.parseToJsonElement(d) as? JsonObject } catch (e: Exception) { null }
}

class ApiException(val code: Int, override val message: String) : Exception(message)

data class ToolCallOut(val id: String, val name: String, val arguments: String)
data class ChatStep(val content: String, val reasoning: String, val toolCalls: List<ToolCallOut>, val finishReason: String?)
