@file:OptIn(ExperimentalFoundationApi::class)

package com.shadowzero.remote

import android.widget.Toast
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Build
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import kotlinx.serialization.json.*

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ChatScreen(model: ChatModel, mod: Modifier) {
    val scope = rememberCoroutineScope()
    val msgs by model.msgs.collectAsState()
    val stream by model.stream.collectAsState()
    val thinking by model.thinking.collectAsState()
    val cards by model.cards.collectAsState()
    val busy by model.busy.collectAsState()
    val err by model.error.collectAsState()
    val awaiting by model.awaiting.collectAsState()
    val status by model.status.collectAsState()
    val atts by model.attachments.collectAsState()
    // the attach button: the system picker, several files at once (pictures, text and code)
    val pick = androidx.activity.compose.rememberLauncherForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.GetMultipleContents()
    ) { uris -> model.addFiles(uris) }
    var input by remember { mutableStateOf(TextFieldValue("")) }
    val listState = rememberLazyListState()
    val imeVisible = WindowInsets.isImeVisible
    val epoch by model.epoch.collectAsState()
    // what is shown: unwrapped tool results, prose plus a line per call, a run of consecutive
    // steps folded into one group (ChatRender, like the desktop page)
    val rendered = remember(msgs) { groupToolSteps(msgs.flatMap { renderMessage(it) }) }
    val prose = stripToolCalls(stream)
    val calling = streamingCallName(stream)
    // the live row shows the thinking on its own too, so a turn that is only thinking is drawn
    val live = (stream.isNotEmpty() && (prose.isNotBlank() || calling.isNotEmpty())) || thinking.isNotBlank()
    // the rows on screen right now: the rendered messages, the live streaming row when there is
    // one, the tool cards and the error line - exactly the LazyColumn's item count
    val total = rendered.size + (if (live) 1 else 0) + cards.size + (if (err != null) 1 else 0)
    val last = total - 1
    // follow the newest answer only while its bottom is on screen.  The watcher judges that when
    // the VIEWPORT moves (the user scrolls), not when rows are added or grow taller as a reply
    // streams, so scrolling up to read earlier messages - or up inside one long reply taller than
    // the screen - is not yanked back down halfway through it; returning to the bottom picks the
    // follow-up back up.  A row taller than the screen reaches below the viewport until the user
    // scrolls to its end, which is why the check reads the newest row's bottom edge and not just
    // its index: a long answer is ONE row, so its index never changes while the user scrolls in it.
    var stick by remember { mutableStateOf(true) }
    LaunchedEffect(listState) {
        snapshotFlow { listState.firstVisibleItemIndex to listState.firstVisibleItemScrollOffset }
            .distinctUntilChanged()
            .collect {
                val info = listState.layoutInfo
                val newest = info.visibleItemsInfo.lastOrNull()
                stick = atBottomOf(
                    info.totalItemsCount,
                    newest?.index ?: -1,
                    (newest?.offset ?: 0) + (newest?.size ?: 0),
                    info.viewportEndOffset - info.viewportStartOffset
                )
            }
    }
    // opening a new chat or a saved session always starts at its newest message: the key is the
    // epoch, which moves only when a chat is OPENED - not when the first reply is saved and gives
    // the chat its real title, which used to yank the view back down out of what was being read
    LaunchedEffect(epoch) {
        stick = true
        if (last >= 0) listState.scrollToItem(last, 1_000_000)
    }
    // your own message always brings the view back down to the newest row, wherever the reading
    // was (the way every chat app behaves), and the follow-up picks up from there as the answer
    LaunchedEffect(msgs.size) {
        if (msgs.lastOrNull()?.role == "user") {
            stick = true
            if (last >= 0) listState.scrollToItem(last, 1_000_000)
        }
    }
    // the keyboard opening always reveals the composer (the user just tapped it to send), so it
    // scrolls wherever the reading was; new content only pulls the view down while following
    LaunchedEffect(imeVisible) { if (imeVisible && last >= 0) listState.scrollToItem(last, 1_000_000) }
    LaunchedEffect(total, stream, thinking, err) {
        if (stick && last >= 0) listState.scrollToItem(last, 1_000_000)
    }

    Column(mod) {
        LazyColumn(
            state = listState,
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(horizontal = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            items(rendered.size) { i ->
                when (val it = rendered[i]) {
                    is RenderItem.Text -> Bubble(
                        it.who, it.text,
                        bg = if (it.who == "You") MaterialTheme.colorScheme.primaryContainer
                        else MaterialTheme.colorScheme.surfaceVariant
                    )
                    is RenderItem.Thinking -> ThinkingCard(it.text, it.forSecs, false)
                    is RenderItem.ToolCall -> ToolCallLine(it.name, it.args)
                    is RenderItem.ToolResult -> ToolResultCard(it.text, it.error)
                    is RenderItem.ToolGroup -> ToolGroupCard(it.header, it.steps, it.failed)
                }
            }
            if (live) {
                item {
                    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
                        // the live thinking card folds away on its own once the answer starts
                        // streaming, the way the page closes its think block (ui.rs:3643)
                        if (thinking.isNotBlank()) ThinkingCard(thinking, 0.0, stream.isEmpty())
                        if (prose.isNotBlank()) Bubble("Shadow", prose, bg = MaterialTheme.colorScheme.secondaryContainer)
                        if (calling.isNotEmpty()) ToolCallLine(calling, "the call is still being written")
                    }
                }
            }
            cards.forEach { c ->
                item {
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(10.dp), Arrangement.spacedBy(4.dp)) {
                            Text("${c.state}  ${c.name}", style = MaterialTheme.typography.titleSmall)
                            Text(c.args, fontFamily = FontFamily.Monospace)
                            if (c.output.isNotEmpty()) {
                                Text(c.output, fontFamily = FontFamily.Monospace)
                            }
                            if (c.state == "waiting" || c.state == "approved" || c.state == "denied") {
                                Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Button(
                                        onClick = { model.approve(c) },
                                        enabled = !busy,
                                        colors = ButtonDefaults.buttonColors(
                                            containerColor = if (c.state == "approved")
                                                MaterialTheme.colorScheme.primary
                                            else MaterialTheme.colorScheme.surfaceVariant,
                                            contentColor = if (c.state == "approved")
                                                MaterialTheme.colorScheme.onPrimary
                                            else MaterialTheme.colorScheme.onSurface
                                        )
                                    ) { Text("Approve") }
                                    OutlinedButton(
                                        onClick = { model.deny(c) },
                                        enabled = !busy,
                                        colors = ButtonDefaults.outlinedButtonColors(
                                            contentColor = if (c.state == "denied")
                                                MaterialTheme.colorScheme.error
                                            else MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    ) { Text("Deny") }
                                }
                            }
                        }
                    }
                }
            }
            err?.let { item { Text(it, color = MaterialTheme.colorScheme.error) } }
        }
        // while a run is going and no words are streaming, say what it is doing: sending, the PC
        // reading the chat (with its progress), running a tool, saving - the phone used to show
        // nothing at all for the minute a long chat takes to read
        if (busy && !(live && status.isEmpty())) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                Text(status.ifEmpty { "Working..." }, style = MaterialTheme.typography.bodyMedium)
            }
        }
        if (awaiting) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.secondaryContainer, RoundedCornerShape(topStart = 12.dp, topEnd = 12.dp))
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    "Shadow wants to run ${cards.count { it.state == "waiting" }} tool(s)",
                    style = MaterialTheme.typography.titleSmall,
                    modifier = Modifier.weight(1f)
                )
                Button(
                    onClick = { model.approveAll() },
                    enabled = !busy && cards.any { it.state == "waiting" }
                ) { Text("Approve all") }
                Button(
                    onClick = { model.runTools() },
                    enabled = !busy && model.canRunTools()
                ) { Text("Run tools") }
            }
        }
        // the thinking-effort picker, the same five levels the desktop page offers beside its
        // composer (ui.rs:1596-1649); picking one is remembered and used for the next step.
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f)) { EffortPicker(model) }
            // a new chat is its own button now (it used to be the + beside Send, where it read as
            // "attach" - and tapping it mid-run stopped the run); off while a run is going
            TextButton(onClick = { model.newChat() }, enabled = !busy) { Text("New chat") }
        }
        if (atts.isNotEmpty()) {
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                atts.forEachIndexed { i, a ->
                    InputChip(
                        selected = false,
                        onClick = { model.removeAttachment(i) },
                        label = { Text((if (a.image.isNotEmpty()) "🖼 " else "📎 ") + a.name, maxLines = 1) },
                        trailingIcon = { Text("✕") }
                    )
                }
            }
        }
        Row(
            Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            IconButton(onClick = { pick.launch("*/*") }, enabled = !busy) { Icon(Icons.Default.Add, "Attach files") }
            OutlinedTextField(
                value = input, onValueChange = { input = it },
                modifier = Modifier.weight(1f), placeholder = { Text("Ask Shadow...") },
                maxLines = 4
            )
            if (busy) {
                OutlinedButton(onClick = { model.stop() }) { Text("Stop") }
            } else {
                Button(onClick = {
                    val t = input.text; input = TextFieldValue("")
                    model.send(t)
                }) { Text("Send") }
            }
        }
    }
}

/** The thinking-effort dropdown: a caption naming the current level, opening the page's five
 *  choices with their titles and descriptions (ChatRender.effortTitle/effortDesc), the tick on
 *  the one in use.  Picking one sends that level from the next step on and saves it, the way
 *  selectEffort() on the page saves localStorage 'shadow_effort' (ui.rs:2444). */
@Composable
fun EffortPicker(model: ChatModel) {
    val level by model.effort.collectAsState()
    var open by remember { mutableStateOf(false) }
    Box(Modifier.fillMaxWidth().padding(horizontal = 8.dp)) {
        TextButton(
            onClick = { open = true },
            modifier = Modifier.fillMaxWidth()
        ) {
            Text(effortLabel(level), style = MaterialTheme.typography.labelLarge)
            Spacer(Modifier.width(6.dp))
            Text("▾", style = MaterialTheme.typography.labelLarge)
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            for (l in EFFORT_LEVELS) {
                DropdownMenuItem(
                    text = {
                        Column {
                            Text(effortTitle(l), style = MaterialTheme.typography.titleSmall)
                            Text(effortDesc(l), style = MaterialTheme.typography.bodySmall)
                        }
                    },
                    trailingIcon = { if (l == level) Text("✓") },
                    onClick = { model.setEffort(l); open = false }
                )
            }
        }
    }
}

@Composable
fun Bubble(who: String, text: String, bg: androidx.compose.ui.graphics.Color) {
    Column(
        Modifier
            .fillMaxWidth()
            .background(bg, RoundedCornerShape(12.dp))
            .combinedClickable(onClick = {}, onLongClick = copyHint(text, "the message"))
            .padding(10.dp)
    ) {
        Text(who, style = MaterialTheme.typography.labelSmall)
        MarkdownText(text, MaterialTheme.colorScheme.onSurface)
    }
}

/** Model text as the page shows it: headings, lists, fenced code, bold, italic and inline code
 *  (parseMarkdown in ChatRender mirrors ui.rs:2531).  The model's words can never inject markup. */
@Composable
fun MarkdownText(text: String, color: androidx.compose.ui.graphics.Color) {
    val blocks = remember(text) { parseMarkdown(text) }
    val body = MaterialTheme.typography.bodyMedium
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
        for (b in blocks) when (b) {
            is MdBlock.Code -> Text(
                b.text,
                style = MaterialTheme.typography.bodySmall,
                fontFamily = FontFamily.Monospace,
                color = color,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.surface.copy(alpha = 0.7f), RoundedCornerShape(8.dp))
                    .padding(8.dp)
            )
            is MdBlock.Heading -> Text(
                spansToAnnotated(b.spans),
                style = when (b.level) {
                    1 -> MaterialTheme.typography.titleLarge
                    2 -> MaterialTheme.typography.titleMedium
                    else -> MaterialTheme.typography.titleSmall
                },
                color = color
            )
            is MdBlock.Bullet -> Text(spansToAnnotated(b.spans, "•  "), style = body, color = color)
            is MdBlock.Numbered -> Text(spansToAnnotated(b.spans, "${b.n}.  "), style = body, color = color)
            is MdBlock.Para -> Text(spansToAnnotated(b.spans), style = body, color = color)
        }
    }
}

private fun spansToAnnotated(spans: List<Span>, prefix: String = ""): AnnotatedString = buildAnnotatedString {
    append(prefix)
    for (s in spans) {
        withStyle(
            SpanStyle(
                fontFamily = if (s.code) FontFamily.Monospace else null,
                fontWeight = if (s.bold) FontWeight.Bold else null,
                fontStyle = if (s.italic) FontStyle.Italic else null,
                background = if (s.code) androidx.compose.ui.graphics.Color.LightGray.copy(alpha = 0.35f)
                else androidx.compose.ui.graphics.Color.Unspecified
            )
        ) { append(s.text) }
    }
}

/** One tool call the model made: a line saying so with the arguments kept short, like the page's call block. */
@Composable
fun ToolCallLine(name: String, args: String) {
    Row(
        Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f), RoundedCornerShape(10.dp))
            .combinedClickable(onClick = {}, onLongClick = copyHint(callText(name, args), "the tool call"))
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Icon(
            Icons.Default.Build, contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(16.dp)
        )
        Column(Modifier.weight(1f)) {
            Text("Calling $name", style = MaterialTheme.typography.titleSmall)
            if (args.isNotBlank()) Text(args, style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
        }
    }
}

/** A long-press handler: puts the text on the clipboard and says so, the way the page's copy
 *  button copies what is visible in the bubble (ui.rs:1890) - on a phone a long-press is the
 *  natural equivalent.  The card builds this during composition and hands it to onLongClick. */
@Composable
@Suppress("DEPRECATION")
fun copyHint(text: String, what: String): () -> Unit {
    val ctx = LocalContext.current
    val clip = LocalClipboardManager.current
    return {
        clip.setText(AnnotatedString(text))
        Toast.makeText(ctx, "Copied $what to the clipboard", Toast.LENGTH_SHORT).show()
    }
}

/** The result of a call, without its wrapper: a quiet card, tap to read the whole output,
 *  long-press to copy the whole thing. */
@Composable
fun ToolResultCard(text: String, error: Boolean) {
    var open by remember(text) { mutableStateOf(false) }
    val shown = if (open) text else text.lineSequence().firstOrNull()?.take(90)
        ?: text.take(90)
    Column(
        Modifier
            .fillMaxWidth()
            .background(
                if (error) MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.6f)
                else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
                RoundedCornerShape(10.dp)
            )
            .combinedClickable(onClick = { open = !open }, onLongClick = copyHint(text, "the tool result"))
            .padding(horizontal = 10.dp, vertical = 7.dp)
    ) {
        Text(
            (if (error) "tool failed" else "tool result") + if (open) "" else "  (tap to open)",
            style = MaterialTheme.typography.labelSmall,
            color = if (error) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant
        )
        Text(
            shown,
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

/** A run of tool steps folded into one block: a header line ("Ran 2 commands, read 3 files")
 *  that taps open to show each call and its result, the way the page groups a tool loop. */
@Composable
fun ToolGroupCard(header: String, steps: List<RenderItem.ToolStep>, failed: Int) {
    var open by remember(header) { mutableStateOf(false) }
    Column(
        Modifier
            .fillMaxWidth()
            .background(
                if (failed > 0) MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.45f)
                else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
                RoundedCornerShape(10.dp)
            )
            .combinedClickable(onClick = { open = !open }, onLongClick = copyHint(toolGroupText(header, steps), "the tool run"))
            .padding(horizontal = 10.dp, vertical = 7.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Icon(
                Icons.Default.Build, contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(16.dp)
            )
            Text(
                header + if (open) "" else "  (tap to open)",
                style = MaterialTheme.typography.titleSmall,
                color = if (failed > 0) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        if (open) for (s in steps) Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(2.dp)) {
            Text(
                (if (s.name.isEmpty()) "tool result" else "Called ${s.name}") +
                    if (s.result == null) " (running)" else "",
                style = MaterialTheme.typography.bodySmall,
                color = if (s.error) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface
            )
            if (s.args.isNotBlank()) Text(s.args, style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace)
            s.result?.let {
                Text(
                    it.lineSequence().firstOrNull()?.take(160) ?: it.take(160),
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

/** The model's thinking as its own block, the way the page shows its think block (ui.rs:3524):
 *  while the model is still thinking the card stays open and shows only the latest lines (the
 *  page's tailThinking, ui.rs:3637); when the answer starts it folds to "Thought for 3.2s" and
 *  taps open to read the reasoning.  A thinking read back from a saved session has no time, so
 *  its title just says "Thought". */
@Composable
fun ThinkingCard(text: String, forSecs: Double, live: Boolean) {
    var open by remember(text, live) { mutableStateOf(live) }
    val shown = when {
        live -> text.lineSequence().toList().takeLast(6).joinToString("\n")
        open -> text
        else -> text.lineSequence().firstOrNull()?.take(90) ?: text.take(90)
    }
    Column(
        Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.30f), RoundedCornerShape(10.dp))
            .combinedClickable(onClick = { if (!live) open = !open }, onLongClick = copyHint(text, "the thinking"))
            .padding(horizontal = 10.dp, vertical = 7.dp)
    ) {
        Text(
            (if (live) "Thinking…" else if (forSecs > 0.0) "Thought for %.1fs".format(forSecs) else "Thought") +
                if (open || live) "" else "  (tap to open)",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Text(shown, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
fun StatusScreen(api: Api, settings: Settings, onUnpair: () -> Unit, mod: Modifier) {
    val scope = rememberCoroutineScope()
    val ctx = LocalContext.current
    var st by remember { mutableStateOf<JsonObject?>(null) }
    var err by remember { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) {
        while (true) {
            try {
                st = api.status().jsonObject
                err = null
            } catch (e: Exception) {
                err = explainFailure(api.baseUrl, e, vpnActive(ctx))
            }
            kotlinx.coroutines.delay(5000)
        }
    }
    Column(
        mod
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp), Arrangement.spacedBy(8.dp)
    ) {
        Text("PC status", style = MaterialTheme.typography.headlineSmall)
        err?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Text("Connected to ${api.baseUrl}", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        ConnectionTest(api.baseUrl)
        st?.let { o ->
            fun s(k: String) = o[k]?.jsonPrimitive?.contentOrNull ?: "-"
            fun d(k: String) = o[k]?.jsonPrimitive?.doubleOrNull
            Text("state: ${s("state")}   busy: ${s("busy")}   queued: ${s("queued")}")
            Text("model: ${s("model")}")
            Text("requests: ${s("requests")}  prompt tok: ${s("prompt_tokens")}  cached: ${s("cached_tokens")}  out tok: ${s("completion_tokens")}")
            d("decode_tokens_per_second")?.let { Text("decode: %.1f tok/s".format(it)) }
            d("uptime_s")?.let { Text("uptime: %.0f s".format(it)) }
            d("available_ram_gib")?.let { Text("free RAM: %.1f GiB".format(it)) }
            Text("n_ctx: ${s("n_ctx")}  session tok: ${s("session_tokens")}")
        }
        Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(enabled = !busy, onClick = {
                busy = true; scope.launch {
                    try { api.enginePark() } catch (e: Exception) { err = e.message }
                    busy = false
                }
            }) { Text("Park engine") }
            Button(enabled = !busy, onClick = {
                busy = true; scope.launch {
                    try { api.engineResume() } catch (e: Exception) { err = e.message }
                    busy = false
                }
            }) { Text("Resume engine") }
        }
        val themeMode by settings.theme.collectAsState(initial = "system")
        Text("Appearance", style = MaterialTheme.typography.titleSmall)
        Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf("system" to "System", "light" to "Light", "dark" to "Dark").forEach { (v, l) ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(selected = themeMode == v, onClick = { scope.launch { settings.setTheme(v) } })
                    Text(l)
                }
            }
        }
        OutlinedButton(onClick = {
            scope.launch { settings.clear(); onUnpair() }
        }) { Text("Unpair this phone") }
    }
}

@Composable
fun MemoryScreen(api: Api, mod: Modifier) {
    val scope = rememberCoroutineScope()
    var notes by remember { mutableStateOf<JsonArray>(buildJsonArray {}) }
    var err by remember { mutableStateOf<String?>(null) }
    var kind by remember { mutableStateOf("user") }
    var text by remember { mutableStateOf("") }
    suspend fun refresh() {
        try { notes = api.memoryList().jsonArray; err = null } catch (e: Exception) { err = e.message }
    }
    LaunchedEffect(Unit) { refresh() }
    Column(
        mod
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp), Arrangement.spacedBy(8.dp)
    ) {
        Text("Memory on the PC", style = MaterialTheme.typography.headlineSmall)
        err?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        notes.forEach { n ->
            val o = n.jsonObject
            val id = o["id"]?.jsonPrimitive?.longOrNull
            val k = o["kind"]?.jsonPrimitive?.contentOrNull ?: "user"
            val t = o["text"]?.jsonPrimitive?.contentOrNull ?: ""
            Card(Modifier.fillMaxWidth()) {
                Row(Modifier.padding(10.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("[$k]", style = MaterialTheme.typography.labelSmall)
                        Text(t)
                    }
                    if (id != null) {
                        IconButton(onClick = {
                            scope.launch {
                                try { api.memoryDelete(id); refresh() } catch (e: Exception) { err = e.message }
                            }
                        }) { Icon(Icons.Default.Delete, "Forget") }
                    }
                }
            }
        }
        Text("Add a note", style = MaterialTheme.typography.titleSmall)
        Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf("user", "project", "preference", "reference").forEach { k ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(selected = kind == k, onClick = { kind = k })
                    Text(k)
                }
            }
        }
        OutlinedTextField(value = text, onValueChange = { text = it },
            modifier = Modifier.fillMaxWidth(), label = { Text("What to remember") })
        Button(onClick = {
            scope.launch {
                try { api.memoryAdd(kind, text); text = ""; refresh() } catch (e: Exception) { err = e.message }
            }
        }) { Text("Remember") }
    }
}

@Composable
fun ProjectsScreen(api: Api, model: ChatModel, onOpenChat: () -> Unit, mod: Modifier) {
    val scope = rememberCoroutineScope()
    var projects by remember { mutableStateOf<JsonArray>(buildJsonArray {}) }
    var sessions by remember { mutableStateOf<JsonArray>(buildJsonArray {}) }
    var err by remember { mutableStateOf<String?>(null) }
    var showNew by remember { mutableStateOf(false) }
    var newName by remember { mutableStateOf("") }
    var newDesc by remember { mutableStateOf("") }
    suspend fun refresh() {
        try {
            projects = api.projectsList().jsonArray
            sessions = api.sessionsList().jsonArray
            err = null
        } catch (e: Exception) { err = e.message }
    }
    LaunchedEffect(Unit) { refresh() }
    Column(
        mod
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp), Arrangement.spacedBy(10.dp)
    ) {
        Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
            Text("Projects on the PC", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
            IconButton(onClick = { showNew = true }) { Icon(Icons.Default.Add, "New project") }
        }
        err?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (showNew) {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(10.dp), Arrangement.spacedBy(6.dp)) {
                    OutlinedTextField(value = newName, onValueChange = { newName = it },
                        modifier = Modifier.fillMaxWidth(), label = { Text("Project name") })
                    OutlinedTextField(value = newDesc, onValueChange = { newDesc = it },
                        modifier = Modifier.fillMaxWidth(), label = { Text("Description (optional)") })
                    Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = {
                            scope.launch {
                                try { api.projectCreate(newName.trim(), newDesc.trim()); newName = ""; newDesc = ""; showNew = false; refresh() }
                                catch (e: Exception) { err = e.message }
                            }
                        }) { Text("Create") }
                        OutlinedButton(onClick = { showNew = false }) { Text("Cancel") }
                    }
                }
            }
        }
        if (projects.isEmpty()) Text("No projects yet. Press + to make one.",
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        projects.forEach { p ->
            val po = p.jsonObject
            val pid = po["id"]?.jsonPrimitive?.contentOrNull ?: return@forEach
            val pname = po["name"]?.jsonPrimitive?.contentOrNull ?: "(unnamed)"
            val pdesc = po["description"]?.jsonPrimitive?.contentOrNull ?: ""
            val chats = sessions.filter {
                it.jsonObject["project_id"]?.jsonPrimitive?.contentOrNull == pid
            }.sortedByDescending { it.jsonObject["ts"]?.jsonPrimitive?.longOrNull ?: 0L }
            fun openChat(c: JsonObject) {
                val cid = c["id"]?.jsonPrimitive?.contentOrNull ?: return
                val title = c["title"]?.jsonPrimitive?.contentOrNull ?: "(no title)"
                scope.launch { model.openSession(cid, title, pid); onOpenChat() }
            }
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(10.dp), Arrangement.spacedBy(6.dp)) {
                    Row(Modifier, horizontalArrangement = Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
                        Column(
                            Modifier.weight(1f).clickable { chats.firstOrNull()?.let { openChat(it.jsonObject) } }
                        ) {
                            Text(pname, style = MaterialTheme.typography.titleMedium)
                            if (pdesc.isNotEmpty()) Text(pdesc, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            if (chats.isNotEmpty()) Text(
                                "Tap to open the latest of ${chats.size} chats",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        IconButton(onClick = {
                            scope.launch {
                                try { api.projectDelete(pid); refresh() } catch (e: Exception) { err = e.message }
                            }
                        }) { Icon(Icons.Default.Delete, "Delete project") }
                    }
                    Button(onClick = { model.newChat(pid); onOpenChat() }) { Text("New chat here") }
                    chats.forEach { c ->
                        val co = c.jsonObject
                        val cid = co["id"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                        val title = co["title"]?.jsonPrimitive?.contentOrNull ?: "(no title)"
                        val n = co["n"]?.jsonPrimitive?.intOrNull ?: 0
                        Row(
                            Modifier
                                .fillMaxWidth()
                                .clickable { scope.launch { model.openSession(cid, title, pid); onOpenChat() } }
                                .padding(vertical = 6.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp), Alignment.CenterVertically
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text(title, style = MaterialTheme.typography.bodyMedium)
                                Text("$n messages", style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                            IconButton(onClick = {
                                scope.launch {
                                    try { api.sessionDelete(cid); refresh() } catch (e: Exception) { err = e.message }
                                }
                            }) { Icon(Icons.Default.Delete, "Delete chat") }
                        }
                    }
                     if (chats.isEmpty()) Text("No chats in this project yet.",
                         style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                 }
             }
         }
        // chats with no project: the PC page lists them all in its sidebar, so the phone has to
        // list them too, or the two windows show a different set of conversations (the user's
        // complaint); opened here they keep their id (openSession line 182) instead of forking
        val loose = sessions.filter {
            it.jsonObject["project_id"]?.jsonPrimitive?.contentOrNull.isNullOrEmpty()
        }.sortedByDescending { it.jsonObject["ts"]?.jsonPrimitive?.longOrNull ?: 0L }
        if (loose.isNotEmpty()) {
            Text("Chats without a project", style = MaterialTheme.typography.headlineSmall)
            Text("The same chats the PC page lists - tap one to keep it going on the phone.",
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            loose.forEach { c ->
                val co = c.jsonObject
                val cid = co["id"]?.jsonPrimitive?.contentOrNull ?: return@forEach
                val title = co["title"]?.jsonPrimitive?.contentOrNull ?: "(no title)"
                val n = co["n"]?.jsonPrimitive?.intOrNull ?: 0
                Row(
                    Modifier
                        .fillMaxWidth()
                        .clickable { scope.launch { model.openSession(cid, title, null); onOpenChat() } }
                        .padding(vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp), Alignment.CenterVertically
                ) {
                    Column(Modifier.weight(1f)) {
                        Text(title, style = MaterialTheme.typography.bodyMedium)
                        Text("$n messages", style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    IconButton(onClick = {
                        scope.launch {
                            try { api.sessionDelete(cid); refresh() } catch (e: Exception) { err = e.message }
                        }
                    }) { Icon(Icons.Default.Delete, "Delete chat") }
                }
            }
        }
    }
}
