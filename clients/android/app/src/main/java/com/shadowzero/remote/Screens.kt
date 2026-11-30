@file:OptIn(ExperimentalFoundationApi::class)

package com.shadowzero.remote

import android.widget.Toast
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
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
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.zIndex
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.serialization.json.*

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ChatScreen(model: ChatModel, api: Api, mod: Modifier) {
    val scope = rememberCoroutineScope()
    val media = remember(api) { MediaHost(api) }
    val msgs by model.msgs.collectAsState()
    val stream by model.stream.collectAsState()
    val thinking by model.thinking.collectAsState()
    val busy by model.busy.collectAsState()
    val err by model.error.collectAsState()
    val runLine by model.runLine.collectAsState()
    val pcOpen by model.pcOpen.collectAsState()
    val restore by model.restore.collectAsState()
    val atts by model.attachments.collectAsState()
    // the attach button: the system picker, several files at once (pictures, text and code)
    val pick = androidx.activity.compose.rememberLauncherForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.GetMultipleContents()
    ) { uris -> model.addFiles(uris) }
    var input by remember { mutableStateOf(TextFieldValue("")) }
    // a message that did not reach the PC comes back into the box instead of being lost
    LaunchedEffect(restore) {
        restore?.let { if (input.text.isBlank()) input = TextFieldValue(it); model.restored() }
    }
    val listState = rememberLazyListState()
    val imeVisible = WindowInsets.isImeVisible
    val epoch by model.epoch.collectAsState()
    // what is shown: unwrapped tool results, prose plus a line per call, a run of consecutive
    // steps folded into one group (ChatRender, like the desktop page)
    val pages by model.pages.collectAsState()
    val rendered = remember(msgs, pages) { renderWithPages(msgs, pages) }
    media.chatPictures = remember(rendered) { picturesIn(rendered) }
    val prose = stripToolCalls(stream)
    val calling = streamingCallName(stream)
    // the live row shows the thinking on its own too, so a turn that is only thinking is drawn
    val live = (stream.isNotEmpty() && (prose.isNotBlank() || calling.isNotEmpty())) || thinking.isNotBlank()
    // the rows on screen right now: the rendered messages, the live streaming row when there is
    // one and the error line - exactly the LazyColumn's item count
    val total = rendered.size + (if (live) 1 else 0) + (if (err != null) 1 else 0)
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
    // the run line coming or going changes the list's height, so it counts as a change too
    LaunchedEffect(total, stream, thinking, err, runLine != null) {
        if (stick && last >= 0) listState.scrollToItem(last, 1_000_000)
    }
    // a closing card's question stays above the input box while the card itself is out of view
    // (the page's pinQuestion), until a message is sent, it is hidden, or another chat is opened
    val askAt = remember(rendered) { openQuestionAt(rendered) }
    val hiddenAsk by model.hiddenAsk.collectAsState()
    val askMargin = with(LocalDensity.current) { 60.dp.roundToPx() }
    val askInView by remember(askAt, askMargin) {
        derivedStateOf {
            val info = listState.layoutInfo
            // nothing laid out yet: not known to be out of view
            info.visibleItemsInfo.isEmpty() || info.visibleItemsInfo.any {
                it.index == askAt && rowShowing(it.offset, it.size, info.viewportStartOffset, info.viewportEndOffset, askMargin)
            }
        }
    }
    val ask = askAt?.let { AskKey(epoch, it, rendered[it] as RenderItem.Finish) }

    CompositionLocalProvider(LocalMediaHost provides media) {
    Column(mod) {
        // the pinned question lies over the list instead of taking room from it: showing it cannot
        // move the card into or out of view
        Box(Modifier.weight(1f).fillMaxWidth()) {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(rendered.size) { i ->
                    when (val it = rendered[i]) {
                        is RenderItem.Text -> Bubble(
                            it.who, it.text,
                            bg = if (it.who == "You") MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            images = it.images
                        )
                        is RenderItem.Thinking -> ThinkingCard(it.text, it.forSecs, false)
                        is RenderItem.ToolCall -> ToolCallLine(it.name, it.args)
                        is RenderItem.ToolResult -> ToolResultCard(it.text, it.error)
                        is RenderItem.ToolGroup -> ToolGroupCard(it.header, it.steps, it.failed)
                        is RenderItem.PageBreak -> PageDivider(it.at)
                        // an answer button sends its text, as on the PC page; off while a run is going
                        is RenderItem.Finish -> FinishCard(it, enabled = !busy) { answer -> model.send(answer) }
                    }
                }
                if (live) {
                    item {
                        Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
                            // the live thinking card folds away on its own once the answer starts
                            // streaming, the way the page closes its think block (ui.rs:3643)
                            if (thinking.isNotBlank()) ThinkingCard(thinking, 0.0, stream.isEmpty())
                            if (prose.isNotBlank()) Bubble("ShadowZero", prose, bg = MaterialTheme.colorScheme.secondaryContainer)
                            if (calling.isNotEmpty()) ToolCallLine(calling, "the call is still being written")
                        }
                    }
                }
                err?.let { item { Text(it, color = MaterialTheme.colorScheme.error) } }
            }
            if (ask != null && runLine == null && !askInView && ask != hiddenAsk) {
                PinnedQuestion(ask.card, Modifier.align(Alignment.BottomCenter), onHide = { model.hideAsk(ask) }) { answer -> model.send(answer) }
            }
        }
        // while the PC runs this chat, say what it is doing: sending, reading the chat (with its
        // progress), thinking, writing, running a tool, and for how long
        runLine?.let { RunBar(it) }
        // the phone is a remote for the ShadowZero window on the PC (remote.rs): without that window
        // nothing can run, so say so plainly
        if (pcOpen == false) {
            Text(
                "The ShadowZero window on the PC is closed. Open it on the PC to chat from here.",
                color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp)
            )
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f)) { EffortPicker(model) }
            // a new chat is its own button now (it used to be the + beside Send, where it read as
            // "attach" - and tapping it mid-run stopped the run); off while a run is going
            TextButton(onClick = { model.newChat() }) { Text("New chat") }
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
            IconButton(onClick = { pick.launch("*/*") }) { Icon(Icons.Default.Add, "Attach files") }
            OutlinedTextField(
                value = input, onValueChange = { input = it },
                modifier = Modifier.weight(1f), placeholder = { Text("Ask ShadowZero...") },
                maxLines = 4
            )
            // while the PC runs this chat an empty box offers Stop; a typed message still goes (the
            // PC queues it after the reply, as typing there does)
            if (busy && input.text.isBlank() && atts.isEmpty()) {
                OutlinedButton(onClick = { model.stop() }) { Text("Stop") }
            } else {
                Button(onClick = {
                    val t = input.text; input = TextFieldValue("")
                    model.send(t)
                }) { Text("Send") }
            }
        }
    }
    MediaOverlays(media)
    }
}

/** What the PC is doing in this chat, on one line (the page's activity bar): the label, cut short when it must be, then the step and
 *  the times, counted up every second. */
@Composable
fun RunBar(line: RunLine) {
    var now by remember { mutableLongStateOf(android.os.SystemClock.elapsedRealtime()) }
    LaunchedEffect(Unit) {
        while (true) {
            now = android.os.SystemClock.elapsedRealtime()
            kotlinx.coroutines.delay(1000)
        }
    }
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        CircularProgressIndicator(Modifier.size(14.dp), strokeWidth = 2.dp)
        Text(line.label, style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f))
        Text(runMeta(line, now), style = MaterialTheme.typography.labelSmall, maxLines = 1,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** The open question of a closing card, kept above the input box: its answer buttons and a way to hide it (nothing is sent). */
@Composable
fun PinnedQuestion(card: RenderItem.Finish, modifier: Modifier, onHide: () -> Unit, onAnswer: (String) -> Unit) {
    Surface(
        modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp).heightIn(max = 240.dp),
        shape = RoundedCornerShape(12.dp), shadowElevation = 6.dp
    ) {
        Box(Modifier.verticalScroll(rememberScrollState())) {
            FinishCard(card.copy(done = emptyList(), pending = emptyList()), enabled = true, onHide = onHide, onAnswer = onAnswer)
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
fun Bubble(who: String, text: String, bg: androidx.compose.ui.graphics.Color, images: List<String> = emptyList()) {
    Column(
        Modifier
            .fillMaxWidth()
            .background(bg, RoundedCornerShape(12.dp))
            .combinedClickable(onClick = {}, onLongClick = copyHint(text, "the message"))
            .padding(10.dp)
    ) {
        Text(who, style = MaterialTheme.typography.labelSmall)
        if (images.isNotEmpty()) Row(
            Modifier.horizontalScroll(rememberScrollState()).padding(vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) { images.forEach { ChatPicture(it, "attached picture", Modifier.width(170.dp)) } }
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
            is MdBlock.Media -> MediaBlock(b.alt, b.path)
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

/** Where a new context page began: a dashed-looking rule with the page's own words (ui.rs `pageDivider`). */
@Composable
fun PageDivider(at: Int) {
    val c = MaterialTheme.colorScheme.onSurfaceVariant
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        HorizontalDivider(Modifier.weight(1f), color = c.copy(alpha = 0.4f))
        Text(
            "New context page - messages 1-$at summarized",
            style = MaterialTheme.typography.labelSmall, color = c,
            modifier = Modifier.padding(horizontal = 8.dp)
        )
        HorizontalDivider(Modifier.weight(1f), color = c.copy(alpha = 0.4f))
    }
}

/** The closing status of an agent task, as the page's card (ui.rs finishCardHtml): done, not done, the question and one button an
 *  answer.  Long press copies it. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun FinishCard(f: RenderItem.Finish, enabled: Boolean, onHide: (() -> Unit)? = null, onAnswer: (String) -> Unit) {
    val light = MaterialTheme.colorScheme.surface.luminance() > 0.5f
    val good = if (light) androidx.compose.ui.graphics.Color(0xFF047857) else androidx.compose.ui.graphics.Color(0xFF34D399)
    val warn = if (light) androidx.compose.ui.graphics.Color(0xFFB45309) else androidx.compose.ui.graphics.Color(0xFFFBBF24)
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    val body = MaterialTheme.typography.bodyMedium
    @Composable
    fun Head(title: String, color: androidx.compose.ui.graphics.Color) =
        Text(title.uppercase(), style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold, color = color,
            modifier = Modifier.padding(top = 4.dp))
    @Composable
    fun Items(items: List<String>) = items.forEach {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("•", style = body)
            Text(it, style = body)
        }
    }
    Column(
        Modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f), RoundedCornerShape(12.dp))
            .border(1.dp, if (f.question.isNotEmpty()) warn else muted.copy(alpha = 0.35f), RoundedCornerShape(12.dp))
            .combinedClickable(onClick = {}, onLongClick = copyHint(finishText(f), "the status"))
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp)
    ) {
        if (f.done.isNotEmpty()) {
            Head("Done", good)
            Items(f.done)
        }
        if (f.pending.isNotEmpty() || f.question.isEmpty()) {
            Head("Not done / not verified", warn)
            if (f.pending.isEmpty()) Text("Nothing was reported as left.", style = body) else Items(f.pending)
        }
        if (f.question.isNotEmpty()) {
            if (onHide == null) Head("Needs your answer", muted)
            else Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.weight(1f)) { Head("Needs your answer", muted) }
                IconButton(onClick = onHide, modifier = Modifier.size(32.dp)) { Icon(Icons.Default.Close, "Hide the question") }
            }
            Text(f.question, style = body, fontWeight = FontWeight.SemiBold)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                f.options.forEach { o -> OutlinedButton(onClick = { onAnswer(o) }, enabled = enabled) { Text(o) } }
            }
        }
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
    // a failed step says why while still folded
    val why = remember(text, error) { if (error) errorLine(text) else "" }
    val shown = if (open) text else why.ifEmpty { text.lineSequence().firstOrNull()?.take(90) ?: text.take(90) }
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
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = if (!open && why.isNotEmpty()) 1 else Int.MAX_VALUE,
            overflow = TextOverflow.Ellipsis
        )
        MediaStrip(remember(text) { mediaPathsIn(text) })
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
        // folded, each failed step still says why on a line of its own
        if (!open && failed > 0) remember(steps) { failedLines(steps) }.forEach {
            Text(it, style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace,
                color = MaterialTheme.colorScheme.error, maxLines = 1, overflow = TextOverflow.Ellipsis)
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
                    if (s.error) errorLine(it) else it.lineSequence().firstOrNull()?.take(160) ?: it.take(160),
                    style = MaterialTheme.typography.bodySmall,
                    fontFamily = FontFamily.Monospace,
                    color = if (s.error) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
        MediaStrip(remember(steps) { steps.flatMap { mediaPathsIn(it.result ?: "") }.distinct() })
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

private val NOTE_COLORS = mapOf(
    "user" to androidx.compose.ui.graphics.Color(0xFF818CF8), "preference" to androidx.compose.ui.graphics.Color(0xFF34D399),
    "project" to androidx.compose.ui.graphics.Color(0xFFFBBF24), "reference" to androidx.compose.ui.graphics.Color(0xFF38BDF8)
)

/** The PC's memory notes as the page shows them: grouped by category, narrowed by chips and a search, edited and forgotten in place. */
@Composable
fun MemoryScreen(api: Api, mod: Modifier) {
    val scope = rememberCoroutineScope()
    var notes by remember { mutableStateOf<List<Note>>(emptyList()) }
    var err by remember { mutableStateOf<String?>(null) }
    var filter by remember { mutableStateOf("all") }
    var query by remember { mutableStateOf("") }
    var kind by remember { mutableStateOf("user") }
    var text by remember { mutableStateOf("") }
    var editing by remember { mutableStateOf<Note?>(null) }
    var forgetting by remember { mutableStateOf<Note?>(null) }
    suspend fun refresh() {
        try { notes = notesOf(api.memoryList().jsonArray); err = null } catch (e: Exception) { err = e.message }
    }
    fun change(what: suspend () -> Unit) { scope.launch { try { what(); refresh() } catch (e: Exception) { err = e.message } } }
    LaunchedEffect(Unit) { refresh() }
    val shownFilter = if (filter != "all" && notes.none { it.kind == filter }) "all" else filter
    Column(
        mod
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp), Arrangement.spacedBy(8.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Memory on the PC", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
            Text("${notes.size} of 60", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        err?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        OutlinedTextField(value = query, onValueChange = { query = it }, modifier = Modifier.fillMaxWidth(), singleLine = true,
            placeholder = { Text("Search notes") })
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            (listOf("all" to "All") + NOTE_KINDS).forEach { (k, label) ->
                val n = if (k == "all") notes.size else notes.count { it.kind == k }
                if (n > 0 || k == "all") FilterChip(selected = shownFilter == k, onClick = { filter = k }, label = { Text("$label  $n") })
            }
        }
        val groups = groupNotes(notes, shownFilter, query)
        if (groups.isEmpty()) Text(
            if (notes.isEmpty()) "Nothing remembered yet. Tell ShadowZero something lasting, or add a note below." else "No note matches.",
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        groups.forEach { (k, rows) ->
            val tint = NOTE_COLORS[k] ?: MaterialTheme.colorScheme.primary
            Row(Modifier.padding(top = 6.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.size(8.dp).background(tint, RoundedCornerShape(4.dp)))
                Text(NOTE_KINDS.first { it.first == k }.second.uppercase(), style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            rows.forEach { note ->
                key(note.id) {
                    Card(Modifier.fillMaxWidth()) {
                        Row(Modifier.height(IntrinsicSize.Min)) {
                            Box(Modifier.width(4.dp).fillMaxHeight().background(tint))
                            Column(Modifier.weight(1f).padding(start = 10.dp, top = 10.dp, end = 4.dp)) {
                                Text(note.text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.clickable { editing = note })
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Text(noteWhen(note.at), style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
                                    TextButton(onClick = { editing = note }) { Text("Edit") }
                                    TextButton(onClick = { forgetting = note }) { Text("Forget") }
                                }
                            }
                        }
                    }
                }
            }
        }
        Text("Add a note", style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(top = 10.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            NOTE_KINDS.forEach { (k, label) -> FilterChip(selected = kind == k, onClick = { kind = k }, label = { Text(label) }) }
        }
        OutlinedTextField(value = text, onValueChange = { text = it.take(MAX_NOTE_CHARS) },
            modifier = Modifier.fillMaxWidth(), label = { Text("What to remember") })
        Button(enabled = text.isNotBlank(), onClick = { change { api.memoryAdd(kind, text); text = "" } }) { Text("Remember") }
    }
    editing?.let { note ->
        var draft by remember(note.id) { mutableStateOf(note.text) }
        AlertDialog(
            onDismissRequest = { editing = null },
            title = { Text("Edit note") },
            text = { OutlinedTextField(value = draft, onValueChange = { draft = it.take(MAX_NOTE_CHARS) }, modifier = Modifier.fillMaxWidth()) },
            confirmButton = {
                TextButton(enabled = draft.isNotBlank(), onClick = {
                    editing = null
                    if (draft.trim() != note.text) change { api.memoryUpdate(note.id, draft) }
                }) { Text("Save") }
            },
            dismissButton = { TextButton(onClick = { editing = null }) { Text("Cancel") } }
        )
    }
    forgetting?.let { note ->
        AlertDialog(
            onDismissRequest = { forgetting = null },
            title = { Text("Forget this note?") },
            text = { Text(note.text) },
            confirmButton = { TextButton(onClick = { forgetting = null; change { api.memoryDelete(note.id) } }) { Text("Forget") } },
            dismissButton = { TextButton(onClick = { forgetting = null }) { Text("Keep") } }
        )
    }
}

/** One row of the reorder list. */
private val REORDER_ROW = 56.dp

/** The projects as a short list to move around: drag a row by its handle, or use the arrows.  The list holds the order while a row is moved
 *  (the finger can outrun the screen's redraws) and hands it to [onOrder] once the row is let go. */
@Composable
private fun ReorderList(names: List<Pair<String, String>>, onOrder: (List<String>) -> Unit) {
    val rowPx = with(androidx.compose.ui.platform.LocalDensity.current) { REORDER_ROW.toPx() }
    var rows by remember { mutableStateOf(names) }
    var dragged by remember { mutableStateOf<String?>(null) }
    var offset by remember { mutableFloatStateOf(0f) }
    val order by rememberUpdatedState(onOrder)
    LaunchedEffect(names) { if (dragged == null) rows = names }
    fun letGo() { dragged = null; offset = 0f; order(rows.map { it.first }) }
    fun step(from: Int, to: Int) { rows = moved(rows, from, to); order(rows.map { it.first }) }
    Column {
        rows.forEachIndexed { i, (id, name) ->
            key(id) {
                val lifted = dragged == id
                Row(
                    Modifier.fillMaxWidth().height(REORDER_ROW).zIndex(if (lifted) 1f else 0f)
                        .graphicsLayer { translationY = if (lifted) offset else 0f }
                        .padding(vertical = 3.dp)
                        .background(
                            if (lifted) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                            RoundedCornerShape(10.dp)
                        ),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        "☰", style = MaterialTheme.typography.titleLarge,
                        modifier = Modifier.pointerInput(id) {
                            detectDragGestures(
                                onDragStart = { dragged = id; offset = 0f },
                                onDragEnd = { letGo() },
                                onDragCancel = { letGo() },
                                onDrag = { change, amount ->
                                    change.consume()
                                    offset += amount.y
                                    val from = rows.indexOfFirst { it.first == id }
                                    val to = dragTarget(from, offset, rowPx, rows.size)
                                    // the row takes its new place at once; what is left of the finger's movement stays as the offset
                                    if (from >= 0 && to != from) { offset -= (to - from) * rowPx; rows = moved(rows, from, to) }
                                }
                            )
                        }.padding(horizontal = 16.dp, vertical = 8.dp)
                    )
                    Text(name, style = MaterialTheme.typography.titleSmall, maxLines = 1, modifier = Modifier.weight(1f))
                    TextButton(enabled = i > 0, onClick = { step(i, i - 1) }) { Text("↑") }
                    TextButton(enabled = i < rows.size - 1, onClick = { step(i, i + 1) }) { Text("↓") }
                }
            }
        }
    }
}

@Composable
fun ProjectsScreen(api: Api, model: ChatModel, settings: Settings, onOpenChat: () -> Unit, mod: Modifier) {
    val scope = rememberCoroutineScope()
    var order by remember { mutableStateOf<List<String>>(emptyList()) }
    var reordering by remember { mutableStateOf(false) }
    // read once: only this screen writes it, and a late echo of an earlier write must not replace a newer order
    LaunchedEffect(Unit) { order = settings.projectOrder.first() }
    fun saveOrder(ids: List<String>) { order = ids; scope.launch { settings.setProjectOrder(ids) } }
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
            if (projects.size > 1) TextButton(onClick = { reordering = !reordering }) { Text(if (reordering) "Done" else "Reorder") }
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
        val byId = projects.mapNotNull { p -> p.jsonObject["id"]?.jsonPrimitive?.contentOrNull?.let { it to p } }.toMap()
        val listed = orderProjectIds(order, byId.map { (id, p) ->
            val o = p.jsonObject
            id to (o["updated_ts"]?.jsonPrimitive?.doubleOrNull ?: o["created_ts"]?.jsonPrimitive?.doubleOrNull ?: 0.0)
        })
        if (reordering) {
            Text("Drag a project by ☰, or use the arrows. The order is kept on this phone.",
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            ReorderList(listed.map { it to (byId[it]?.jsonObject?.get("name")?.jsonPrimitive?.contentOrNull ?: "(unnamed)") }) { saveOrder(it) }
            if (order.isNotEmpty()) TextButton(onClick = { saveOrder(emptyList()) }) { Text("Sort by recent use") }
        }
        if (!reordering) listed.mapNotNull { byId[it] }.forEach { p ->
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
