package com.shadowzero.remote

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.util.LruCache
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.MediaController
import android.widget.Toast
import android.widget.VideoView
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.io.File

/* The PC's pictures, videos and 3-D models in the chat.  Everything under /v1 needs the pairing token from the phone, so the files are fetched
 * by the app (Api.mediaRequest), also for the video player and for the 3-D viewer's web view. */

/** What the chat can open over itself. */
class MediaHost(val api: Api) {
    /** Every picture of the chat on screen, for swiping in the viewer. */
    var chatPictures: List<String> = emptyList()
    var pictures by mutableStateOf<Pair<List<String>, Int>?>(null)
    var model by mutableStateOf<String?>(null)
    var video by mutableStateOf<String?>(null)

    fun openPicture(src: String) {
        val list = if (src in chatPictures) chatPictures else listOf(src)
        pictures = list to list.indexOf(src)
    }
}

val LocalMediaHost = staticCompositionLocalOf<MediaHost?> { null }

private fun isData(src: String) = src.startsWith("data:")

private fun dataBytes(src: String): ByteArray = Base64.decode(src.substringAfter(','), Base64.DEFAULT)

private fun fileName(src: String): String =
    if (isData(src)) "picture_${src.length}." + src.substringAfter("data:image/").substringBefore(';').replace("jpeg", "jpg")
    else src.substringAfterLast('/')

private suspend fun sourceBytes(api: Api, src: String): ByteArray = if (isData(src)) dataBytes(src) else api.mediaBytes(src)

/** Decoded pictures, by source and size, within an eighth of the app's memory. */
private val pictureCache = object : LruCache<String, Bitmap>((Runtime.getRuntime().maxMemory() / 8).toInt()) {
    override fun sizeOf(key: String, value: Bitmap) = value.byteCount
}

/** The picture scaled down by halves until neither side is much over [maxSide] (an upscaled 4K picture is 33 MB decoded). */
private suspend fun loadPicture(api: Api, src: String, maxSide: Int): Bitmap = withContext(Dispatchers.IO) {
    val key = "$maxSide ${src.length} ${src.takeLast(96)}"
    pictureCache.get(key) ?: run {
        val bytes = sourceBytes(api, src)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxSide) sample *= 2
        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, BitmapFactory.Options().apply { inSampleSize = sample })
            ?: throw IllegalStateException("not a picture")
        pictureCache.put(key, bmp)
        bmp
    }
}

private class Loaded(val bitmap: Bitmap?, val error: String?)

@Composable
private fun rememberPicture(api: Api, src: String, maxSide: Int): Loaded {
    val state by produceState(Loaded(null, null), api, src, maxSide) {
        value = try {
            Loaded(loadPicture(api, src, maxSide), null)
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Throwable) {
            Loaded(null, e.message ?: "could not load it")
        }
    }
    return state
}

/** A picture in the chat; a tap opens it full screen. */
@Composable
fun ChatPicture(src: String, alt: String, mod: Modifier = Modifier.fillMaxWidth()) {
    val host = LocalMediaHost.current ?: return
    val p = rememberPicture(host.api, src, 1280)
    val bmp = p.bitmap
    if (bmp != null) Image(
        bmp.asImageBitmap(), contentDescription = alt.ifBlank { "picture" },
        modifier = mod.heightIn(max = 420.dp).aspectRatio(bmp.width.toFloat() / bmp.height.coerceAtLeast(1))
            .clip(RoundedCornerShape(10.dp)).clickable { host.openPicture(src) },
        contentScale = ContentScale.Fit
    ) else Box(
        mod.height(120.dp).background(MaterialTheme.colorScheme.surface, RoundedCornerShape(10.dp)),
        contentAlignment = Alignment.Center
    ) {
        if (p.error == null) CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 2.dp)
        else Text("Could not show this picture: ${p.error}", style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(10.dp))
    }
}

/** A video or a 3-D model in the chat: a card that opens it. */
@Composable
private fun OpenCard(mark: String, name: String, what: String, onOpen: () -> Unit) {
    Row(
        Modifier.fillMaxWidth()
            .background(MaterialTheme.colorScheme.surface, RoundedCornerShape(10.dp))
            .clickable { onOpen() }.padding(horizontal = 12.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text(mark, style = MaterialTheme.typography.headlineMedium)
        Column(Modifier.weight(1f)) {
            Text(name, style = MaterialTheme.typography.titleSmall)
            Text(what, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
fun MediaBlock(alt: String, path: String) {
    val host = LocalMediaHost.current ?: return
    val name = alt.ifBlank { path.substringAfterLast('/') }
    when (mediaKind(path)) {
        MediaKind.IMAGE -> ChatPicture(path, alt)
        MediaKind.VIDEO -> OpenCard("▶", name, "Video · tap to play") { host.video = path }
        MediaKind.MODEL ->
            if (path.endsWith(".step", true) || path.endsWith(".stp", true)) OpenCard("🧊", name, "STEP wireframe (edges only, no surfaces) · tap to open") { host.model = path }
            else ModelCard(host, name, path)
    }
}

/** One preview drawn at a time: a large mesh takes a few hundred MB while it is read and drawn. */
private val previewTurn = kotlinx.coroutines.sync.Mutex()

/** The preview of an STL or OBJ of the PC's outputs folder (ModelThumb.kt), kept with the pictures. */
private suspend fun loadModelPreview(api: Api, path: String): Bitmap {
    val key = "model $path"
    pictureCache.get(key)?.let { return it }
    return previewTurn.withLock {
        pictureCache.get(key) ?: withContext(Dispatchers.Default) {
            val bytes = api.mediaBytes(path)
            val w = 720
            val h = 450
            val px = renderMesh(parseMesh(path, bytes), w, h)
            Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888).also { pictureCache.put(key, it) }
        }
    }
}

/** An STL or OBJ in the chat: its preview, drawn on the phone; a tap opens the 3-D viewer. */
@Composable
private fun ModelCard(host: MediaHost, name: String, path: String) {
    val p by produceState(Loaded(null, null), path) {
        value = try {
            Loaded(loadModelPreview(host.api, path), null)
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Throwable) {
            Loaded(null, if (e is OutOfMemoryError) "the model is too large for a preview" else e.message ?: "could not draw it")
        }
    }
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surface).clickable { host.model = path }
    ) {
        Box(Modifier.fillMaxWidth().aspectRatio(8f / 5f).background(Color(0xFF121622)), contentAlignment = Alignment.Center) {
            val bmp = p.bitmap
            when {
                bmp != null -> Image(bmp.asImageBitmap(), contentDescription = "preview of $name", modifier = Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
                p.error != null -> Text("No preview: ${p.error}", color = Color(0xFF8492A6), style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(12.dp))
                else -> CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 2.dp)
            }
        }
        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Text(name, style = MaterialTheme.typography.titleSmall)
            Text("3-D model · tap to rotate and inspect", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/** The media a tool's result names: pictures as small thumbnails in a row, videos and models as cards. */
@Composable
fun MediaStrip(paths: List<String>) {
    if (paths.isEmpty() || LocalMediaHost.current == null) return
    val pictures = paths.filter { mediaKind(it) == MediaKind.IMAGE }
    if (pictures.isNotEmpty()) Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        pictures.forEach { ChatPicture(it, it.substringAfterLast('/'), Modifier.width(150.dp)) }
    }
    paths.filter { mediaKind(it) != MediaKind.IMAGE }.forEach { MediaBlock("", it) }
}

/** Puts a picture in the phone's gallery (Pictures/ShadowZero), or on Android 9 and older in the app's own pictures folder; says where. */
fun savePicture(ctx: Context, name: String, bytes: ByteArray): String {
    val safe = name.replace(Regex("[^A-Za-z0-9_.-]"), "_").ifBlank { "picture.png" }
    val mime = when (safe.substringAfterLast('.').lowercase()) { "jpg", "jpeg" -> "image/jpeg"; "webp" -> "image/webp"; "gif" -> "image/gif"; else -> "image/png" }
    return if (Build.VERSION.SDK_INT >= 29) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, safe)
            put(MediaStore.Images.Media.MIME_TYPE, mime)
            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/ShadowZero")
        }
        val uri = ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: throw IllegalStateException("the gallery refused it")
        ctx.contentResolver.openOutputStream(uri)!!.use { it.write(bytes) }
        "Saved to Pictures/ShadowZero"
    } else {
        val file = File(ctx.getExternalFilesDir(Environment.DIRECTORY_PICTURES), safe)
        file.writeBytes(bytes)
        "Saved to ${file.absolutePath}"
    }
}

private val FULL_SCREEN = DialogProperties(usePlatformDefaultWidth = false)

/** Whatever the chat has opened, drawn over it. */
@Composable
fun MediaOverlays(host: MediaHost) {
    host.pictures?.let { (list, at) -> PictureViewer(host.api, list, at) { host.pictures = null } }
    host.model?.let { path -> ModelViewer(host.api, path) { host.model = null } }
    host.video?.let { path -> VideoViewer(host.api, path) { host.video = null } }
}

/** Full screen: swipe between the chat's pictures, pinch or double-tap to zoom, drag when zoomed, save to the gallery. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun PictureViewer(api: Api, list: List<String>, at: Int, onClose: () -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val pager = rememberPagerState(initialPage = at.coerceIn(0, list.size - 1)) { list.size }
    var zoomed by remember { mutableStateOf(false) }
    Dialog(onDismissRequest = onClose, properties = FULL_SCREEN) {
        Column(Modifier.fillMaxSize().background(Color(0xFF05070C))) {
            Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onClose) { Text("Close", color = Color.White) }
                Text(
                    if (list.size > 1) "${pager.currentPage + 1} of ${list.size}" else "",
                    color = Color(0xFF8492A6), modifier = Modifier.weight(1f).padding(start = 8.dp)
                )
                TextButton(onClick = {
                    val src = list[pager.currentPage]
                    scope.launch {
                        val said = try {
                            val bytes = sourceBytes(api, src)
                            withContext(Dispatchers.IO) { savePicture(ctx, fileName(src), bytes) }
                        } catch (e: Exception) { "Could not save it: ${e.message}" }
                        Toast.makeText(ctx, said, Toast.LENGTH_SHORT).show()
                    }
                }) { Text("Save", color = Color.White) }
            }
            HorizontalPager(state = pager, userScrollEnabled = !zoomed, modifier = Modifier.weight(1f).fillMaxWidth()) { page ->
                ZoomPicture(api, list[page], shown = pager.currentPage == page) { if (pager.currentPage == page) zoomed = it }
            }
        }
    }
}

@Composable
private fun ZoomPicture(api: Api, src: String, shown: Boolean, onZoomed: (Boolean) -> Unit) {
    val p = rememberPicture(api, src, 2560)
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    // a page swiped away starts fitted again
    LaunchedEffect(shown) { if (!shown) { scale = 1f; offset = Offset.Zero } }
    LaunchedEffect(scale > 1.01f, shown) { if (shown) onZoomed(scale > 1.01f) }
    Box(
        Modifier.fillMaxSize()
            .pointerInput(src) {
                detectTapGestures(onDoubleTap = { if (scale > 1.01f) { scale = 1f; offset = Offset.Zero } else scale = 2.5f })
            }
            .pointerInput(src) {
                // one finger on a fitted picture is left to the pager (swipe); two fingers, or any finger once zoomed, move the picture
                awaitEachGesture {
                    awaitFirstDown(requireUnconsumed = false)
                    do {
                        val event = awaitPointerEvent()
                        if (event.changes.count { it.pressed } > 1 || scale > 1.01f) {
                            scale = (scale * event.calculateZoom()).coerceIn(1f, 8f)
                            val limit = Offset(size.width * (scale - 1f) / 2f, size.height * (scale - 1f) / 2f)
                            val next = offset + event.calculatePan()
                            offset = Offset(next.x.coerceIn(-limit.x, limit.x), next.y.coerceIn(-limit.y, limit.y))
                            event.changes.forEach { if (it.position != it.previousPosition) it.consume() }
                        }
                    } while (event.changes.any { it.pressed })
                }
            },
        contentAlignment = Alignment.Center
    ) {
        val bmp = p.bitmap
        if (bmp != null) Image(
            bmp.asImageBitmap(), contentDescription = "picture", contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize().graphicsLayer {
                scaleX = scale; scaleY = scale; translationX = offset.x; translationY = offset.y
            }
        ) else if (p.error == null) CircularProgressIndicator() else Text("Could not show this picture: ${p.error}", color = Color.White, modifier = Modifier.padding(24.dp))
    }
}

/** What the viewer page asks of the app (viewer-shim.js).  Called on the web view's own thread. */
private class ViewerBridge(private val view: WebView, private val onClose: () -> Unit) {
    @JavascriptInterface
    fun close() { view.post { onClose() } }

    @JavascriptInterface
    fun savePng(dataUrl: String, name: String) {
        val said = try { savePicture(view.context, name, dataBytes(dataUrl)) } catch (e: Exception) { "Could not save it: ${e.message}" }
        view.post { Toast.makeText(view.context, said, Toast.LENGTH_SHORT).show() }
    }
}


private fun refused(code: Int, why: String) =
    WebResourceResponse("text/plain", "utf-8", code, why, emptyMap(), ByteArrayInputStream(ByteArray(0)))

/** The PC page's 3-D viewer (assets/viewer.html, cut from ui.rs when the app is built) in a web view of its own.  The view reaches nothing
 *  by itself: its one kind of request, a model of the outputs folder, is made here with the token; every other address is refused. */
@SuppressLint("SetJavaScriptEnabled")
@Composable
private fun ModelViewer(api: Api, path: String, onClose: () -> Unit) {
    Dialog(onDismissRequest = onClose, properties = FULL_SCREEN) {
        AndroidView(
            modifier = Modifier.fillMaxSize().background(Color(0xFF090A0F)),
            factory = { ctx ->
                // the page, with the model to open written into it, served at https://shadow.invalid/viewer.html by the interceptor below
                val page = ctx.assets.open("viewer.html").bufferedReader().use { it.readText() }
                    .replace("__MODEL__", path.filter { it.isLetterOrDigit() || it in "/_.-" })
                WebView(ctx).apply {
                    settings.javaScriptEnabled = true
                    settings.allowFileAccess = false
                    settings.allowContentAccess = false
                    setBackgroundColor(android.graphics.Color.rgb(9, 10, 15))
                    addJavascriptInterface(ViewerBridge(this, onClose), "ShadowApp")
                    webViewClient = object : WebViewClient() {
                        // the viewer's own page loads; no other page can replace it
                        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) =
                            viewerRoute(request.url.scheme, request.url.host, request.url.path, "GET") != ViewerRoute.PAGE

                        // the web view asks this for its page too (0.2.0 refused it: "Webpage not available"), then for the model
                        override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse {
                            val url: Uri = request.url
                            val file = url.path ?: ""
                            when (viewerRoute(url.scheme, url.host, file, request.method)) {
                                ViewerRoute.REFUSE -> return refused(404, "Not Found")
                                ViewerRoute.PAGE -> return WebResourceResponse("text/html", "utf-8", 200, "OK", mapOf("Cache-Control" to "no-store"),
                                    ByteArrayInputStream(page.toByteArray(Charsets.UTF_8)))
                                ViewerRoute.MODEL -> {}
                            }
                            return try {
                                val resp = OK.newCall(api.mediaRequest(file)).execute()
                                if (!resp.isSuccessful) { val code = resp.code; resp.close(); refused(if (code in 400..599) code else 502, "Refused") }
                                else WebResourceResponse("application/octet-stream", null, 200, "OK", emptyMap(), resp.body!!.byteStream())
                            } catch (e: Exception) {
                                refused(502, "Unreachable")
                            }
                        }
                    }
                    loadUrl("https://$VIEWER_ORIGIN$VIEWER_PAGE")
                }
            },
            onRelease = { it.destroy() }
        )
    }
}

/** A video of the outputs folder, streamed with the token. */
@Composable
private fun VideoViewer(api: Api, path: String, onClose: () -> Unit) {
    Dialog(onDismissRequest = onClose, properties = FULL_SCREEN) {
        Column(Modifier.fillMaxSize().background(Color.Black)) {
            TextButton(onClick = onClose) { Text("Close", color = Color.White) }
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                AndroidView(factory = { ctx ->
                    VideoView(ctx).apply {
                        val controls = MediaController(ctx)
                        controls.setAnchorView(this)
                        setMediaController(controls)
                        val request = api.mediaRequest(path)
                        val headers = request.headers.names().associateWith { request.header(it) ?: "" }
                        setVideoURI(Uri.parse(request.url.toString()), headers)
                        setOnPreparedListener { start() }
                        setOnErrorListener { _, _, _ -> Toast.makeText(ctx, "Could not play this video", Toast.LENGTH_SHORT).show(); true }
                    }
                }, onRelease = { it.stopPlayback() })
            }
        }
    }
}
