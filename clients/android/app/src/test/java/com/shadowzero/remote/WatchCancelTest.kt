package com.shadowzero.remote

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.json.JsonObject
import okhttp3.OkHttpClient
import okhttp3.Request
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread

/** A stopped events watcher must close its connection and hand on nothing more: before 0.2.3 it kept reading (STATUS 230), and each
 *  return to the app added one more watcher appending every live delta - the PC's thinking showed each word two or three times. */
class WatchCancelTest {

    /** An events stream that never ends: an event, then a ping, every 20 ms, until the phone hangs up (counted in [closed]). */
    private class EndlessEvents : AutoCloseable {
        val server = ServerSocket(0)
        val closed = CountDownLatch(1)
        val url get() = "http://127.0.0.1:${server.localPort}/v1/events"
        init {
            thread(isDaemon = true) {
                val s = server.accept()
                s.getInputStream().bufferedReader().let { r -> while (r.readLine()?.isNotEmpty() == true) Unit }
                val out = s.getOutputStream()
                try {
                    out.write("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\n\r\n".toByteArray())
                    var n = 0
                    while (true) {
                        out.write("data: {\"kind\":\"live\",\"session\":\"c1\",\"reasoning\":\"w${n++} \"}\n\n: ping\n\n".toByteArray())
                        out.flush()
                        Thread.sleep(20)
                    }
                } catch (_: Exception) {
                    closed.countDown()
                }
            }
        }
        override fun close() = server.close()
    }

    private val client = OkHttpClient.Builder().readTimeout(45, TimeUnit.SECONDS).build()

    @Test
    fun aCancelledWatcherHangsUpAndStopsHandingOnEvents() = runBlocking {
        EndlessEvents().use { srv ->
            val seen = AtomicInteger()
            val job: Job = launch(Dispatchers.IO) {
                try { watchEventsOf(client.newCall(Request.Builder().url(srv.url).build())) { seen.incrementAndGet() } } catch (_: Exception) {}
            }
            withTimeout(5000) { while (seen.get() < 3) delay(10) }
            job.cancel()
            val finished = withTimeoutOrNull(2000) { job.join(); true } ?: false
            assertTrue("the watcher finishes when cancelled", finished)
            assertTrue("the connection is closed", srv.closed.await(2, TimeUnit.SECONDS))
            val at = seen.get()
            delay(200)
            assertEquals("no events after the cancel", at, seen.get())
        }
    }

    /** What 0.2.2 did: invokeOnCompletion { call.cancel() } inside the blocking read.  Cancelling did not stop it (kept as the record of the cause). */
    @Test
    fun theOldWayKeptReadingAfterTheCancel() = runBlocking {
        EndlessEvents().use { srv ->
            val seen = AtomicInteger()
            val call = client.newCall(Request.Builder().url(srv.url).build())
            val job: Job = launch(Dispatchers.IO) {
                try {
                    withContext(Dispatchers.IO) {
                        val done = coroutineContext[Job]?.invokeOnCompletion { call.cancel() }
                        try {
                            call.execute().use { resp ->
                                val src = resp.body!!.source()
                                while (true) {
                                    val line = src.readUtf8Line() ?: break
                                    val ev: JsonObject = parseEventLine(line) ?: continue
                                    if (ev.isEmpty()) break
                                    seen.incrementAndGet()
                                }
                            }
                        } finally { done?.dispose() }
                    }
                } catch (_: Exception) {}
            }
            withTimeout(5000) { while (seen.get() < 3) delay(10) }
            job.cancel()
            val at = seen.get()
            delay(300)
            assertTrue("the old watcher went on handing events on after its cancel", seen.get() > at)
            call.cancel() // let it go
        }
    }
}
