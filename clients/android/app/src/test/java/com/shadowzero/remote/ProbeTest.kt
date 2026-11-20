package com.shadowzero.remote

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetSocketAddress
import java.net.ServerSocket

/** `probeServer` against a real HTTP server on this machine (the JDK's), so the exceptions OkHttp really throws are the ones classified. */
class ProbeTest {
    private var server: HttpServer? = null

    @After
    fun stop() {
        server?.stop(0)
    }

    private fun serve(vararg routes: Triple<String, Int, String>): String {
        val s = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        for ((path, code, body) in routes) {
            s.createContext(path) { ex ->
                val bytes = body.toByteArray()
                ex.responseHeaders.add("Content-Type", "application/json")
                ex.sendResponseHeaders(code, bytes.size.toLong())
                ex.responseBody.use { it.write(bytes) }
            }
        }
        s.start()
        server = s
        return "http://127.0.0.1:${s.address.port}"
    }

    private val pairStatus = Triple("/pair/status", 200, """{"paired":false,"pin_active":false}""")

    @Test
    fun aRunningServerIsUpWhateverItsEngineIsDoing() {
        assertEquals(Probe.Up("ok"), runBlocking { probeServer(serve(pairStatus, Triple("/health", 200, """{"status":"ok"}"""))) })
        server?.stop(0)
        // /health is 503 while the model loads and 500 after an engine error: the PC is reachable all the same
        assertEquals(Probe.Up("loading"), runBlocking { probeServer(serve(pairStatus, Triple("/health", 503, """{"status":"loading"}"""))) })
        server?.stop(0)
        assertEquals(Probe.Up("error"), runBlocking { probeServer(serve(pairStatus, Triple("/health", 500, """{"status":"error","error":"boom"}"""))) })
        server?.stop(0)
        // /health unreadable: still up
        assertEquals(Probe.Up(null), runBlocking { probeServer(serve(pairStatus, Triple("/health", 200, "not json"))) })
    }

    @Test
    fun somethingElseOnThePortIsNotShadowZero() {
        val p = runBlocking { probeServer(serve(Triple("/pair/status", 200, """{"hello":"world"}"""))) }
        assertTrue(p.toString(), p is Probe.Other && p.message.contains("isn't ShadowZero"))
        server?.stop(0)
        assertEquals(Probe.Http(404), runBlocking { probeServer(serve(Triple("/other", 200, "{}"))) })
    }

    @Test
    fun aClosedPortIsRefusedAndTheRightWordsFollow() {
        val port = ServerSocket(0).use { it.localPort } // free, then closed: nothing listens
        val base = "http://127.0.0.1:$port"
        val p = runBlocking { probeServer(base) }
        assertEquals(Probe.Refused, p)
        assertTrue(diagnose(base, p, false).text.contains("nothing is listening"))
    }

    @Test
    fun aNameThatDoesNotResolveIsToldAsSuch() {
        assertEquals(Probe.UnknownName, runBlocking { probeServer("http://no-such-pc.invalid:8081") })
    }

    @Test
    fun theAddressTheUserTypedWorksFromTheFieldToTheProbe() {
        val base = serve(pairStatus, Triple("/health", 200, """{"status":"ok"}"""))
        val typed = base.removePrefix("http://") // "127.0.0.1:PORT"
        val normalized = normalizeAddress(typed)
        assertEquals(base, normalized)
        val d = diagnose(normalized!!, runBlocking { probeServer(normalized) }, false)
        assertTrue(d.text, d.ok)
    }
}
