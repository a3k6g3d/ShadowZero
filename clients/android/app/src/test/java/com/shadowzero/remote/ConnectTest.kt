package com.shadowzero.remote

import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.net.ConnectException
import java.net.NoRouteToHostException
import java.net.SocketTimeoutException
import java.net.UnknownHostException

class ConnectTest {

    @Test
    fun anAddressTypedAnyWayBecomesABaseUrl() {
        assertEquals("http://100.95.23.34:8081", normalizeAddress("100.95.23.34"))
        assertEquals("http://100.95.23.34:8081", normalizeAddress("  100.95.23.34  "))
        assertEquals("http://100.95.23.34:8081", normalizeAddress("http://100.95.23.34:8081/"))
        assertEquals("http://100.95.23.34:9000", normalizeAddress("100.95.23.34:9000"))
        assertEquals("http://g0ds-pc.tail1234.ts.net:8081", normalizeAddress("g0ds-pc.tail1234.ts.net"))
        assertEquals("http://10.0.0.2:8081", normalizeAddress("http://10.0.0.2/some/path?x=1"))
        assertEquals("http://10.0.0.2:8081", normalizeAddress("HTTP://10.0.0.2"))
        assertEquals("https://example.com", normalizeAddress("https://example.com"))
        assertEquals("https://example.com:8443", normalizeAddress("https://example.com:8443"))
        assertEquals("http://[fd7a:115c:a1e0::1]:8081", normalizeAddress("[fd7a:115c:a1e0::1]"))
        assertEquals("http://[fd7a:115c:a1e0::1]:9000", normalizeAddress("[fd7a:115c:a1e0::1]:9000"))
    }

    @Test
    fun whatIsNotAnAddressIsRefused() {
        for (bad in listOf("", "   ", "http://", "ftp://10.0.0.2", "10.0.0.2:abc", "10.0.0.2:0", "10.0.0.2:70000", "a b", "http://10.0.0.2:", ".10.0.0.2", "[::1", "[]", "10.0.0.2:80:80x", "my pc")) {
            assertNull("'$bad'", normalizeAddress(bad))
        }
    }

    @Test
    fun tailscaleAddressesAreTold() {
        for (h in listOf("100.64.0.0", "100.95.23.34", "100.127.255.255", "g0ds-pc.tail1234.ts.net", "G0DS-PC.TAIL.TS.NET", "[fd7a:115c:a1e0::1]", "fd7a:115c:a1e0:ab12::1")) assertTrue(h, isTailnetHost(h))
        for (h in listOf("100.63.255.255", "100.128.0.1", "10.0.0.2", "192.168.1.100", "example.com", "100.95.23", "100.95.23.256", "")) assertFalse(h, isTailnetHost(h))
        assertEquals("100.95.23.34", hostOf("http://100.95.23.34:8081"))
        assertEquals("[fd7a:115c:a1e0::1]", hostOf("http://[fd7a:115c:a1e0::1]:8081"))
        assertEquals("example.com", hostOf("https://example.com"))
    }

    @Test
    fun failuresAreToldApartThroughOkHttpsWrapping() {
        assertEquals(Probe.UnknownName, classify(UnknownHostException("g0ds-pc")))
        assertEquals(Probe.Silent, classify(SocketTimeoutException("timeout")))
        assertEquals(Probe.Silent, classify(NoRouteToHostException("no route")))
        assertEquals(Probe.Silent, classify(ConnectException("failed to connect to /100.95.23.34 (port 8081) after 5000ms")))
        assertEquals(Probe.Silent, classify(ConnectException("connect failed: ENETUNREACH (Network is unreachable)")))
        assertEquals(Probe.Refused, classify(ConnectException("failed to connect to /10.0.0.2 (port 8081): connect failed: ECONNREFUSED (Connection refused)")))
        assertEquals(Probe.Refused, classify(IOException("wrapped", ConnectException("Connection refused"))))
        // what OkHttp really throws: its own message says nothing, the cause says "refused" (Windows JVM and Android)
        assertEquals(Probe.Refused, classify(ConnectException("Failed to connect to /10.0.0.2:8081").apply { initCause(ConnectException("Connection refused: no further information")) }))
        assertEquals(Probe.Refused, classify(ConnectException("Failed to connect to /10.0.0.2:8081").apply { initCause(java.io.IOException("connect failed: ECONNREFUSED (Connection refused)")) }))
        assertEquals(Probe.Silent, classify(ConnectException("Failed to connect to /100.95.23.34:8081").apply { initCause(SocketTimeoutException("connect timed out")) }))
        assertEquals(Probe.UnknownName, classify(IOException("outer", IOException("middle", UnknownHostException("x")))))
        assertEquals(Probe.Silent, classify(IOException("Read timed out")))
        assertTrue(classify(IllegalArgumentException("Expected URL scheme 'http' or 'https'")) is Probe.Other)
        assertTrue(classify(RuntimeException()) is Probe.Other)
    }

    @Test
    fun aSilentTailscaleAddressWithTailscaleOffSaysToOpenTailscale() {
        val d = diagnose("http://100.95.23.34:8081", Probe.Silent, vpnActive = false)
        assertFalse(d.ok)
        assertTrue(d.offerTailscale)
        assertTrue(d.text.contains("Tailscale isn't connected on this phone"))
    }

    @Test
    fun aSilentTailscaleAddressWithTailscaleOnBlamesThePcNotThePhone() {
        val d = diagnose("http://100.95.23.34:8081", Probe.Silent, vpnActive = true)
        assertFalse(d.ok)
        assertFalse(d.offerTailscale)
        assertTrue(d.text.contains("Tailscale is on"))
        assertTrue(d.text.contains("--host 0.0.0.0"))
    }

    @Test
    fun aSilentLanAddressSuggestsTheWifiAndTailscale() {
        val d = diagnose("http://192.168.1.100:8081", Probe.Silent, vpnActive = false)
        assertFalse(d.ok)
        assertTrue(d.text.contains("same Wi-Fi"))
        assertTrue(d.offerTailscale)
        assertFalse(diagnose("http://192.168.1.100:8081", Probe.Silent, vpnActive = true).offerTailscale)
    }

    @Test
    fun theOtherOutcomesAreSaidPlainly() {
        assertTrue(diagnose("http://10.0.0.2:8081", Probe.Up(), false).ok)
        assertTrue(diagnose("http://100.95.23.34:8081", Probe.Up("ok"), true).text.endsWith("over Tailscale."))
        assertFalse(diagnose("http://100.95.23.34:8081", Probe.Up(), false).text.contains("Tailscale"))
        // reachable, whatever the engine is doing: the connection worked
        val loading = diagnose("http://10.0.0.2:8081", Probe.Up("loading"), false)
        assertTrue(loading.ok && loading.text.contains("still loading"))
        assertTrue(diagnose("http://10.0.0.2:8081", Probe.Up("parked"), false).text.contains("parked"))
        val broken = diagnose("http://10.0.0.2:8081", Probe.Up("error"), false)
        assertTrue(broken.ok && broken.text.contains("reports an error"))
        assertTrue(diagnose("http://10.0.0.2:8081", Probe.Refused, false).text.contains("nothing is listening"))
        assertTrue(diagnose("http://g0ds-pc:8081", Probe.UnknownName, true).text.contains("100.x.x.x"))
        assertTrue(diagnose("http://10.0.0.2:8081", Probe.Http(404), false).text.contains("HTTP 404"))
        assertTrue(diagnose("http://10.0.0.2:8081", Probe.Other("boom"), false).text.contains("boom"))
        assertFalse(diagnoseBadAddress().ok)
    }

    @Test
    fun aFailedRequestIsExplainedByItsKind() {
        val vpnOff = explainFailure("http://100.95.23.34:8081", SocketTimeoutException("timeout"), false)
        assertTrue(vpnOff, vpnOff.contains("Tailscale isn't connected"))
        assertEquals("The PC answered with an error (HTTP 401): not paired", explainFailure("http://100.95.23.34:8081", ApiException(401, "not paired"), true))
        assertEquals("some other failure", explainFailure("http://100.95.23.34:8081", IllegalStateException("some other failure"), true))
        // an address that does not parse: the exception's own words
        assertEquals("timeout", explainFailure("", SocketTimeoutException("timeout"), false))
    }

    @Test
    fun aToolCallGoesOverAsAnObjectNotAString() {
        val api = Api("http://10.0.0.2:8081", "t")
        val b = api.toolExecuteBody("cmd", """{"command":"echo hello"}""", "p1")
        // the server hands this value straight to the tool (lib.rs:1254), so it must be an object
        assertEquals("cmd", b["name"]!!.jsonPrimitive.content)
        assertEquals("echo hello", b["arguments"]!!.jsonObject["command"]!!.jsonPrimitive.content)
        assertEquals("p1", b["project_id"]!!.jsonPrimitive.content)
        assertEquals(setOf("name", "arguments", "project_id"), b.keys)
        // a chat with no project: the key is absent, the way the page sends null only when it has none
        assertFalse(api.toolExecuteBody("ping", "{}", null).containsKey("project_id"))
        // arguments that are not a JSON object go over as null, which the tool reports as its own
        // missing-argument error instead of silently mis-reading a string
        assertTrue(api.toolExecuteBody("cmd", "not json", null)["arguments"] is JsonNull)
    }
}
