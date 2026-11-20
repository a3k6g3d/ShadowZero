package com.shadowzero.remote

import java.net.ConnectException
import java.net.NoRouteToHostException
import java.net.SocketTimeoutException
import java.net.UnknownHostException

// How the app reaches the PC, in plain Kotlin (no Android classes, so JVM unit tests run it): what the user typed becomes an address, and a failed connection becomes a
// sentence that says what to do about it.  Away from home the way in is Tailscale, so a Tailscale address that does not answer is told apart from a LAN one.

const val DEFAULT_PORT = 8081
const val TAILSCALE_PACKAGE = "com.tailscale.ipn"

/**
 * What the user typed as a base address: `100.95.23.34` -> `http://100.95.23.34:8081`; a scheme is kept, a port is kept, a path and a trailing slash are dropped.
 * `https://` without a port stays without one (443).  Null when it is not an address.
 */
fun normalizeAddress(input: String): String? {
    var s = input.trim()
    if (s.isEmpty() || s.any { it.isWhitespace() }) return null
    val scheme = when {
        s.startsWith("http://", ignoreCase = true) -> "http"
        s.startsWith("https://", ignoreCase = true) -> "https"
        "://" in s -> return null
        else -> "http"
    }
    if ("://" in s) s = s.substringAfter("://")
    s = s.substringBefore('/').substringBefore('?').substringBefore('#')
    if (s.isEmpty()) return null
    val host: String
    var portText: String? = null
    if (s.startsWith("[")) {
        val end = s.indexOf(']')
        if (end < 0) return null
        host = s.substring(0, end + 1)
        val rest = s.substring(end + 1)
        if (rest.isNotEmpty()) {
            if (!rest.startsWith(":")) return null
            portText = rest.substring(1)
        }
        if (host.length <= 2 || !host.drop(1).dropLast(1).all { it.isLetterOrDigit() || it == ':' || it == '.' }) return null
    } else {
        host = s.substringBefore(':')
        if (':' in s) portText = s.substringAfter(':')
        if (host.isEmpty() || !host.all { it.isLetterOrDigit() || it == '.' || it == '-' } || host.startsWith('.') || host.endsWith('.')) return null
    }
    val port: Int? = if (portText == null) null else (portText.toIntOrNull() ?: return null).also { if (it !in 1..65535) return null }
    return when {
        port != null -> "$scheme://$host:$port"
        scheme == "https" -> "https://$host"
        else -> "http://$host:$DEFAULT_PORT"
    }
}

/** The host of a base address made by [normalizeAddress]. */
fun hostOf(base: String): String {
    val s = base.substringAfter("://").substringBefore('/')
    return if (s.startsWith("[")) s.substring(0, s.indexOf(']') + 1) else s.substringBefore(':')
}

/** A Tailscale address: 100.64.0.0/10 (what Tailscale hands out), a `.ts.net` name, or the tailnet's IPv6 prefix. */
fun isTailnetHost(host: String): Boolean {
    val h = host.trim().lowercase().removePrefix("[").removeSuffix("]")
    if (h.endsWith(".ts.net")) return true
    if (h.startsWith("fd7a:115c:a1e0")) return true
    val p = h.split('.')
    if (p.size != 4) return false
    val n = p.map { it.toIntOrNull() ?: return false }
    return n[0] == 100 && n[1] in 64..127 && n[2] in 0..255 && n[3] in 0..255
}

/** What a probe of the server found. */
sealed class Probe {
    /** ShadowZero answered; [engine] is what its /health says about the model (`ok`, `loading`, `parked`, `error`), when that could be read. */
    data class Up(val engine: String? = null) : Probe()
    /** The address is there and nothing listens on the port. */
    data object Refused : Probe()
    /** No answer at all: a timeout, no route (the usual look of Tailscale being off, a wrong address, or a firewall). */
    data object Silent : Probe()
    data object UnknownName : Probe()
    data class Http(val code: Int) : Probe()
    data class Other(val message: String) : Probe()
}

/**
 * A failed call as a [Probe].  OkHttp wraps what `java.net` threw ("Failed to connect to /10.0.0.2:8081", the cause says "Connection refused"), so the whole chain of causes
 * is read, not the first exception: looking only at the top one called every refused connection a silent one (found by a test against a real closed port).
 */
fun classify(t: Throwable): Probe {
    val chain = generateSequence(t) { it.cause }.take(8).toList()
    val text = chain.joinToString(" | ") { (it.message ?: "").lowercase() }
    return when {
        chain.any { it is UnknownHostException } -> Probe.UnknownName
        "refused" in text -> Probe.Refused
        chain.any { it is SocketTimeoutException || it is NoRouteToHostException || it is ConnectException } ||
            "unreachable" in text || "timed out" in text || "no route" in text -> Probe.Silent
        else -> Probe.Other(t.message ?: t.toString())
    }
}

/** The answer to a connection test: whether it worked, what to tell the user, and whether to offer a button that opens the Tailscale app. */
data class Diagnosis(val ok: Boolean, val text: String, val offerTailscale: Boolean = false)

fun diagnoseBadAddress() = Diagnosis(false, "That isn't an address. Type the PC's Tailscale address, for example 100.95.23.34 (the desktop's Settings -> Remote access shows it).")

/**
 * [base]: the address that was tried (made by [normalizeAddress]); [vpnActive]: whether the phone has a VPN up (Tailscale is one: when it is off a Tailscale address
 * cannot answer).
 */
fun diagnose(base: String, probe: Probe, vpnActive: Boolean): Diagnosis {
    val host = hostOf(base)
    val tail = isTailnetHost(host)
    return when (probe) {
        is Probe.Up -> Diagnosis(
            true,
            "Connected to ShadowZero at $base" + (if (tail && vpnActive) " over Tailscale" else "") + when (probe.engine) {
                null, "ok" -> "."
                "loading" -> ". The model is still loading on the PC: chats work when it is ready."
                "parked" -> ". The engine is parked (Status -> Resume engine)."
                else -> ". The PC's engine reports an error: look at ShadowZero on the PC."
            }
        )
        Probe.Refused -> Diagnosis(
            false,
            "The PC answered, but nothing is listening on that port. Is ShadowZero running on the PC, and started with --host 0.0.0.0 --port $DEFAULT_PORT? (The launcher's extra flags take the same.)"
        )
        Probe.UnknownName -> Diagnosis(
            false,
            "The phone doesn't know the name \"$host\". Use the PC's Tailscale number (100.x.x.x) from the desktop's Settings -> Remote access; a name only works when Tailscale's MagicDNS is on."
        )
        is Probe.Http -> Diagnosis(false, "The address answered with an error (HTTP ${probe.code}). It may not be ShadowZero, or the port may be wrong.")
        is Probe.Other -> Diagnosis(false, "Could not connect: ${probe.message}")
        Probe.Silent -> when {
            tail && !vpnActive -> Diagnosis(
                false,
                "$host is a Tailscale address, but Tailscale isn't connected on this phone. Open Tailscale, switch it on, and try again.",
                offerTailscale = true
            )
            tail -> Diagnosis(
                false,
                "Tailscale is on, but the PC at $host didn't answer. Check that the PC is awake and shows as connected in Tailscale, and that ShadowZero is running on it with --host 0.0.0.0."
            )
            else -> Diagnosis(
                false,
                "Nothing answered at $host. Is the phone on the same Wi-Fi as the PC? Away from home use the PC's Tailscale address (100.x.x.x) with Tailscale switched on.",
                offerTailscale = !vpnActive
            )
        }
    }
}

/** A failed request as a sentence: the HTTP errors say what the server said; the connection failures are [diagnose]d. */
fun explainFailure(base: String, e: Throwable, vpnActive: Boolean): String {
    if (e is ApiException) return "The PC answered with an error (HTTP ${e.code}): ${e.message.take(200)}"
    val b = normalizeAddress(base) ?: return e.message ?: e.toString()
    val p = classify(e)
    if (p is Probe.Other) return e.message ?: e.toString()
    return diagnose(b, p, vpnActive).text
}
