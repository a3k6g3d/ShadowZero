package com.shadowzero.remote

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

/** Whether the phone has a VPN up (Tailscale is one).  A VPN that only routes some addresses is not the default network, so every network is looked at. */
@Suppress("DEPRECATION")
fun vpnActive(ctx: Context): Boolean {
    val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return false
    return try {
        cm.allNetworks.any { cm.getNetworkCapabilities(it)?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) == true }
    } catch (e: SecurityException) {
        false
    }
}

/** Opens the Tailscale app; false when it is not installed. */
fun openTailscale(ctx: Context): Boolean {
    val intent = ctx.packageManager.getLaunchIntentForPackage(TAILSCALE_PACKAGE) ?: return false
    intent.addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK)
    return try {
        ctx.startActivity(intent)
        true
    } catch (e: Exception) {
        false
    }
}

/** A "Test connection" button for the address (as typed or as saved), with what it found and, when Tailscale looks off, a button that opens the Tailscale app. */
@Composable
fun ConnectionTest(address: String, modifier: Modifier = Modifier) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var busy by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<Diagnosis?>(null) }
    Column(modifier, Arrangement.spacedBy(6.dp)) {
        OutlinedButton(enabled = !busy, onClick = {
            busy = true; result = null
            scope.launch {
                val base = normalizeAddress(address)
                result = if (base == null) diagnoseBadAddress() else diagnose(base, probeServer(base), vpnActive(ctx))
                busy = false
            }
        }) { Text(if (busy) "Testing..." else "Test connection") }
        result?.let { d ->
            Text(d.text, color = if (d.ok) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error)
            if (d.offerTailscale) {
                Button(onClick = {
                    if (!openTailscale(ctx)) result = d.copy(
                        text = d.text + "\n\nTailscale isn't installed on this phone: install it from Google Play and sign in to the same account as the PC.",
                        offerTailscale = false
                    )
                }) { Text("Open Tailscale") }
            }
        }
    }
}
