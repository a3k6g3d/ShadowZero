package com.shadowzero.remote

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.filled.Person
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val settings = Settings(applicationContext)
        setContent {
            val themeMode by settings.theme.collectAsState(initial = "system")
            val dark = when (themeMode) {
                "dark" -> true
                "light" -> false
                else -> isSystemInDarkTheme()
            }
            MaterialTheme(colorScheme = if (dark) darkColorScheme() else lightColorScheme()) {
                // Android 15+ forces edge-to-edge and adjustResize no longer resizes the window:
                // the keyboard has to be taken as an inset, or it covers the input row and nav bar.
                Box(Modifier.fillMaxSize().imePadding()) {
                    val api = remember { Api("", "") }
                    var ready by remember { mutableStateOf(false) }
                    LaunchedEffect(Unit) {
                        api.baseUrl = settings.url.first()
                        api.token = settings.token.first()
                        ready = api.baseUrl.isNotEmpty() && api.token.isNotEmpty()
                    }
                    if (!ready) {
                        PairScreen(settings, api) { ready = true }
                    } else {
                        MainScreen(api, settings) { ready = false }
                    }
                }
            }
        }
    }
}

@Composable
fun PairScreen(settings: Settings, api: Api, onPaired: () -> Unit) {
    val scope = rememberCoroutineScope()
    val ctx = LocalContext.current
    var url by remember { mutableStateOf("") }
    var pin by remember { mutableStateOf("") }
    var err by remember { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }
    Surface(Modifier.fillMaxSize()) {
        Column(
            Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text("Connect to ShadowZero", style = MaterialTheme.typography.headlineSmall)
            Text(
                "Install Tailscale on this phone and on the PC and sign in to the same account, then switch Tailscale on here. " +
                    "On the PC open ShadowZero -> Settings -> Remote access: it shows the PC's Tailscale address and a 4-digit PIN. " +
                    "Type that address and PIN below. (On your own Wi-Fi the PC's Wi-Fi address works too.)",
                style = MaterialTheme.typography.bodyMedium
            )
            OutlinedTextField(
                value = url, onValueChange = { url = it }, label = { Text("PC address") },
                placeholder = { Text("100.x.x.x  (the Tailscale address)") },
                singleLine = true, modifier = Modifier.fillMaxWidth()
            )
            ConnectionTest(url)
            OutlinedTextField(
                value = pin, onValueChange = { pin = it.filter { c -> c.isDigit() }.take(4) },
                label = { Text("PIN (4 digits)") }, singleLine = true,
                visualTransformation = PasswordVisualTransformation(), modifier = Modifier.fillMaxWidth()
            )
            Button(
                enabled = !busy && url.isNotBlank() && pin.length == 4,
                onClick = {
                    busy = true; err = null
                    scope.launch {
                        try {
                            val base = normalizeAddress(url) ?: throw IllegalArgumentException(diagnoseBadAddress().text)
                            val tok = api.pair(base, pin)
                            settings.save(base, tok)
                            onPaired()
                        } catch (e: Exception) {
                            err = if (e is IllegalArgumentException) e.message else explainFailure(url, e, vpnActive(ctx))
                        } finally { busy = false }
                    }
                }
            ) { Text(if (busy) "Pairing..." else "Pair") }
            err?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen(api: Api, settings: Settings, onUnpair: () -> Unit) {
    val app = (LocalContext.current.applicationContext as android.app.Application)
    val model: ChatModel = viewModel(factory = ChatModelFactory(api, app, settings))
    // follow the PC's chat events while the app is on screen: the chat open here shows the page's
    // turns and its reply as it streams (ChatModel.startSync); off in the background to save battery
    androidx.lifecycle.compose.LifecycleStartEffect(model) {
        model.startSync()
        onStopOrDispose { model.stopSync() }
    }
    val tab = remember { mutableStateOf(0) }
    Scaffold(
        bottomBar = {
            NavigationBar {
                NavigationBarItem(
                    selected = tab.value == 0, onClick = { tab.value = 0 },
                    icon = { Icon(Icons.Default.Person, "Chat") }, label = { Text("Chat") })
                NavigationBarItem(
                    selected = tab.value == 1, onClick = { tab.value = 1 },
                    icon = { Icon(Icons.Default.Home, "Projects") }, label = { Text("Projects") })
                NavigationBarItem(
                    selected = tab.value == 2, onClick = { tab.value = 2 },
                    icon = { Icon(Icons.Default.Info, "Status") }, label = { Text("Status") })
                NavigationBarItem(
                    selected = tab.value == 3, onClick = { tab.value = 3 },
                    icon = { Icon(Icons.AutoMirrored.Filled.List, "Memory") }, label = { Text("Memory") })
            }
        }
    ) { pad ->
        when (tab.value) {
            0 -> ChatScreen(model, api, Modifier.padding(pad))
            1 -> ProjectsScreen(api, model, settings, { tab.value = 0 }, Modifier.padding(pad))
            2 -> StatusScreen(api, settings, onUnpair, Modifier.padding(pad))
            else -> MemoryScreen(api, Modifier.padding(pad))
        }
    }
}
