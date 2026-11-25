package com.shadowzero.remote

import android.content.Context
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.dataStore by preferencesDataStore(name = "settings")

val KEY_URL = stringPreferencesKey("url")
val KEY_TOKEN = stringPreferencesKey("token")
val KEY_THEME = stringPreferencesKey("theme")
val KEY_EFFORT = stringPreferencesKey("effort")
val KEY_PROJECT_ORDER = stringPreferencesKey("project_order")

/** Saved server address, pairing token, appearance theme and thinking effort. */
class Settings(private val ctx: Context) {
    val url: Flow<String> = ctx.dataStore.data.map { it[KEY_URL] ?: "" }
    val token: Flow<String> = ctx.dataStore.data.map { it[KEY_TOKEN] ?: "" }
    /** "system" (follow the device), "light" or "dark". */
    val theme: Flow<String> = ctx.dataStore.data.map { it[KEY_THEME] ?: "system" }
    /** "off", "low", "medium", "high" or "xhigh"; the page defaults to medium. */
    val effort: Flow<String> = ctx.dataStore.data.map { it[KEY_EFFORT] ?: "medium" }

    /** The order the user gave the projects (their ids, comma separated); empty until one is moved. */
    val projectOrder: Flow<List<String>> = ctx.dataStore.data.map { p -> (p[KEY_PROJECT_ORDER] ?: "").split(',').filter { it.isNotEmpty() } }

    suspend fun setProjectOrder(ids: List<String>) {
        ctx.dataStore.edit { it[KEY_PROJECT_ORDER] = ids.joinToString(",") }
    }

    suspend fun save(url: String, token: String) {
        ctx.dataStore.edit {
            it[KEY_URL] = url.trimEnd('/')
            it[KEY_TOKEN] = token
        }
    }

    suspend fun setTheme(mode: String) {
        ctx.dataStore.edit { it[KEY_THEME] = mode }
    }

    suspend fun setEffort(level: String) {
        ctx.dataStore.edit { it[KEY_EFFORT] = level }
    }

    /** Unpair: drop the address and token but keep the chosen theme. */
    suspend fun clear() {
        ctx.dataStore.edit {
            it.remove(KEY_URL)
            it.remove(KEY_TOKEN)
        }
    }
}
