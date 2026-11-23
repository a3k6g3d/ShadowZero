package com.shadowzero.remote

import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** The lines of `/v1/events?kinds=session,live` (lib.rs sse_events, events.rs), read the way the
 *  phone's watcher reads them. */
class LiveSyncTest {

    @Test
    fun aDataLineIsAnEvent() {
        val ev = parseEventLine("""data: {"kind":"live","session":"c1","client":"page-x","content":"Hi"}""")!!
        assertEquals("live", ev["kind"]!!.jsonPrimitive.content)
        assertEquals("Hi", ev["content"]!!.jsonPrimitive.content)
        val s = parseEventLine("""data: {"kind":"session","id":"c1","client":null}""")!!
        assertEquals("c1", s["id"]!!.jsonPrimitive.content)
    }

    @Test
    fun thePingCommentBlankLinesAndJunkAreNotEvents() {
        assertNull(parseEventLine(": ping"))
        assertNull(parseEventLine(""))
        assertNull(parseEventLine("data: not json"))
        assertNull(parseEventLine("event: x"))
    }

    @Test
    fun theEndMarkerIsTheEmptyObject() {
        assertEquals(0, parseEventLine("data: [DONE]")!!.size)
    }
}
