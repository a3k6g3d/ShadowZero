package com.shadowzero.remote

import kotlinx.serialization.json.*
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The merge that lets the PC page and this app chat in ONE session without overwriting each other.
 * Both windows only ever append to a saved session, so the first place their copies differ is where
 * one wrote a turn the other has not, and everything before it is shared (commonPrefixOf).  The
 * phone keeps the server's copy as it was saved - including a turn the page made with a picture in
 * it, whose parts survive untouched - and appends only its own turns past that point, so nothing
 * already saved is written twice (mergeHistories).  These cases are the two windows' real shapes.
 */
class ChatMergeTest {

    @Test
    fun theSharedPartIsEverythingUpToTheFirstTurnTheyDifferOn() {
        val shared = listOf(Msg("user", "hi"), Msg("assistant", "hello"))
        assertEquals(2, commonPrefixOf(shared, shared))
        // both grew from the same start, then each wrote its own answer: only the user turn is shared
        val page = listOf(Msg("user", "hi"), Msg("assistant", "the page's answer"))
        val phone = listOf(Msg("user", "hi"), Msg("assistant", "the phone's answer"))
        assertEquals(1, commonPrefixOf(page, phone))
        // the page drops the thinking when it re-saves a turn the phone wrote: same text, no
        // thinking.  That turn still counts as shared (turnEquals ignores reasoning), so the merge
        // does NOT write the phone's copy of it again - which is why the thinking is not compared
        val withThink = listOf(Msg("user", "hi"), Msg("assistant", "A", reasoning = "why"))
        val without = listOf(Msg("user", "hi"), Msg("assistant", "A"))
        assertEquals(2, commonPrefixOf(withThink, without))
    }

    @Test
    fun bothWindowsTurnsSurviveWhenThePageChattedFirst() {
        // the server holds the page's turn the phone never saw; the phone wrote its own after the
        // shared user turn - the merge keeps the page's turn AND appends the phone's, in that order
        val serverRaw = Json.parseToJsonElement(
            """[{"role":"user","content":"hi"},{"role":"assistant","content":"A page turn"}]"""
        ).jsonArray
        val phone = listOf(Msg("user", "hi"), Msg("assistant", "B phone turn"))
        val (merged, k) = mergeHistories(serverRaw, phone)
        assertEquals(1, k)  // only the user turn was shared
        val msgs = historyToMsgs(merged)
        assertEquals(listOf("user", "assistant", "assistant"), msgs.map { it.role })
        assertEquals(listOf("hi", "A page turn", "B phone turn"), msgs.map { it.content })
    }

    @Test
    fun thePhoneContinuingASavedChatAddsOnlyItsNewTurnsNoDuplication() {
        // the phone opened a chat the page had saved and kept it going: the server's copy is the
        // phone's own prefix, so the merge is exactly the phone's history with nothing repeated
        val serverRaw = Json.parseToJsonElement(
            """[{"role":"user","content":"hi"},{"role":"assistant","content":"A"}]"""
        ).jsonArray
        val phone = listOf(Msg("user", "hi"), Msg("assistant", "A"),
            Msg("user", "again"), Msg("assistant", "B"))
        val (merged, k) = mergeHistories(serverRaw, phone)
        assertEquals(2, k)  // the whole server copy was shared - nothing to adopt
        assertEquals(phone.map { it.content }, historyToMsgs(merged).map { it.content })
    }

    @Test
    fun aPageTurnWithAPictureKeepsItsPartsAndStillCountsAsShared() {
        // a chat made on the PC with a picture stores its user turn as parts; the phone reads it
        // flattened (historyToMsgs), so the flattened text matches and the turn counts as shared,
        // yet the merge writes the page's RAW parts turn back untouched (the picture survives)
        val serverRaw = Json.parseToJsonElement(
            """[{"role":"user","content":[{"type":"text","text":"look"},
               {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAA"}},
               {"type":"text","text":"pic"}]}]"""
        ).jsonArray
        assertEquals("look pic", historyToMsgs(serverRaw)[0].content)
        val phone = listOf(Msg("user", "look pic"))  // what the phone read back
        val (merged, k) = mergeHistories(serverRaw, phone)
        assertEquals(1, k)
        assertEquals(1, merged.size)  // nothing appended - the phone had no new turns
        // the page's parts turn is written back untouched (a plain-text turn would throw here,
        // and the picture's data URL is still in the parts) - kotlinx has no isJsonArray helper
        val parts = merged[0].jsonObject["content"]!!.jsonArray
        assertEquals("text", parts[0].jsonObject["type"]?.jsonPrimitive?.content)
        assertEquals("data:image/jpeg;base64,AAA",
            parts[1].jsonObject["image_url"]?.jsonObject?.get("url")?.jsonPrimitive?.content)
        assertEquals("look pic", historyToMsgs(merged)[0].content)
    }

    @Test
    fun savingTheMergedChatAgainAddsNothing() {
        // after the phone adopted the merged conversation (the page chatted first) it saves again:
        // its copy now equals the server's, so the second merge appends nothing - no turn twice
        val after = Json.parseToJsonElement(
            """[{"role":"user","content":"hi"},{"role":"assistant","content":"A page turn"},
               {"role":"assistant","content":"B phone turn"}]"""
        ).jsonArray
        val phone = historyToMsgs(after)  // the phone adopted exactly this
        val (merged, k) = mergeHistories(after, phone)
        assertEquals(3, k)
        assertEquals(3, merged.size)  // nothing added
        assertEquals(listOf("hi", "A page turn", "B phone turn"),
            historyToMsgs(merged).map { it.content })
    }
}
