package com.example.local_llm

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OutputGuardTest {
    private val intro = "The knight rode on towards the old tower. "

    @Test
    fun cutsAWordLoopAfterItsFirstCopy() {
        val cut = RepetitionGuard.withoutLoop(intro + "the ".repeat(500))

        assertTrue(cut.startsWith(intro.trim()))
        assertTrue(cut.length < intro.length + 10)
    }

    @Test
    fun cutsASentenceLoopAndAPartialLastCopy() {
        val sentence = "I will wait for you by the gate until the sun goes down. "
        val cut = RepetitionGuard.withoutLoop(intro + sentence.repeat(40) + "I will wa")

        assertTrue(cut.length < intro.length + 2 * sentence.length)
    }

    @Test
    fun cutsALoopInTextWithoutSpaces() {
        assertTrue(RepetitionGuard.withoutLoop("我们走吧。".repeat(400)).length <= 10)
    }

    @Test
    fun cutsARunawayRunOfNewlines() {
        assertTrue(RepetitionGuard.withoutLoop(intro + "\n".repeat(5_000)).length <= intro.length)
    }

    @Test
    fun leavesOrdinaryRepetitionAlone() {
        val table = "| Name | Value |\n|------|-------|\n" +
            (1..200).joinToString("") { "| item $it | yes |\n" }
        val list = (1..200).joinToString("") { "$it. Repeat the exercise.\n" }
        val chorus = "And we sail away, away, over the grey and silver sea,\n".repeat(4).repeat(3)
        val zeros = "val grid = intArrayOf(" + "0, ".repeat(600)
        val rule = intro + "-".repeat(2_000)
        val laugh = intro + "ha ".repeat(30)

        listOf(table, list, chorus, zeros, rule, laugh).forEach { assertNull(RepetitionGuard.loopCut(it)) }
    }

    @Test
    fun stopsAStreamedLoopAndKeepsOneCopy() = runBlocking {
        var cancelled = 0
        var sent = 0
        val result = streamGuarded(OutputGuard.REPLY_MAX_CHARS, { cancelled++ }, {}) { watched ->
            val text = StringBuilder(intro)
            while (cancelled == 0 && sent < 10_000) {
                sent++
                watched(BackendResponse(text.append("the ").toString()))
            }
            // LiteRT reports a cancel by throwing.
            throw CancellationException("cancelled")
        }

        assertEquals(1, cancelled)
        assertTrue(sent < 500)
        assertEquals(OutputStop.LOOP, result.stoppedBy)
        assertTrue(result.text.length < intro.length + 10)
    }

    @Test
    fun stopsALoopInTheThinkingText() = runBlocking {
        var cancelled = false
        val result = streamGuarded(OutputGuard.REPLY_MAX_CHARS, { cancelled = true }, {}) { watched ->
            val thought = StringBuilder()
            while (!cancelled && thought.length < 20_000) {
                watched(BackendResponse(text = "", thinkingText = thought.append("wait, ").toString()))
            }
            BackendResponse(text = "", thinkingText = thought.toString())
        }

        assertEquals(OutputStop.LOOP, result.stoppedBy)
        assertEquals("", result.text)
        assertTrue(result.thinkingText.orEmpty().length < 20)
    }

    @Test
    fun capsAReplyThatNeverEnds() = runBlocking {
        var cancelled = false
        val result = streamGuarded(500, { cancelled = true }, {}) { watched ->
            val text = StringBuilder()
            var word = 0
            while (!cancelled) watched(BackendResponse(text.append("word").append(word++).append(' ').toString()))
            BackendResponse(text.toString())
        }

        assertEquals(OutputStop.LENGTH, result.stoppedBy)
        assertEquals(500, result.text.length)
    }

    @Test
    fun passesAnEmptyReplyThrough() = runBlocking {
        val result = streamGuarded(500, { error("not stopped") }, {}) { BackendResponse("") }

        assertEquals("", result.text)
        assertNull(result.stoppedBy)
    }

    @Test(expected = IllegalStateException::class)
    fun passesEngineErrorsOn(): Unit = runBlocking {
        streamGuarded(500, {}, {}) { throw IllegalStateException("engine") }
        Unit
    }

    @Test
    fun anUnansweredTurnIsNotSentToTheModel() {
        val turns = listOf(
            ChatTurn(role = ChatRole.USER, text = "hello"),
            ChatTurn(role = ChatRole.ASSISTANT, text = "", notice = ReplyNotice.NO_REPLY)
        )

        assertEquals(listOf("hello"), turns.asModelMemoryTurns().map { it.text })
    }
}
