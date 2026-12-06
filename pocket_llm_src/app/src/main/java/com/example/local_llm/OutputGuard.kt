package com.example.local_llm

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** Why the app ended a reply before the model did. */
enum class OutputStop { LOOP, LENGTH }

/**
 * Finds a reply that ends in the same text over and over. The thresholds are high on purpose:
 * tables, lists, choruses and arrays repeat too, but not back to back for this long.
 */
object RepetitionGuard {
    private const val MAX_PERIOD = 1_000
    private const val MIN_REPEATS = 5
    private const val MIN_LOOP_CHARS = 1_200
    /** Rules, padding and runs of numbers need a much longer repeat than words do. */
    private const val MIN_SYMBOL_LOOP_CHARS = 4_000

    /** Length of [text] up to the end of the first copy of a repeating tail, or null if there is none. */
    fun loopCut(text: CharSequence): Int? {
        val length = text.length
        if (length < MIN_LOOP_CHARS) return null
        for (period in 1..minOf(MAX_PERIOD, length / MIN_REPEATS)) {
            var index = length - 1
            while (index >= period && text[index] == text[index - period]) index--
            val start = index - period + 1
            val span = length - start
            if (span < maxOf(MIN_LOOP_CHARS, period * MIN_REPEATS)) continue
            val hasWords = (start until start + period).any { text[it].isLetter() }
            if (hasWords || span >= MIN_SYMBOL_LOOP_CHARS) return start + period
        }
        return null
    }

    fun withoutLoop(text: String): String {
        val cut = loopCut(text) ?: return text
        return text.substring(0, cut).trimEnd()
    }
}

/** Watches one streamed reply and decides when it has to be stopped and what to keep of it. */
class OutputGuard(private val maxChars: Int) {
    var stop: OutputStop? = null
        private set
    var kept: BackendResponse = BackendResponse(text = "")
        private set
    private var checkedLength = 0

    /** Returns false once the reply has to stop; [kept] then holds the usable part. */
    fun accept(partial: BackendResponse): Boolean {
        if (stop != null) return false
        kept = partial
        val thinking = partial.thinkingText.orEmpty()
        val total = partial.text.length + thinking.length
        val overLimit = total > maxChars
        if (!overLimit && total - checkedLength < CHECK_EVERY_CHARS) return true
        checkedLength = total
        val textCut = RepetitionGuard.loopCut(partial.text)
        val thinkingCut = if (partial.text.isBlank()) RepetitionGuard.loopCut(thinking) else null
        stop = when {
            textCut != null || thinkingCut != null -> OutputStop.LOOP
            overLimit -> OutputStop.LENGTH
            else -> return true
        }
        kept = partial.copy(
            text = textCut?.let { partial.text.substring(0, it).trimEnd() }
                ?: partial.text.take((maxChars - thinking.length).coerceAtLeast(0)),
            thinkingText = thinkingCut?.let { thinking.substring(0, it).trimEnd() } ?: partial.thinkingText,
            stoppedBy = stop
        )
        return false
    }

    companion object {
        private const val CHECK_EVERY_CHARS = 64
        /** Backstop for a reply that runs away without repeating exactly; about 10,000 tokens. */
        const val REPLY_MAX_CHARS = 40_000
    }
}

/**
 * Streams one reply and cancels it when [OutputGuard] says so. Engines report a cancel either by
 * returning or by throwing, so both end with the kept part. Nothing is thrown out of the partial
 * callback because llama.cpp calls it from native code.
 */
suspend fun streamGuarded(
    maxChars: Int,
    cancel: () -> Unit,
    onPartial: (BackendResponse) -> Unit,
    stream: suspend ((BackendResponse) -> Unit) -> BackendResponse
): BackendResponse {
    val guard = OutputGuard(maxChars)
    val response = try {
        stream { partial ->
            if (guard.stop == null) {
                if (guard.accept(partial)) {
                    onPartial(partial)
                } else {
                    onPartial(guard.kept)
                    cancel()
                }
            }
        }
    } catch (error: Exception) {
        // A real Stop by the user cancels the coroutine too and still has to propagate.
        currentCoroutineContext().ensureActive()
        if (guard.stop == null) throw error
        guard.kept
    }
    currentCoroutineContext().ensureActive()
    if (guard.stop != null) return guard.kept
    // The last streamed pieces may not have been checked yet.
    guard.accept(response)
    return if (guard.stop != null) guard.kept else response
}
