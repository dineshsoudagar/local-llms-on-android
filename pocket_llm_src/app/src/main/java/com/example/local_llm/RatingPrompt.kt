package com.example.local_llm

import android.content.Context
import java.util.TimeZone
import java.util.concurrent.TimeUnit

/**
 * When to show the "Rate Pocket LLM" card after a good answer (PLP-93).
 *
 * Play policy: no "Do you like the app?" question before asking for a rating, so the card only asks
 * for the rating. "Rate on Google Play" opens the Play listing and ends the asks for good; "Not now"
 * waits [DAYS_BETWEEN_ASKS] days.
 */
object RatingPromptPolicy {
    const val MIN_DAYS_SINCE_INSTALL = 15L
    const val DAYS_BETWEEN_ASKS = 15L
    const val MAX_ASKS = 3

    fun shouldAsk(
        today: Long,
        installDay: Long,
        askCount: Int,
        lastAskDay: Long?,
        rated: Boolean
    ): Boolean {
        if (rated || askCount >= MAX_ASKS) return false
        if (today - installDay < MIN_DAYS_SINCE_INSTALL) return false
        if (lastAskDay != null && today - lastAskDay < DAYS_BETWEEN_ASKS) return false
        return true
    }
}

/** Keeps the rating card's state and checks [RatingPromptPolicy] against the real install date. */
class RatingPromptTracker(
    context: Context,
    private val today: () -> Long = { localEpochDay(System.currentTimeMillis()) }
) {
    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    /** Debug builds only: show the card after the next answer, whatever the rules say. */
    var forceNext = false

    /**
     * Call right after an answer finished. Returns true when the card should show now; the ask is
     * recorded at once, so dismissing the card counts as "Not now".
     */
    fun consumeAskAfterSuccess(): Boolean {
        val day = today()
        val ask = forceNext || RatingPromptPolicy.shouldAsk(
            today = day,
            installDay = installDay() ?: day,
            askCount = prefs.getInt(KEY_ASK_COUNT, 0),
            lastAskDay = if (prefs.contains(KEY_LAST_ASK_DAY)) prefs.getLong(KEY_LAST_ASK_DAY, 0L) else null,
            rated = prefs.getBoolean(KEY_RATED, false)
        )
        if (ask) {
            forceNext = false
            prefs.edit()
                .putInt(KEY_ASK_COUNT, prefs.getInt(KEY_ASK_COUNT, 0) + 1)
                .putLong(KEY_LAST_ASK_DAY, day)
                .apply()
        }
        return ask
    }

    /** "Rate on Google Play" was tapped: never show the card again. */
    fun markRated() {
        prefs.edit().putBoolean(KEY_RATED, true).apply()
    }

    /** Day the app was first installed on this phone (kept across updates), or null if unknown. */
    private fun installDay(): Long? = runCatching {
        val millis = appContext.packageManager.getPackageInfo(appContext.packageName, 0).firstInstallTime
        localEpochDay(millis)
    }.getOrNull()

    private companion object {
        const val PREFS = "pocket_rating_prompt"
        const val KEY_ASK_COUNT = "ask_count"
        const val KEY_LAST_ASK_DAY = "last_ask_day"
        const val KEY_RATED = "rated"
    }
}

/** Day number of [millis] in the phone's time zone; java.time needs Android 8, minSdk is 7. */
internal fun localEpochDay(millis: Long): Long =
    Math.floorDiv(millis + TimeZone.getDefault().getOffset(millis), TimeUnit.DAYS.toMillis(1))
