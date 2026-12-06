package com.example.local_llm

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.Instant
import java.time.ZoneId
import java.util.TimeZone

class RatingPromptPolicyTest {
    private fun ask(today: Long, installDay: Long = 0, count: Int = 0, last: Long? = null, rated: Boolean = false) =
        RatingPromptPolicy.shouldAsk(today, installDay, count, last, rated)

    @Test fun waitsFifteenDaysAfterInstall() {
        assertFalse(ask(today = 14))
        assertTrue(ask(today = 15))
    }

    @Test fun notNowWaitsFifteenDays() {
        assertFalse(ask(today = 34, count = 1, last = 20))
        assertTrue(ask(today = 35, count = 1, last = 20))
    }

    @Test fun neverAgainAfterRating() {
        assertFalse(ask(today = 1000, count = 1, last = 15, rated = true))
    }

    @Test fun stopsAfterThreeAsks() {
        assertFalse(ask(today = 1000, count = 3, last = 0))
    }

    @Test fun localEpochDayMatchesJavaTimeAcrossZones() {
        val saved = TimeZone.getDefault()
        try {
            for (zone in listOf("UTC", "Europe/Berlin", "Asia/Kolkata", "America/Los_Angeles", "Pacific/Kiritimati")) {
                TimeZone.setDefault(TimeZone.getTimeZone(zone))
                for (millis in listOf(0L, 1_764_979_200_000L, 1_764_979_200_000L - 1, 1_790_000_000_123L, -86_400_001L)) {
                    val expected = Instant.ofEpochMilli(millis).atZone(ZoneId.of(zone)).toLocalDate().toEpochDay()
                    assertEquals("$zone $millis", expected, localEpochDay(millis))
                }
            }
        } finally {
            TimeZone.setDefault(saved)
        }
    }
}
