package com.example.local_llm

import android.app.ActivityManager.RunningAppProcessInfo.IMPORTANCE_CACHED
import android.app.ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND
import android.app.ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND_SERVICE
import android.app.ApplicationExitInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelLoadCoordinatorTest {
    @Test
    fun interruptedInitializationBecomesFailureAndSuppressesAutoLoad() {
        val coordinator = ModelLoadCoordinator(
            ModelLoadRecord("qwen", "attempt-1", ModelLoadPhase.INITIALIZING, 10L)
        )

        val recovered = coordinator.recoverInterrupted(20L)

        assertEquals(ModelLoadPhase.FAILED, recovered?.phase)
        assertTrue(recovered?.failureReason.orEmpty().contains("stopped while"))
        assertFalse(coordinator.shouldAutoLoad("qwen"))
        assertTrue(coordinator.shouldAutoLoad("gemma"))
    }

    @Test
    fun interruptedInitializationExplainsNativeCrashAndLowMemory() {
        val crashed = ModelLoadCoordinator(
            ModelLoadRecord("gemma", "attempt-1", ModelLoadPhase.INITIALIZING, 10L)
        ).recoverInterrupted(20L, InterruptedLoadCause.NATIVE_CRASH)
        assertEquals(ModelLoadPhase.FAILED, crashed?.phase)
        assertTrue(crashed?.failureReason.orEmpty().contains("runtime crashed"))

        val killed = ModelLoadCoordinator(
            ModelLoadRecord("gemma", "attempt-2", ModelLoadPhase.INITIALIZING, 10L)
        ).recoverInterrupted(20L, InterruptedLoadCause.LOW_MEMORY)
        assertTrue(killed?.failureReason.orEmpty().contains("ran out of memory"))
    }

    @Test
    fun leavingTheAppDuringALoadIsNotAFailure() {
        val coordinator = ModelLoadCoordinator(
            ModelLoadRecord("gemma", "attempt-1", ModelLoadPhase.INITIALIZING, 10L)
        )

        assertNull(coordinator.recoverInterrupted(20L, InterruptedLoadCause.APP_LEFT))
        assertTrue(coordinator.shouldAutoLoad("gemma"))
    }

    @Test
    fun leavingTheAppKeepsAnEarlierRealFailure() {
        val failed = ModelLoadRecord("gemma", "attempt-1", ModelLoadPhase.FAILED, 10L, "damaged")
        assertEquals(failed, ModelLoadCoordinator(failed).recoverInterrupted(20L, InterruptedLoadCause.APP_LEFT))
    }

    @Test
    fun exitWhileTheAppWasNotInUseCountsAsLeft() {
        listOf(
            ApplicationExitInfo.REASON_LOW_MEMORY,
            ApplicationExitInfo.REASON_SIGNALED,
            ApplicationExitInfo.REASON_OTHER,
            ApplicationExitInfo.REASON_USER_REQUESTED
        ).forEach { assertEquals(InterruptedLoadCause.APP_LEFT, InterruptedLoadCause.of(it, IMPORTANCE_CACHED)) }
        listOf(ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_PACKAGE_UPDATED)
            .forEach { assertEquals(InterruptedLoadCause.APP_LEFT, InterruptedLoadCause.of(it, IMPORTANCE_FOREGROUND)) }
    }

    @Test
    fun exitWhileTheAppWasInUseStaysAFailure() {
        listOf(IMPORTANCE_FOREGROUND, IMPORTANCE_FOREGROUND_SERVICE).forEach {
            assertEquals(InterruptedLoadCause.LOW_MEMORY, InterruptedLoadCause.of(ApplicationExitInfo.REASON_LOW_MEMORY, it))
            assertEquals(InterruptedLoadCause.UNKNOWN, InterruptedLoadCause.of(ApplicationExitInfo.REASON_SIGNALED, it))
        }
    }

    @Test
    fun crashStaysAFailureEvenInTheBackground() {
        assertEquals(
            InterruptedLoadCause.NATIVE_CRASH,
            InterruptedLoadCause.of(ApplicationExitInfo.REASON_CRASH_NATIVE, IMPORTANCE_CACHED)
        )
        listOf(ApplicationExitInfo.REASON_CRASH, ApplicationExitInfo.REASON_ANR)
            .forEach { assertEquals(InterruptedLoadCause.UNKNOWN, InterruptedLoadCause.of(it, IMPORTANCE_CACHED)) }
    }

    @Test
    fun successClearsOnlyTheMatchingAttempt() {
        val coordinator = ModelLoadCoordinator()
        val first = coordinator.begin("qwen", 1L, "first")
        val second = coordinator.begin("gemma", 2L, "second")

        assertFalse(coordinator.succeed(first.modelId, first.attemptId))
        assertEquals(second, coordinator.record)
        assertTrue(coordinator.succeed(second.modelId, second.attemptId))
        assertNull(coordinator.record)
    }

    @Test
    fun cancellationAndLateFailureCannotPoisonNewAttempt() {
        val coordinator = ModelLoadCoordinator()
        val old = coordinator.begin("qwen", 1L, "old")
        assertTrue(coordinator.cancel(old.modelId, old.attemptId))
        val current = coordinator.begin("gemma", 2L, "current")

        assertFalse(coordinator.fail("qwen", "old", "late error", 3L))
        assertEquals(current, coordinator.record)
    }

    @Test
    fun retryFailureAndDeleteTransitionsRemainExplicit() {
        val coordinator = ModelLoadCoordinator()
        val attempt = coordinator.begin("qwen", 1L, "retry")
        assertTrue(coordinator.fail("qwen", attempt.attemptId, "bad model", 2L))
        assertEquals(ModelLoadPhase.FAILED, coordinator.record?.phase)

        // Continuing without a model deliberately leaves this record unchanged.
        assertFalse(coordinator.shouldAutoLoad("qwen"))
        assertTrue(coordinator.clearForModel("qwen"))
        assertNull(coordinator.record)
    }
}
